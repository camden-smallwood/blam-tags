//! JMS (Bungie Joint Model Skeleton) export from `render_model` tags.
//!
//! Reconstructs a JMS-format static-geometry asset from a parsed
//! `render_model`. Targets the H3 / Reach MCC source-style tag
//! pipeline where every render mesh stores its vertex/index buffers
//! inline under `render geometry/per mesh temporary[i]` (no `tgrc`
//! resource indirection). Cache-built map files would need a
//! different code path — see `reference_tagtool_jms_extraction.md`
//! for the contrast.
//!
//! Two-stage decompression on positions and texcoords: raw values
//! live in `[0,1]` quantized space and must be linear-decompressed
//! against `render geometry/compression info[0]` *before* the
//! world-units → JMS-cm ×100 scale. The 6 position-bounds floats are
//! packed across two `real_point_3d` fields as the sequential tuple
//! `[xmin, xmax, ymin, ymax, zmin, zmax]` (NOT min/max corners).
//!
//! Materials are walked region × permutation × mesh.parts, mirroring
//! the H3 Blender exporter (`build_asset.py:write_materials_8205`):
//! one entry per `(shader, "{perm} {region}")` cell, with
//! `material_name` formatted as `(<slot>) <perm> <region>`. The
//! `slot` value is a deterministic 1-based counter; the artist's
//! original `(N)` is `bpy.data.materials.find()` from their Blender
//! scene and unrecoverable from the tag, but it's round-trip
//! metadata only and the H3 importer's parser doesn't act on it.
//!
//! Markers flatten `marker_groups[i].markers[j]` keeping every
//! variant — same shape TagTool emits.
//!
//! Triangle strips are split on the `0xFFFF` restart sentinel and
//! converted per-segment with parity-correct winding plus
//! degenerate-triangle filtering (any window with two equal indices
//! is dropped). Transparent parts (`part_type = 4`) typically
//! contain double-sided geometry baked in by the importer (each
//! triangle once per winding); JMS export keeps both copies, same
//! as TagTool — dedupe is the caller's choice.

use std::collections::HashMap;
use std::io::{self, Write};

use crate::api::TagStruct;
use crate::fields::TagFieldData;
use crate::file::TagFile;
use crate::geometry::{
    h2_part_triangles, index_count, index_start, mesh_is_triangle_strip, read_compression_bounds,
    read_mesh_indices_for, strip_to_list, strip_to_list_u32, walk_surface_ring, write_floats, CompressionBounds, SCALE,
};
use crate::math::{RealPoint3d, RealQuaternion, RealVector3d};
// Only the UE-mesh fusion paths below use a 4x4, and they are all `iostore`.
#[cfg(feature = "iostore")]
use crate::math::Matrix4;

/// JMS export errors. Most failures during a corpus sweep land in
/// `MissingField` (schema-shape variation) or `Io` (write-out).
#[derive(Debug)]
pub enum JmsError {
    /// A required field couldn't be located on the parsed tag —
    /// either the schema doesn't have it or the tag instance left it
    /// empty. Carries the dotted field path for diagnosis.
    MissingField(&'static str),
    /// The tag isn't one this builder knows how to read (wrong group,
    /// or an engine variant with no reader).
    Unsupported(String),
    /// Io error from the JMS writer.
    Io(io::Error),
}

impl std::fmt::Display for JmsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingField(p) => write!(f, "render_model is missing required field: {p}"),
            Self::Unsupported(m) => write!(f, "{m}"),
            Self::Io(e) => write!(f, "JMS write failed: {e}"),
        }
    }
}

impl std::error::Error for JmsError {}

impl From<io::Error> for JmsError {
    fn from(e: io::Error) -> Self { Self::Io(e) }
}

/// JMS skeletal node (bone). `parent` is `-1` for roots.
#[derive(Debug, Clone)]
pub struct JmsNode {
    pub name: String,
    pub parent: i16,
    pub rotation: RealQuaternion,
    pub translation: RealPoint3d,
}

/// JMS material entry. `name` is the shader basename (with attribute
/// symbols where applicable); `material_name` is the
/// `(slot) [lod] perm region` cell label.
#[derive(Debug, Clone)]
pub struct JmsMaterial {
    pub name: String,
    pub material_name: String,
}

/// JMS marker (one per marker_group variant). `radius` is the tag marker's
/// `scale` at the position factor; `-1.0` is the embedded-source convention
/// for "unset radius", used where the tag has no scale (Halo CE).
#[derive(Debug, Clone)]
pub struct JmsMarker {
    pub name: String,
    pub node_index: i16,
    pub rotation: RealQuaternion,
    pub translation: RealPoint3d,
    pub radius: f32,
}

/// JMS vertex entry. JMS doesn't share vertices across triangles —
/// each triangle owns a fresh 3-tuple of vertex entries.
#[derive(Debug, Clone)]
pub struct JmsVertex {
    pub position: RealPoint3d,
    pub normal: RealVector3d,
    /// Authored tangent-space basis, when the source carries it (H2 rendered
    /// vertices do; CE / lightmap vertices don't). Lets consumers use the
    /// engine's exact tangent frame for normal mapping instead of deriving one.
    pub tangent: Option<RealVector3d>,
    pub binormal: Option<RealVector3d>,
    pub node_sets: Vec<(i16, f32)>,
    pub uvs: Vec<crate::math::RealPoint2d>,
    /// Per-vertex colour, present from JMS 8211 on. `None` means the
    /// source had no colour channel (pre-8211, or a tag with none, such as
    /// Halo 2's and CE's); the writer emits black for it. A gen3
    /// render_model's raw vertices carry it (`vertex color`, Halo 3 to
    /// Halo 4), and it is read from there. 67,589 of the 3.29M vertices in
    /// the shipped H3EK corpus are non-black, so this is real authored
    /// data, not always-zero padding.
    pub color: Option<RealPoint3d>,
}

/// JMS triangle: material slot + 3 vertex indices into [`JmsFile::vertices`].
/// `region` indexes [`JmsFile::regions`] and is only emitted by the older
/// (Halo CE, 8198) triangle format — it stays 0 for the modern format,
/// which folds region into the material slot label.
#[derive(Debug, Clone)]
pub struct JmsTriangle {
    pub material: i32,
    pub v: [u32; 3],
    pub region: i32,
}

/// One mesh piece of a combined character variant for
/// [`JmsFile::from_ue_skeletal_meshes`].
#[cfg(feature = "iostore")]
pub struct UeMeshPart<'a> {
    pub mesh: &'a crate::iostore::skeletal_mesh::SkeletalMesh,
    /// Region name (e.g. `body`, `head`) — a hint; the render-model
    /// synthesis re-derives the region/permutation from the mesh name against
    /// the skeleton_model's taxonomy.
    pub region: String,
    /// Permutation/variant name (e.g. `base`, `minor`, `major`).
    pub permutation: String,
    /// The UE mesh asset basename (e.g. `SK_Marine_Torso_01_Ragtag`), used to
    /// match the mesh to a skeleton_model region/permutation by name.
    pub name: String,
    /// UE material names, indexed by section `material_index`.
    pub material_names: Vec<String>,
}

/// One rigid `UStaticMesh` piece of a combined variant, attached to a skeleton
/// bone (e.g. a vehicle wing, a weapon magazine). Baked to object space at the
/// bone's rest transform by [`crate::render_model::RenderModel::from_ue_meshes`].
#[cfg(feature = "iostore")]
pub struct UeStaticPart<'a> {
    pub mesh: &'a crate::iostore::static_mesh::StaticMesh,
    /// Skeleton node the piece rides on (`RuntimeStaticMesh.ParentBoneName`).
    pub bone_name: String,
    pub region: String,
    pub permutation: String,
    pub name: String,
    pub material_names: Vec<String>,
    /// The component's transform relative to `bone_name` (from
    /// `RuntimeStaticMesh.Transform`); `MeshTransform::default` = identity.
    pub rel_transform: crate::iostore::unversioned::MeshTransform,
    /// When `Some(_)`, the piece is a MetaHuman hat/helmet authored
    /// **world-aligned** at a head socket, in the local frame of the MetaHuman
    /// face rig's `head` bone (NOT the classic skeleton). Each vertex is placed
    /// at the classic node's position plus the face's yaw-corrected transform
    /// of its local position (`bpos + X · local`), so the brim lines up with
    /// the face; the classic bone's orientation and [`Self::rel_transform`]
    /// are not applied. Only whether this is `Some` is read: the anchor
    /// position it carries (the face `head` bone's world position in UE cm)
    /// is not used by either bake. The `bone_name` picks the node. `None` =
    /// an ordinary bone-local static piece (mesh-sync vehicle/weapon part).
    pub world_anchor: Option<[f32; 3]>,
}

/// A skeletal mesh authored in **component/world space** on a *foreign*
/// skeleton — a MetaHuman `Face`/hair mesh whose 800+-bone facial rig shares no
/// bone names with the classic skeleton, but whose vertices are already posed at
/// their world location (a Campaign Evolved head sits at ~140–180 cm, right
/// where the classic `head` node is). It can't be bind-pose skinned like a body
/// part (no shared bones) and it isn't bone-local like a static part; instead
/// each vertex is baked straight to tag space (UE cm → JMS, Y-negated) and bound
/// rigidly to a single classic node. The MetaHuman skin weights are irrelevant
/// (and, for these meshes, not reliably decodable), so they are ignored.
#[cfg(feature = "iostore")]
pub struct UeWorldPart<'a> {
    pub mesh: &'a crate::iostore::skeletal_mesh::SkeletalMesh,
    /// Classic skeleton node to bind every vertex to (e.g. `head`).
    pub node_name: String,
    /// The MetaHuman rig's `head` bone world position in UE cm (its anatomical
    /// head reference). The mesh is placed so this point coincides with
    /// `node_name`'s classic-skeleton position, i.e. the head is put where the
    /// skeleton's head node is (fixing a MetaHuman rig whose head sits lower than
    /// the classic neck). Zero = bake at the raw component position.
    pub head_anchor: [f32; 3],
    pub region: String,
    pub permutation: String,
    pub name: String,
    pub material_names: Vec<String>,
}

/// Apply a component-relative [`MeshTransform`] to a local-space (UE cm)
/// position: `scale`, then `rotate`, then `translate`. Identity → unchanged.
#[cfg(feature = "iostore")]
pub(crate) fn apply_rel_transform(
    t: &crate::iostore::unversioned::MeshTransform,
    p: [f32; 3],
) -> [f32; 3] {
    let scaled = RealVector3d {
        i: p[0] * t.scale[0],
        j: p[1] * t.scale[1],
        k: p[2] * t.scale[2],
    };
    let q = RealQuaternion { i: t.rotation[0], j: t.rotation[1], k: t.rotation[2], w: t.rotation[3] };
    let r = q.rotate(scaled);
    [r.i + t.translation[0], r.j + t.translation[1], r.k + t.translation[2]]
}

/// JMS sphere collision primitive. `parent` is a node index, `material`
/// indexes into [`JmsFile::materials`].
#[derive(Debug, Clone)]
pub struct JmsSphere {
    pub name: String,
    pub parent: i32,
    pub material: i32,
    pub rotation: RealQuaternion,
    pub translation: RealPoint3d,
    pub radius: f32,
}

/// JMS axis-aligned-in-local-space box. `width`/`length`/`height` are
/// FULL extents (twice the half-extents the tag stores).
#[derive(Debug, Clone)]
pub struct JmsBox {
    pub name: String,
    pub parent: i32,
    pub material: i32,
    pub rotation: RealQuaternion,
    pub translation: RealPoint3d,
    pub width: f32,
    pub length: f32,
    pub height: f32,
}

/// JMS capsule (Halo "pill"). Anchored at the tip of the bottom cap, one
/// radius below the bottom sphere's centre along the pill's axis.
#[derive(Debug, Clone)]
pub struct JmsCapsule {
    pub name: String,
    pub parent: i32,
    pub material: i32,
    pub rotation: RealQuaternion,
    pub translation: RealPoint3d,
    pub height: f32,
    pub radius: f32,
}

/// JMS convex shape — explicit per-vertex polyhedron.
#[derive(Debug, Clone)]
pub struct JmsConvex {
    pub name: String,
    pub parent: i32,
    pub material: i32,
    pub rotation: RealQuaternion,
    pub translation: RealPoint3d,
    pub vertices: Vec<RealPoint3d>,
}

/// JMS ragdoll constraint between two bodies.
#[derive(Debug, Clone)]
pub struct JmsRagdoll {
    pub name: String,
    pub attached: i32,
    pub referenced: i32,
    pub attached_rotation: RealQuaternion,
    pub attached_translation: RealPoint3d,
    pub referenced_rotation: RealQuaternion,
    pub referenced_translation: RealPoint3d,
    pub min_twist: f32, pub max_twist: f32,
    pub min_cone: f32, pub max_cone: f32,
    pub min_plane: f32, pub max_plane: f32,
    pub friction_limit: f32,
}

/// JMS hinge constraint (covers `hinge_constraints` and
/// `limited_hinge_constraints` variants — `is_limited` distinguishes).
#[derive(Debug, Clone)]
pub struct JmsHinge {
    pub name: String,
    pub body_a: i32,
    pub body_b: i32,
    pub a_rotation: RealQuaternion,
    pub a_translation: RealPoint3d,
    pub b_rotation: RealQuaternion,
    pub b_translation: RealPoint3d,
    pub is_limited: i32,
    pub friction_limit: f32,
    pub min_angle: f32,
    pub max_angle: f32,
}

/// A reconstructed JMS file in memory — the full set of sections
/// JMS export emits, ready for [`Self::write`] or for inspection by
/// validators. Render-model fields (`nodes`/`materials`/`markers`/
/// `vertices`/`triangles`) populate from `from_render_model`;
/// collision/physics fields populate from `from_collision_model` and
/// `from_physics_model`. Any can be combined into a single JmsFile
/// for an `.hlmt` (model) export.
#[derive(Debug, Clone, Default)]
pub struct JmsFile {
    pub nodes: Vec<JmsNode>,
    pub materials: Vec<JmsMaterial>,
    /// Region names — only populated/emitted for the older (Halo CE,
    /// 8197) format, which has a dedicated REGIONS section. Empty for the
    /// modern format (region is encoded in the material slot label).
    pub regions: Vec<String>,
    pub markers: Vec<JmsMarker>,
    pub vertices: Vec<JmsVertex>,
    pub triangles: Vec<JmsTriangle>,
    pub spheres: Vec<JmsSphere>,
    pub boxes: Vec<JmsBox>,
    pub capsules: Vec<JmsCapsule>,
    pub convex_shapes: Vec<JmsConvex>,
    pub ragdolls: Vec<JmsRagdoll>,
    pub hinges: Vec<JmsHinge>,
}

impl JmsFile {
    /// The first triangle corner that names a vertex this file does not have,
    /// as `(triangle, vertex index)`. The text parser refuses such a file, but
    /// a `JmsFile` can also be built in code; every importer checks this before
    /// indexing its vertices by triangle.
    pub fn first_bad_triangle(&self) -> Option<(usize, u32)> {
        self.triangles.iter().enumerate().find_map(|(i, t)| {
            t.v.iter().find(|&&v| v as usize >= self.vertices.len()).map(|&v| (i, v))
        })
    }

    /// Walk a parsed `render_model` tag and reconstruct the JMS
    /// scene from its inline geometry (`per mesh temporary[*]`),
    /// nodes, marker_groups, and region/permutation/material walk.
    pub fn from_render_model(tag: &TagFile) -> Result<Self, JmsError> {
        let root = tag.root();
        // The tag stores `default rotation/translation` LOCAL to each
        // node's parent. JMS expects nodes in WORLD-space bind pose,
        // so chain locals forward through parent pointers. Forward
        // chaining works because the tag stores nodes parent-before-
        // child. Markers, by contrast, stay local-to-their-attached-
        // node in JMS — the importer composes them via the bone
        // parent at scene-construction time. Same convention TagTool
        // / Foundry / the H3 Blender exporter all use.
        let local_nodes = read_nodes(&root)?;
        let world_nodes = chain_local_to_world(&local_nodes);
        let bounds = read_compression_bounds(&root);
        let (mut materials, part_material_map, mesh_emit_order) = build_materials(&root)?;
        let markers = read_markers(&root)?;
        let (mut vertices, mut triangles) = build_geometry(
            &root, &part_material_map, &mesh_emit_order, &bounds,
        )?;
        // Append per-instance-placement geometry. Mirrors Foundry's
        // `render_model.py` instance walk: each `instance placements[i]`
        // pairs with `meshes[instance_mesh_index].subparts[i]`, gets its
        // own (forward,left,up,position+scale) transform, and binds to a
        // single bone via `node_index`. Without this, characters whose
        // modular armor (gauntlets, helmets, etc.) lives in the instance
        // mesh — like the brute — extract with all attachments missing.
        // TagTool extracts this only for `VertexType.Decorator`; we
        // run it for every render_model that has placements.
        append_instance_geometry(&root, &mut materials, &mut vertices, &mut triangles, &bounds)?;
        Ok(Self { nodes: world_nodes, materials, markers, vertices, triangles, ..Default::default() })
    }

    /// Build a JMS from a Campaign Evolved UE5 `USkeletalMesh`
    /// ([`crate::iostore::skeletal_mesh::SkeletalMesh`]) fused with the
    /// classic `skeleton_model` (`skel`) that supplies the node skeleton
    /// (bind pose) and markers. The UE render geometry provides
    /// positions/normals/UVs/skin weights; each UE bone is matched to a
    /// skeleton_model node by name (case-insensitive), so weights bind to
    /// the same skeleton the animations and collision use. UE's extra
    /// `World` root (and any UE bone absent from the tag) falls back to the
    /// tag's root node. UE is left-handed (Y right); the classic pipeline is
    /// right-handed (Y left), so positions and normals are Y-negated. Texture
    /// V is flipped for the same reason every other JMS writer here flips it:
    /// UE and the Halo engines both run V downward from a top-left origin, and
    /// JMS is the one format that doesn't.
    #[cfg(feature = "iostore")]
    pub fn from_ue_skeletal_mesh(
        mesh: &crate::iostore::skeletal_mesh::SkeletalMesh,
        skeleton_model: &TagFile,
        region: i32,
    ) -> Result<Self, JmsError> {
        // UE stores geometry in centimeters; the classic pipeline stores
        // world units and JMS scales those by SCALE(=100). 1 Halo world
        // unit = 10 ft = 304.8 cm, so cm → JMS units = ×100/304.8.
        const CM_TO_JMS: f32 = 100.0 / 304.8;
        use std::collections::HashMap;
        let root = skeleton_model.root();
        let local_nodes = read_nodes(&root)?;
        let world_nodes = chain_local_to_world(&local_nodes);
        let markers = read_markers(&root)?;

        // UE bone name → skeleton_model node index (case-insensitive).
        let name_to_node: HashMap<String, i16> = local_nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.name.to_ascii_lowercase(), i as i16))
            .collect();
        let ue_to_jms: Vec<i16> = mesh
            .bones
            .iter()
            .map(|b| name_to_node.get(&b.name.to_ascii_lowercase()).copied().unwrap_or(0))
            .collect();

        // One JMS material per distinct section material index.
        let mut mat_indices: Vec<u16> = mesh.sections.iter().map(|s| s.material_index).collect();
        mat_indices.sort_unstable();
        mat_indices.dedup();
        let materials: Vec<JmsMaterial> = mat_indices
            .iter()
            .enumerate()
            .map(|(i, &mi)| JmsMaterial {
                // The modern JMS material's second line must be non-empty (the
                // importer skips blank lines and would desync); mirror the
                // `(<1-based slot>) <label>` convention of the render_model paths.
                name: format!("material_{mi}"),
                material_name: format!("({}) material_{mi}", i + 1),
            })
            .collect();
        let mat_slot: HashMap<u16, i32> =
            mat_indices.iter().enumerate().map(|(i, &mi)| (mi, i as i32)).collect();

        let vertices: Vec<JmsVertex> = mesh
            .vertices
            .iter()
            .map(|v| {
                let node_sets: Vec<(i16, f32)> = v
                    .influences
                    .iter()
                    .map(|inf| (ue_to_jms.get(inf.bone as usize).copied().unwrap_or(0), inf.weight))
                    .collect();
                JmsVertex {
                    position: RealPoint3d {
                        x: v.position[0] * CM_TO_JMS,
                        y: -v.position[1] * CM_TO_JMS,
                        z: v.position[2] * CM_TO_JMS,
                    },
                    normal: RealVector3d { i: v.normal[0], j: -v.normal[1], k: v.normal[2] },
                    tangent: None,
                    binormal: None,
                    node_sets,
                    uvs: vec![crate::math::RealPoint2d { x: v.uv[0], y: 1.0 - v.uv[1] }],
                    color: None,
                }
            })
            .collect();

        // Triangles: each section's index range binds to its material slot.
        let mut triangles = Vec::with_capacity(mesh.indices.len() / 3);
        for sec in &mesh.sections {
            let slot = mat_slot.get(&sec.material_index).copied().unwrap_or(0);
            for t in section_indices(&mesh.indices, sec.base_index, sec.num_triangles).as_chunks::<3>().0.iter() {
                triangles.push(JmsTriangle { material: slot, v: [t[0], t[1], t[2]], region });
            }
        }

        Ok(Self { nodes: world_nodes, materials, markers, vertices, triangles, ..Default::default() })
    }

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
        use std::collections::HashMap;
        const CM_TO_JMS: f32 = 100.0 / 304.8;
        let root = skeleton_model.root();
        let local_nodes = read_nodes(&root)?;
        let world_nodes = chain_local_to_world(&local_nodes);
        let markers = read_markers(&root)?;
        let name_to_node: HashMap<String, i16> = local_nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.name.to_ascii_lowercase(), i as i16))
            .collect();

        let mut materials: Vec<JmsMaterial> = Vec::new();
        let mut material_slot: HashMap<String, i32> = HashMap::new();
        let mut vertices: Vec<JmsVertex> = Vec::new();
        let mut triangles: Vec<JmsTriangle> = Vec::new();

        // Tag skeleton world transforms as matrices (already in JMS units).
        let tag_world: Vec<Matrix4> = world_nodes
            .iter()
            .map(|n| Matrix4::from_loc_rot_scale(n.translation, n.rotation, 1.0))
            .collect();
        // UE (cm, left-handed) → JMS units + Y-flip: the space conversion the
        // old direct bake did per vertex. Kept as a matrix so it composes.
        let x = Matrix4 {
            m: [
                [CM_TO_JMS, 0.0, 0.0, 0.0],
                [0.0, -CM_TO_JMS, 0.0, 0.0],
                [0.0, 0.0, CM_TO_JMS, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        };
        // MetaHuman head/hat pieces (world + world-anchored static) share one
        // landmark-derived retarget: align the face rig's shoulder line to the
        // classic skeleton's (see `metahuman_face_transform`). Derived from the
        // first world part's rig (all head pieces share the character's rig);
        // falls back to plain `x` when no world parts / landmarks.
        let classic_sh_l = classic_node_pos(&world_nodes, "shoulder_l");
        let classic_sh_r = classic_node_pos(&world_nodes, "shoulder_r");
        let face_xform = world_parts
            .first()
            .map(|p| metahuman_face_transform(&p.mesh.bones, classic_sh_l, classic_sh_r, &x))
            .unwrap_or(x);

        for part in parts {
            let ue_to_jms: Vec<i16> = part
                .mesh
                .bones
                .iter()
                .map(|b| name_to_node.get(&b.name.to_ascii_lowercase()).copied().unwrap_or(0))
                .collect();
            // Per-bone skin matrix that re-targets this mesh's OWN bind pose onto
            // the tag skeleton: `tagWorld[node] · X · inverse(ueBindWorld)`.
            // When a mesh's UE bind matches the tag skeleton (the body/head/arms —
            // verified handedness-only), the two cancel and this reduces to `X`
            // (the old direct bake). When a mesh is authored on a different bind
            // (e.g. a `*ShieldMesh` whose root is 180°-rotated), it places the
            // vertices correctly instead of baking the raw bind-pose positions.
            let ue_bind = ue_bind_world(&part.mesh.bones);
            let full: Vec<Matrix4> = (0..part.mesh.bones.len())
                .map(|b| {
                    let node = ue_to_jms.get(b).copied().unwrap_or(0) as usize;
                    let tw = tag_world.get(node).copied().unwrap_or(Matrix4::IDENTITY);
                    tw * x * ue_bind[b].inverse()
                })
                .collect();
            let vbase = vertices.len() as u32;
            for v in &part.mesh.vertices {
                let node_sets: Vec<(i16, f32)> = v
                    .influences
                    .iter()
                    .map(|inf| (ue_to_jms.get(inf.bone as usize).copied().unwrap_or(0), inf.weight))
                    .collect();
                // Linear-blend skin the vertex + normal onto the tag skeleton.
                let (mut p, mut n, mut wsum) = ([0.0f32; 3], [0.0f32; 3], 0.0f32);
                for inf in &v.influences {
                    let m = full.get(inf.bone as usize).copied().unwrap_or(x);
                    let w = inf.weight;
                    wsum += w;
                    let pp = xform_point(&m, v.position);
                    let nn = xform_dir(&m, v.normal);
                    for k in 0..3 {
                        p[k] += w * pp[k];
                        n[k] += w * nn[k];
                    }
                }
                if wsum < 1e-6 {
                    // Unweighted vertex — fall back to the plain space conversion.
                    p = xform_point(&x, v.position);
                    n = xform_dir(&x, v.normal);
                }
                let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-8);
                vertices.push(JmsVertex {
                    position: RealPoint3d { x: p[0], y: p[1], z: p[2] },
                    normal: RealVector3d { i: n[0] / nl, j: n[1] / nl, k: n[2] / nl },
                    tangent: None,
                    binormal: None,
                    node_sets,
                    uvs: vec![crate::math::RealPoint2d { x: v.uv[0], y: 1.0 - v.uv[1] }],
                    color: None,
                });
            }
            for sec in &part.mesh.sections {
                let matname = part
                    .material_names
                    .get(sec.material_index as usize)
                    .cloned()
                    .unwrap_or_else(|| format!("material_{}", sec.material_index));
                // Modern JMS convention (matches `from_h2_render_model`): line 1
                // is the shader/material basename, line 2 is `(<1-based slot>)
                // <permutation> <region>` — which is how tool.exe assigns
                // region/permutation. Line 2 must be non-empty or the importer
                // (which skips blank lines) desyncs.
                let cell_label = format!("{} {}", part.permutation, part.region);
                let slot = *material_slot
                    .entry(format!("{matname}\u{1}{cell_label}"))
                    .or_insert_with(|| {
                        let slot_num = materials.len() + 1;
                        materials.push(JmsMaterial {
                            name: matname.clone(),
                            material_name: format!("({slot_num}) {cell_label}"),
                        });
                        (materials.len() - 1) as i32
                    });
                for t in section_indices(&part.mesh.indices, sec.base_index, sec.num_triangles).as_chunks::<3>().0.iter() {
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

        // Rigid UStaticMesh parts: bake at the classic skeleton_model bone (JMS
        // units). The UE skeleton is this tag skeleton Y-flipped (verified
        // handedness-only across every CE model), so Y-negating each UE-space
        // vertex to classic BEFORE the tag bone transform yields the in-game
        // placement — no UE skeletal-mesh bind pose needed.
        for part in static_parts {
            let bone = name_to_node.get(&part.bone_name.to_ascii_lowercase()).copied().unwrap_or(0);
            // A skeleton with no nodes has no bone to bake the part at.
            let bnode = world_nodes.get(bone as usize).ok_or(JmsError::MissingField("nodes"))?;
            let brot = bnode.rotation;
            let bpos = RealVector3d { i: bnode.translation.x, j: bnode.translation.y, k: bnode.translation.z };
            let vbase = vertices.len() as u32;
            let rt = &part.rel_transform;
            let rq = RealQuaternion { i: rt.rotation[0], j: rt.rotation[1], k: rt.rotation[2], w: rt.rotation[3] };
            for v in &part.mesh.vertices {
                let (obj, n) = if part.world_anchor.is_some() {
                    // MetaHuman hat: its verts are head-socket-relative, so the
                    // socket is placed at the classic node's position (`bpos`),
                    // then the SAME yaw-corrected conversion as the face so the
                    // brim aligns. The classic bone's orientation is bypassed.
                    let fv = xform_point(&face_xform, v.position);
                    let n = xform_dir(&face_xform, v.normal);
                    (
                        RealVector3d { i: bpos.i + fv[0], j: bpos.j + fv[1], k: bpos.k + fv[2] },
                        RealVector3d { i: n[0], j: n[1], k: n[2] },
                    )
                } else {
                    let lp = apply_rel_transform(rt, v.position);
                    // Y-negate to classic convention, scale to JMS, then bake.
                    let vp = RealVector3d {
                        i: lp[0] * CM_TO_JMS,
                        j: -lp[1] * CM_TO_JMS,
                        k: lp[2] * CM_TO_JMS,
                    };
                    let obj = bpos + brot.rotate(vp);
                    // Normal: rel rotation in UE space, THEN Y-negate, THEN bone —
                    // same handedness order as the position path.
                    let ln = rq.rotate(RealVector3d { i: v.normal[0], j: v.normal[1], k: v.normal[2] });
                    let n = brot.rotate(RealVector3d { i: ln.i, j: -ln.j, k: ln.k });
                    (obj, n)
                };
                vertices.push(JmsVertex {
                    position: RealPoint3d { x: obj.i, y: obj.j, z: obj.k },
                    normal: RealVector3d { i: n.i, j: n.j, k: n.k },
                    tangent: None,
                    binormal: None,
                    node_sets: vec![(bone, 1.0)],
                    uvs: vec![crate::math::RealPoint2d { x: v.uv[0], y: 1.0 - v.uv[1] }],
                    color: None,
                });
            }
            let matname = part
                .material_names
                .first()
                .cloned()
                .unwrap_or_else(|| format!("static_{}", part.name));
            let cell_label = format!("{} {}", part.permutation, part.region);
            let slot = *material_slot
                .entry(format!("{matname}\u{1}{cell_label}"))
                .or_insert_with(|| {
                    let slot_num = materials.len() + 1;
                    materials.push(JmsMaterial {
                        name: matname.clone(),
                        material_name: format!("({slot_num}) {cell_label}"),
                    });
                    (materials.len() - 1) as i32
                });
            for t in part.mesh.indices.as_chunks::<3>().0.iter() {
                if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
                    continue; // drop degenerate UE triangles (see skeletal loop)
                }
                triangles.push(JmsTriangle {
                    material: slot,
                    v: [t[0] + vbase, t[1] + vbase, t[2] + vbase],
                    region: 0,
                });
            }
        }

        // World-space rigid parts: MetaHuman `Face`/hair meshes on a *foreign*
        // rig that shares no bone names with the classic skeleton. Placement:
        // `p = classic_node_pos + face_xform · (v - head_anchor)`. The yaw-
        // corrected `face_xform` (see `metahuman_face_transform`) fixes the
        // orientation; anchoring the rig's own `head` bone (`head_anchor`) onto
        // the classic node's *position* fixes the height (the MetaHuman rig's
        // head sits lower than the classic neck otherwise → sunk-in head). Only
        // the node's position is used, not its Halo-style bone orientation, which
        // would tip the face.
        for part in world_parts {
            let node = name_to_node.get(&part.node_name.to_ascii_lowercase()).copied().unwrap_or(0);
            let full = &face_xform;
            let node_pos = tag_world.get(node as usize).map(Matrix4::translation).unwrap_or([0.0; 3]);
            let anchor = xform_point(full, part.head_anchor);
            let vbase = vertices.len() as u32;
            for v in &part.mesh.vertices {
                let fv = xform_point(full, v.position);
                let p = [node_pos[0] + fv[0] - anchor[0], node_pos[1] + fv[1] - anchor[1], node_pos[2] + fv[2] - anchor[2]];
                let n = xform_dir(full, v.normal);
                let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-8);
                vertices.push(JmsVertex {
                    position: RealPoint3d { x: p[0], y: p[1], z: p[2] },
                    normal: RealVector3d { i: n[0] / nl, j: n[1] / nl, k: n[2] / nl },
                    tangent: None,
                    binormal: None,
                    node_sets: vec![(node, 1.0)],
                    uvs: vec![crate::math::RealPoint2d { x: v.uv[0], y: 1.0 - v.uv[1] }],
                    color: None,
                });
            }
            for sec in &part.mesh.sections {
                let matname = part
                    .material_names
                    .get(sec.material_index as usize)
                    .cloned()
                    .unwrap_or_else(|| format!("material_{}", sec.material_index));
                let cell_label = format!("{} {}", part.permutation, part.region);
                let slot = *material_slot
                    .entry(format!("{matname}\u{1}{cell_label}"))
                    .or_insert_with(|| {
                        let slot_num = materials.len() + 1;
                        materials.push(JmsMaterial {
                            name: matname.clone(),
                            material_name: format!("({slot_num}) {cell_label}"),
                        });
                        (materials.len() - 1) as i32
                    });
                for t in section_indices(&part.mesh.indices, sec.base_index, sec.num_triangles).as_chunks::<3>().0.iter() {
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

    /// Walk a Halo 2 `render_model` and reconstruct the JMS scene.
    ///
    /// Halo 2 stores render geometry differently from Halo 3: per-section
    /// under `sections[i]/section data[0]/section/{parts, raw vertices,
    /// strip indices}` rather than `render geometry/per mesh temporary`.
    /// `regions[]/permutations[]` carry per-LOD `Lx section index` fields
    /// (L1 = super low … L6 = hollywood/highest; we export the highest
    /// available, walking L6→L1). Vertices are decompressed
    /// floats — the per-section `geometry compression` bounds are
    /// vestigial X360 metadata, so no dequantization is applied. Triangle
    /// strips index the section's own `raw vertices`; each part owns a
    /// `[strip start .. strip start + strip length]` sub-range and a
    /// material. Node binding follows the section's classification:
    /// worldspace/rigid bind every vertex to the section's single `rigid
    /// node`; rigid-boned/skinned use the per-vertex node indices/weights
    /// (section-local indices, remapped through the section's `node map`
    /// to global nodes; an empty map means they are already global).
    pub fn from_h2_render_model(tag: &TagFile) -> Result<Self, JmsError> {
        let root = tag.root();
        let world_nodes = chain_local_to_world(&read_nodes(&root)?);
        let markers = read_markers(&root)?;

        let mats_block = root.field_path("materials").and_then(|f| f.as_block())
            .ok_or(JmsError::MissingField("materials"))?;
        let regions_block = root.field_path("regions").and_then(|f| f.as_block())
            .ok_or(JmsError::MissingField("regions"))?;
        let sections_block = root.field_path("sections").and_then(|f| f.as_block())
            .ok_or(JmsError::MissingField("sections"))?;

        let mut materials: Vec<JmsMaterial> = Vec::new();
        let mut vertices: Vec<JmsVertex> = Vec::new();
        let mut triangles: Vec<JmsTriangle> = Vec::new();
        let mut emitted_sections: Vec<i32> = Vec::new();

        for ri in 0..regions_block.len() {
            let region = regions_block.element(ri).unwrap();
            let region_name = region.read_string_id("name").unwrap_or_default();
            let perms = match region.field("permutations").and_then(|f| f.as_block()) {
                Some(b) => b, None => continue,
            };
            for pi in 0..perms.len() {
                let perm = perms.element(pi).unwrap();
                let perm_name = perm.read_string_id("name").unwrap_or_default();
                // Export the highest-detail LOD whose section index is in
                // range. In Halo 2 the `Lx` slots run *low→high*: L1 is
                // "super low", L6 is "hollywood" (the highest detail), so
                // walk them HIGH→LOW and take the first valid one. Some
                // perms carry stale/garbage values in unused slots (e.g.
                // 27765 on a 1-section model), so require the index to
                // actually address a section, not merely be >= 0.
                let nsec = sections_block.len();
                let sec_idx = ["L6 section index", "L5 section index", "L4 section index",
                               "L3 section index", "L2 section index", "L1 section index"]
                    .iter()
                    .find_map(|f| perm.read_int_any(f).map(|v| v as i32)
                        .filter(|&v| v >= 0 && (v as usize) < nsec))
                    .unwrap_or(-1);
                if sec_idx < 0 { continue; }
                // A section may be referenced by several (region, perm)
                // pairs; emit it once (first reference wins the label).
                if emitted_sections.contains(&sec_idx) { continue; }
                emitted_sections.push(sec_idx);

                let section = sections_block.element(sec_idx as usize).unwrap();
                // The preview's own skinning rule, so the JMS binds each
                // vertex to the bones the preview shows: tool's adjusted
                // compound node wins, local indices go through the node map,
                // and a rigid section's `rigid node` is already global.
                let skin = crate::render_model::H2SectionSkin::read(&section);

                let Some(sd_elem) = section
                    .field("section data").and_then(|f| f.as_block())
                    .and_then(|b| b.element(0))
                else { continue };
                let Some(sd) = sd_elem.field("section").and_then(|f| f.as_struct())
                else { continue };

                let raw_v = match sd.field("raw vertices").and_then(|f| f.as_block()) {
                    Some(b) => b, None => continue,
                };
                let strip = match sd.field("strip indices").and_then(|f| f.as_block()) {
                    Some(b) => b, None => continue,
                };
                let parts = match sd.field("parts").and_then(|f| f.as_block()) {
                    Some(b) => b, None => continue,
                };

                // H2 indices are u16; each part reads its range as a strip
                // (`0xFFFF` restarts) or a list, per `h2_part_triangles`.
                let strip_idx: Vec<u16> = (0..strip.len())
                    .filter_map(|k| strip.element(k))
                    .map(|e| e.read_int_any("index").unwrap_or(0) as u16)
                    .collect();

                for part_i in 0..parts.len() {
                    let part = parts.element(part_i).unwrap();
                    let mat_idx = part.read_int_any("material").unwrap_or(0);
                    let shader_name = if mat_idx >= 0 && (mat_idx as usize) < mats_block.len() {
                        let m = mats_block.element(mat_idx as usize).unwrap();
                        let path = m.read_tag_ref_path("shader").unwrap_or_default();
                        crate::geometry::tag_path_basename(&path).unwrap_or("default").to_owned()
                    } else {
                        "default".to_owned()
                    };
                    let cell_label = format!("{perm_name} {region_name}");
                    let jms_mat = material_slot(&mut materials, shader_name, &cell_label);

                    for (a, b, c) in h2_part_triangles(&part, &strip_idx) {
                        // All three corners or none: the triangle's indices
                        // assume three vertices were pushed for it.
                        let Some(corners) = [a, b, c].map(|vi| raw_v.element(vi as usize)).into_iter().collect::<Option<Vec<_>>>() else {
                            continue;
                        };
                        let base = vertices.len() as u32;
                        for v in corners {
                            let mut jv = read_h2_vertex(&v);
                            jv.node_sets = skin
                                .influences(&v)
                                .into_iter()
                                .map(|(node, weight)| (node as i16, weight))
                                .collect();
                            vertices.push(jv);
                        }
                        triangles.push(JmsTriangle { material: jms_mat, v: [base, base + 1, base + 2], region: 0 });
                    }
                }
            }
        }
        Ok(Self { nodes: world_nodes, materials, markers, vertices, triangles, ..Default::default() })
    }

    /// Walk a Halo CE `gbxmodel` and reconstruct the JMS scene.
    ///
    /// Halo 1 geometry is `geometries[g]/parts[p]` selected per region/
    /// permutation by a LOD geometry index (`super high` down to `super
    /// low`; we export the highest available). Each part carries an
    /// `uncompressed vertices` block — full float position/normal/texcoord
    /// plus two node indices and weights — so no dequantization is needed
    /// (the parallel `compressed vertices` block is the 32-bit-packed
    /// alternate). `triangles` is a triangle strip stored as 3-index
    /// chunks with `-1` (`0xFFFF`) restart/padding. Node indices are
    /// global unless the `parts have local nodes` flag is set, in which case
    /// they index each part's local node table. Materials come from
    /// `shaders[]`.
    pub fn from_gbxmodel(tag: &TagFile) -> Result<Self, JmsError> {
        Self::from_gbxmodel_permutation(tag, None)
    }

    /// The names of a gbxmodel's permutations, in first-seen order across its
    /// regions. Halo CE tool.exe takes a permutation's name from its JMS file
    /// name, and gathers every region's permutation of that name from the one
    /// file — so these are the files a re-importable export writes.
    pub fn gbxmodel_permutation_names(tag: &TagFile) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        let root = tag.root();
        let Some(regions) = root.field_path("regions").and_then(|f| f.as_block()) else {
            return names;
        };
        for ri in 0..regions.len() {
            let Some(perms) = regions.element(ri).and_then(|r| r.field("permutations")).and_then(|f| f.as_block()) else {
                continue;
            };
            for pi in 0..perms.len() {
                let name = perms.element(pi).and_then(|p| p.read_string("name")).unwrap_or_default();
                if !names.contains(&name) {
                    names.push(name);
                }
            }
        }
        names
    }

    /// [`Self::from_gbxmodel`] limited to the permutations named `permutation`
    /// (one per region at most), or every permutation when `None`.
    pub fn from_gbxmodel_permutation(tag: &TagFile, permutation: Option<&str>) -> Result<Self, JmsError> {
        let root = tag.root();
        // A gbxmodel's `default rotation` is the inverse of the bind rotation
        // (the preview's `read_gbxmodel_nodes` conjugates it too), so turn it
        // round before chaining: every `JmsFile` holds world nodes in the
        // H2/H3 convention, and the 8200 writer turns them back.
        let mut local_nodes = read_nodes(&root)?;
        for node in &mut local_nodes {
            node.rotation = node.rotation.conjugate();
        }
        let world_nodes = chain_local_to_world(&local_nodes);

        // The gbxmodel header carries a model-level `base map u/v scale` that the
        // engine multiplies into every vertex texcoord (a value of 0 means "no
        // scale" -> 1.0). Without it, models authored with tiling UVs (e.g. the
        // warthog at 2x/3x) collapse into a sub-rect and their textures smear.
        let uv_scale = [
            root.read_real("base map u-scale").filter(|&s| s > 0.0).unwrap_or(1.0),
            root.read_real("base map v-scale").filter(|&s| s > 0.0).unwrap_or(1.0),
        ];

        let shaders_block = root.field_path("shaders").and_then(|f| f.as_block())
            .ok_or(JmsError::MissingField("shaders"))?;
        let regions_block = root.field_path("regions").and_then(|f| f.as_block())
            .ok_or(JmsError::MissingField("regions"))?;
        let geometries_block = root.field_path("geometries").and_then(|f| f.as_block())
            .ok_or(JmsError::MissingField("geometries"))?;
        // `flags` / `parts have local nodes`: set on 18 of haloce_mcc's
        // 469 gbxmodels, the elite, hunter, jackal and first-person arms among
        // them. Ignoring it skins those to the wrong bones.
        let local_nodes = crate::render_model::gbxmodel_parts_have_local_nodes(&root);

        // Halo CE: one JMS material per shader (region is a SEPARATE
        // section + a per-triangle index, not folded into the material as
        // the modern format does). Material i ↔ shaders[i]; a part's
        // `shader index` is therefore its material index directly.
        let mut materials: Vec<JmsMaterial> = Vec::with_capacity(shaders_block.len());
        for si in 0..shaders_block.len() {
            let s = shaders_block.element(si).unwrap();
            let path = s.read_tag_ref_path("shader").unwrap_or_default();
            let name = crate::geometry::tag_path_basename(&path).unwrap_or("default").to_owned();
            materials.push(JmsMaterial { name, material_name: "<none>".to_owned() });
        }

        let mut regions: Vec<String> = Vec::with_capacity(regions_block.len());
        let mut vertices: Vec<JmsVertex> = Vec::new();
        let mut triangles: Vec<JmsTriangle> = Vec::new();
        let mut markers: Vec<JmsMarker> = Vec::new();

        for ri in 0..regions_block.len() {
            let region = regions_block.element(ri).unwrap();
            // Keep region indices aligned with `ri` (push every region,
            // even geometry-less ones).
            regions.push(region.read_string("name").unwrap_or_default());
            let perms = match region.field("permutations").and_then(|f| f.as_block()) {
                Some(b) => b, None => continue,
            };
            for pi in 0..perms.len() {
                let perm = perms.element(pi).unwrap();
                if permutation.is_some_and(|want| perm.read_string("name").unwrap_or_default() != want) {
                    continue;
                }
                read_gbxmodel_permutation_markers(&perm, &mut markers);
                let ngeo = geometries_block.len();
                let geo_idx = ["super high", "high", "medium", "low", "super low"]
                    .iter()
                    .find_map(|f| perm.read_int_any(f).map(|v| v as i32)
                        .filter(|&v| v >= 0 && (v as usize) < ngeo))
                    .unwrap_or(-1);
                if geo_idx < 0 { continue; }
                let geo = geometries_block.element(geo_idx as usize).unwrap();
                let parts = match geo.field("parts").and_then(|f| f.as_block()) {
                    Some(b) => b, None => continue,
                };
                for part_i in 0..parts.len() {
                    let part = parts.element(part_i).unwrap();
                    let mat = part.read_int_any("shader index").unwrap_or(0).max(0) as i32;
                    let local_table = local_nodes.then(|| crate::render_model::gbxmodel_part_local_nodes(&part));

                    let uv = match part.field("uncompressed vertices").and_then(|f| f.as_block()) {
                        Some(b) => b, None => continue,
                    };
                    let td = match part.field("triangles").and_then(|f| f.as_block()) {
                        Some(b) => b, None => continue,
                    };
                    // Flatten the triangle chunks (each holds 3 vertex indices)
                    // into one strip; `-1` becomes the 0xFFFF restart sentinel.
                    let mut strip: Vec<u16> = Vec::with_capacity(td.len() * 3);
                    for k in 0..td.len() {
                        let t = td.element(k).unwrap();
                        for f in t.fields() {
                            if let Some(TagFieldData::ShortInteger(i)) = f.value() {
                                strip.push(i as u16);
                            }
                        }
                    }
                    for (a, b, c) in strip_to_list(&strip) {
                        let base = vertices.len() as u32;
                        // CE gbxmodel triangles wind opposite to their stored
                        // vertex normals, so emit them reversed (`a, c, b`) to
                        // make winding agree with the normals — matching the
                        // General-101 Blender toolset, which reverses CE model
                        // triangles "to fix facing normals".
                        // All three corners or none: the triangle's indices
                        // assume three vertices were pushed for it.
                        let Some(corners) = [a, c, b].map(|vi| uv.element(vi as usize)).into_iter().collect::<Option<Vec<_>>>() else {
                            continue;
                        };
                        for v in corners {
                            let mut vert = read_ce_vertex(&v, local_table.as_deref());
                            // `read_ce_vertex` has already flipped V (`1 - v`), so
                            // the scale applies to the engine's `v` underneath:
                            // `1 - v * s`, the flip of what the preview draws.
                            // Scaling the flipped value shifted any fractional
                            // v-scale by `s - 1`.
                            for uv in &mut vert.uvs {
                                uv.x *= uv_scale[0];
                                uv.y = 1.0 - (1.0 - uv.y) * uv_scale[1];
                            }
                            vertices.push(vert);
                        }
                        triangles.push(JmsTriangle {
                            material: mat,
                            v: [base, base + 1, base + 2],
                            region: ri as i32,
                        });
                    }
                }
            }
        }
        Ok(Self { nodes: world_nodes, materials, markers, regions, vertices, triangles, ..Default::default() })
    }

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

    /// Walk a parsed `collision_model` tag and reconstruct the JMS
    /// scene from its BSP geometry. Vertices stay in their BSP's
    /// local space — pass a `render_model`-derived skeleton via
    /// [`Self::from_collision_model_with_skeleton`] if you want
    /// world-space placement (which is what embedded source JMSes
    /// carry).
    pub fn from_collision_model(tag: &TagFile) -> Result<Self, JmsError> {
        Self::build_collision_model(tag, None)
    }

    /// Same as [`Self::from_collision_model`] but composes each
    /// BSP's vertices through the skeleton's world-space transforms
    /// (chained from the render_model's local-space `default
    /// rotation`/`translation`). The lookup matches BSP node names
    /// against the supplied skeleton's node names — bones not found
    /// in the skeleton stay in BSP-local space.
    pub fn from_collision_model_with_skeleton(
        tag: &TagFile,
        skeleton: &[JmsNode],
    ) -> Result<Self, JmsError> {
        Self::build_collision_model(tag, Some(skeleton))
    }

    fn build_collision_model(tag: &TagFile, skeleton: Option<&[JmsNode]>) -> Result<Self, JmsError> {
        let root = tag.root();
        let mut nodes = read_phmo_nodes(&root)?;
        // A collision_model's own nodes carry names and parents but no
        // transforms, so the emitted armature was a pile of bones at the
        // origin even when a skeleton was supplied — the geometry landed
        // in the right place, the skeleton describing it did not.
        // `build_physics_model` has always overlaid the skeleton here.
        if let Some(skel) = skeleton {
            overlay_skeleton(&mut nodes, skel);
        }
        // Build name → world-transform map from the skeleton (if
        // provided). The skeleton is expected to be in world space
        // (e.g. the result of `from_render_model`).
        let bone_xform: Option<std::collections::HashMap<String, (RealQuaternion, RealPoint3d)>> =
            skeleton.map(|nodes| {
                nodes.iter().map(|n| (n.name.clone(), (n.rotation, n.translation))).collect()
            });
        let materials_block = root.field_path("materials").and_then(|f| f.as_block())
            .ok_or(JmsError::MissingField("materials"))?;
        let regions_block = root.field_path("regions").and_then(|f| f.as_block())
            .ok_or(JmsError::MissingField("regions"))?;

        let mut materials: Vec<JmsMaterial> = Vec::new();
        let mut vertices: Vec<JmsVertex> = Vec::new();
        let mut triangles: Vec<JmsTriangle> = Vec::new();

        for ri in 0..regions_block.len() {
            let region = regions_block.element(ri).unwrap();
            let region_name = region.read_string_id("name").unwrap_or_default();
            let perms = match region.field("permutations").and_then(|f| f.as_block()) {
                Some(b) => b, None => continue,
            };
            for pi in 0..perms.len() {
                let perm = perms.element(pi).unwrap();
                let perm_name = perm.read_string_id("name").unwrap_or_default();
                let bsps = match perm.field("bsps").and_then(|f| f.as_block()) {
                    Some(b) => b, None => continue,
                };
                for bi in 0..bsps.len() {
                    let bsp_elem = bsps.element(bi).unwrap();
                    let node_idx = bsp_elem.read_int_any("node index").map(|v| v as i16).unwrap_or(-1);
                    let bsp = match bsp_elem.field("bsp").and_then(|f| f.as_struct()) { Some(s) => s, None => continue };
                    let surfaces = match bsp.field("surfaces").and_then(|f| f.as_block()) { Some(b) => b, None => continue };
                    let edges = match bsp.field("edges").and_then(|f| f.as_block()) { Some(b) => b, None => continue };
                    let bsp_verts = match bsp.field("vertices").and_then(|f| f.as_block()) { Some(b) => b, None => continue };

                    // World transform for this BSP — looked up by
                    // the BSP's bone NAME in the supplied skeleton
                    // (collision_model nodes carry no transforms).
                    // None means we leave vertices in BSP-local
                    // space; matches what `from_collision_model`
                    // gives without a skeleton.
                    let bone_world = if let (Some(map), Some(node_block)) = (
                        bone_xform.as_ref(),
                        Some(&nodes),
                    ) {
                        node_block.get(node_idx as usize)
                            .map(|n| n.name.as_str())
                            .and_then(|name| map.get(name))
                            .copied()
                    } else { None };

                    let cell_label = format!("{} {}", perm_name, region_name);
                    Self::emit_collision_bsp(
                        &surfaces, &edges, &bsp_verts, node_idx, bone_world,
                        &materials_block, &cell_label, 0,
                        &mut materials, &mut vertices, &mut triangles,
                    );
                }
            }
        }

        Ok(Self { nodes, materials, vertices, triangles, ..Default::default() })
    }

    /// Walk a parsed Halo CE `model_collision_geometry` tag and
    /// reconstruct the JMS scene. CE stores collision BSPs per-node
    /// (`nodes[i]/bsps[j]`) with the surface/edge/vertex blocks
    /// directly inside each `bsps` element — there is no
    /// region/permutation/`bsp`-wrapper nesting and no skeleton
    /// composition (CE collision vertices are already in node-local
    /// space, and the node's own bind transform is not stored here).
    pub fn from_model_collision_geometry(tag: &TagFile) -> Result<Self, JmsError> {
        let root = tag.root();
        let nodes = read_nodes(&root).or_else(|_| read_phmo_nodes(&root))?;
        let materials_block = root.field_path("materials").and_then(|f| f.as_block())
            .ok_or(JmsError::MissingField("materials"))?;
        let nodes_block = root.field_path("nodes").and_then(|f| f.as_block())
            .ok_or(JmsError::MissingField("nodes"))?;

        let mut materials: Vec<JmsMaterial> = Vec::new();
        let mut vertices: Vec<JmsVertex> = Vec::new();
        let mut triangles: Vec<JmsTriangle> = Vec::new();
        // The old JMS writes a REGIONS section and Halo CE tool reads each
        // triangle's region index against it, so the tag's regions go out
        // in their own order and each triangle names its node's region.
        let mut regions: Vec<String> = root
            .field_path("regions")
            .and_then(|f| f.as_block())
            .map(|block| {
                // A region with no name is written as Baboon's collision
                // export writes it, so the two agree on what a file holds.
                (0..block.len())
                    .map(|r| {
                        block
                            .element(r)
                            .and_then(|region| region.read_string("name"))
                            .filter(|name| !name.is_empty())
                            .unwrap_or_else(|| format!("region {r}"))
                    })
                    .collect()
            })
            .unwrap_or_default();
        if regions.is_empty() {
            regions.push(CE_UNNAMED_REGION.to_owned());
        }

        for ni in 0..nodes_block.len() {
            let node = nodes_block.element(ni).unwrap();
            let node_name = node.read_string_id("name").or_else(|| node.read_string("name")).unwrap_or_default();
            let region = node.read_int_any("region").unwrap_or(-1);
            let region = if region >= 0 && (region as usize) < regions.len() { region as i32 } else { 0 };
            let bsps = match node.field("bsps").and_then(|f| f.as_block()) {
                Some(b) => b, None => continue,
            };
            for bi in 0..bsps.len() {
                let bsp = bsps.element(bi).unwrap();
                let surfaces = match bsp.field("surfaces").and_then(|f| f.as_block()) { Some(b) => b, None => continue };
                let edges = match bsp.field("edges").and_then(|f| f.as_block()) { Some(b) => b, None => continue };
                let bsp_verts = match bsp.field("vertices").and_then(|f| f.as_block()) { Some(b) => b, None => continue };
                Self::emit_collision_bsp(
                    &surfaces, &edges, &bsp_verts, ni as i16, None,
                    &materials_block, &node_name, region,
                    &mut materials, &mut vertices, &mut triangles,
                );
            }
        }

        Ok(Self { nodes, materials, regions, vertices, triangles, ..Default::default() })
    }

    /// Emit triangles for one collision BSP (a `surfaces`/`edges`/
    /// `vertices` triple) into the shared material/vertex/triangle
    /// accumulators. Shared by the H2/H3 `collision_model` walker and
    /// the CE `model_collision_geometry` walker — the only structural
    /// differences (per-node vs per-region nesting, point-vs-vector
    /// vertices, string-id-vs-string material names, index widths) are
    /// handled by the readers here, which accept either form.
    #[allow(clippy::too_many_arguments)]
    fn emit_collision_bsp(
        surfaces: &crate::api::TagBlock<'_>,
        edges: &crate::api::TagBlock<'_>,
        bsp_verts: &crate::api::TagBlock<'_>,
        node_idx: i16,
        bone_world: Option<(RealQuaternion, RealPoint3d)>,
        materials_block: &crate::api::TagBlock<'_>,
        cell_label: &str,
        // Each triangle's index into the old format's REGIONS; the modern
        // format carries the region in the material label and writes 0.
        region: i32,
        materials: &mut Vec<JmsMaterial>,
        vertices: &mut Vec<JmsVertex>,
        triangles: &mut Vec<JmsTriangle>,
    ) {
        // Build a (start_vertex, end_vertex, forward, reverse,
        // left_surface, right_surface) cache to avoid hammering the
        // as_struct API in the hot edge-walk loop.
        let edge_cache = crate::geometry::read_edge_rows(edges);

        // CE stores `point` as real_vector_3d, H2/H3 as real_point_3d
        // — read_point_or_vec accepts either.
        let vert_points: Vec<RealPoint3d> = (0..bsp_verts.len()).map(|k| {
            let local = read_point_or_vec(&bsp_verts.element(k).unwrap(), "point") * SCALE;
            if let Some((rot, trans)) = bone_world {
                // World = bone_translation + bone_rotation.rotate(local)
                trans + rot * local.as_vector()
            } else {
                local
            }
        }).collect();

        for si in 0..surfaces.len() {
            let surface = surfaces.element(si).unwrap();
            let first_edge = crate::geometry::index_field(&surface, "first edge");
            if first_edge < 0 { continue; }
            let surface_material = surface.read_int_any("material").unwrap_or(-1) as i32;

            // Edge-ring walk.
            let polygon = walk_surface_ring(si as i32, first_edge, &edge_cache);
            if polygon.len() < 3 { continue; }

            // Look up shader name for this surface's material.
            // H2/H3 store it as a string_id, CE as an inline string.
            let shader_name = if surface_material >= 0 && (surface_material as usize) < materials_block.len() {
                let m = materials_block.element(surface_material as usize).unwrap();
                // collision_model materials carry a `name`; structure-BSP
                // collision materials instead carry a `shader` tag_reference
                // — accept either, using the shader tag's basename.
                m.read_string_id("name").or_else(|| m.read_string("name"))
                    .or_else(|| m.read_tag_ref_path("shader").map(|p| {
                        crate::geometry::tag_path_basename(&p).unwrap_or("").to_owned()
                    }))
                    .unwrap_or_default()
            } else {
                "default".to_owned()
            };
            let jms_idx = material_slot(materials, shader_name, cell_label);

            // Triangle-fan the convex polygon.
            for k in 1..polygon.len() - 1 {
                let a = polygon[0];
                let b = polygon[k];
                let c = polygon[k + 1];
                let base = vertices.len() as u32;
                for &vi in &[a, b, c] {
                    let pos = vert_points.get(vi as usize).copied().unwrap_or(RealPoint3d::ZERO);
                    vertices.push(JmsVertex {
                        position: pos,
                        normal: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
                        tangent: None,
                        binormal: None,
                        node_sets: vec![(node_idx, 1.0)],
                        uvs: vec![crate::math::RealPoint2d::ZERO],
                        color: None,
                    });
                }
                triangles.push(JmsTriangle {
                    material: jms_idx,
                    v: [base, base + 1, base + 2],
                    region,
                });
            }
        }
    }

    /// Reconstruct the render JMS for a Halo CE
    /// `scenario_structure_bsp`. CE level geometry lives in
    /// `lightmaps[i]/materials[j]`: each material carries its own
    /// `uncompressed vertices` blob (an array of 56-byte
    /// position/normal/binormal/tangent/uv vertices) and a
    /// `[surfaces, surfaces+surface count)` range into the top-level
    /// `surfaces` triangle list, whose three `vertices` are local to
    /// that material's vertex array. Emits one JMS mesh with a
    /// single `frame` node (CE structure JMS form: no skeleton, no
    /// regions) and per-shader materials. Vertex floats are read
    /// little-endian: the vertex blob keeps its original byte order even
    /// though CE's structured fields are big-endian.
    pub fn from_scenario_structure_bsp_ce(tag: &TagFile) -> Result<Self, JmsError> {
        let root = tag.root();
        let global_surfaces = root.field_path("surfaces").and_then(|f| f.as_block())
            .ok_or(JmsError::MissingField("surfaces"))?;
        let lightmaps = root.field_path("lightmaps").and_then(|f| f.as_block())
            .ok_or(JmsError::MissingField("lightmaps"))?;

        // CE structure JMS still needs a node — a single root `frame`.
        let nodes = vec![JmsNode {
            name: "frame".to_owned(),
            parent: -1,
            rotation: RealQuaternion::IDENTITY,
            translation: RealPoint3d::ZERO,
        }];
        let mut materials: Vec<JmsMaterial> = Vec::new();
        let mut vertices: Vec<JmsVertex> = Vec::new();
        let mut triangles: Vec<JmsTriangle> = Vec::new();

        for li in 0..lightmaps.len() {
            let lm = lightmaps.element(li).unwrap();
            let mats = match lm.field("materials").and_then(|f| f.as_block()) {
                Some(b) => b, None => continue,
            };
            for mi in 0..mats.len() {
                let material = mats.element(mi).unwrap();
                // `vertex buffers[0]` describes the rendered vertices,
                // `[1]` the lightmap vertices that follow them in the blob.
                let nverts = material.field("vertex buffers").and_then(|f| f.as_array())
                    .and_then(|a| a.element(0))
                    .and_then(|b| b.read_int_any("count")).unwrap_or(0) as usize;
                let surf_start = material.read_int_any("surfaces").unwrap_or(0) as i64;
                let surf_count = material.read_int_any("surface count").unwrap_or(0) as i64;
                let blob = match material.field("uncompressed vertices").and_then(|f| f.as_data()) {
                    Some(b) => b, None => continue,
                };
                // The rendered vertex is 56 bytes — position(3)
                // normal(3) binormal(3) tangent(3) uv(2), 14 floats.
                // The blob holds two CONTIGUOUS arrays: the rendered
                // vertices (56 B each) followed by the lightmap
                // vertices (normal(3)+uv(2), 20 B each) when present —
                // so blob.len() is 56*n or 76*n, but the rendered
                // array is always the leading 56*n bytes at stride 56.
                // (Matches invader's `uncompressed_vertices[v]` indexing
                // by sizeof(UncompressedRenderedVertex)=56.) Floats are
                // little-endian — the vertex blob keeps original LE byte
                // order even though CE's structured fields are big-endian.
                if nverts == 0 { continue; }
                const STRIDE: usize = 56;
                let avail = blob.len() / STRIDE;
                let n = nverts.min(avail);
                let base = vertices.len() as u32;
                for v in 0..n {
                    let o = v * STRIDE;
                    let f = |k: usize| {
                        let p = o + k * 4;
                        f32::from_le_bytes([blob[p], blob[p + 1], blob[p + 2], blob[p + 3]])
                    };
                    vertices.push(JmsVertex {
                        position: RealPoint3d { x: f(0) * SCALE, y: f(1) * SCALE, z: f(2) * SCALE },
                        normal: RealVector3d { i: f(3), j: f(4), k: f(5) },
                        // 56-byte rendered vertex: binormal floats 6-8, tangent 9-11.
                        binormal: Some(RealVector3d { i: f(6), j: f(7), k: f(8) }),
                        tangent: Some(RealVector3d { i: f(9), j: f(10), k: f(11) }),
                        node_sets: vec![(0, 1.0)],
                        // Stored V-down like a gbxmodel's vertices; the
                        // level's source JMS holds `1 - v` for every one.
                        uvs: vec![crate::math::RealPoint2d { x: f(12), y: 1.0 - f(13) }],
                        color: None,
                    });
                }

                // Material slot, keyed by shader basename.
                let shader_name = material.read_tag_ref_path("shader")
                    .map(|p| crate::geometry::tag_path_basename(&p).unwrap_or("").to_owned())
                    .unwrap_or_else(|| "default".to_owned());
                let jms_idx = match materials.iter().position(|m| m.name == shader_name) {
                    Some(i) => i as i32,
                    None => {
                        let slot = materials.len() + 1;
                        materials.push(JmsMaterial {
                            name: shader_name.clone(),
                            material_name: format!("({}) {}", slot, shader_name),
                        });
                        (materials.len() - 1) as i32
                    }
                };

                for si in surf_start..(surf_start + surf_count) {
                    if si < 0 || si as usize >= global_surfaces.len() { continue; }
                    let s = global_surfaces.element(si as usize).unwrap();
                    let Some(corners) = s.field("vertices").and_then(|f| f.as_array()) else { continue };
                    let corner = |i: usize| corners.element(i).and_then(|c| c.read_int_any("a")).unwrap_or(-1);
                    let (v0, v1, v2) = (corner(0), corner(1), corner(2));
                    if v0 < 0 || v1 < 0 || v2 < 0 { continue; }
                    let (v0, v1, v2) = (v0 as u32, v1 as u32, v2 as u32);
                    if (v0 as usize) >= n || (v1 as usize) >= n || (v2 as usize) >= n { continue; }
                    triangles.push(JmsTriangle {
                        material: jms_idx,
                        v: [base + v0, base + v1, base + v2],
                        region: 0,
                    });
                }
            }
        }

        // One region, which every triangle's 0 names: a REGIONS count of
        // zero would leave those indices pointing at nothing.
        let regions = vec![CE_UNNAMED_REGION.to_owned()];
        Ok(Self { nodes, materials, regions, vertices, triangles, ..Default::default() })
    }

    /// Reconstruct the collision JMS for a Halo CE
    /// `scenario_structure_bsp`. The structure's collision lives in the
    /// `collision bsp` block (planes/surfaces/edges/vertices, the same
    /// edge-ring shape as `model_collision_geometry`); material names
    /// come from the `collision materials` block's `shader` tag-refs.
    /// Vertices stay in world space (BSP geometry is already there).
    pub fn from_scenario_structure_bsp_ce_collision(tag: &TagFile) -> Result<Self, JmsError> {
        let root = tag.root();
        let materials_block = root.field_path("collision materials").and_then(|f| f.as_block())
            .ok_or(JmsError::MissingField("collision materials"))?;
        let coll_bsps = root.field_path("collision bsp").and_then(|f| f.as_block())
            .ok_or(JmsError::MissingField("collision bsp"))?;

        let nodes = vec![JmsNode {
            name: "frame".to_owned(),
            parent: -1,
            rotation: RealQuaternion::IDENTITY,
            translation: RealPoint3d::ZERO,
        }];
        let mut materials: Vec<JmsMaterial> = Vec::new();
        let mut vertices: Vec<JmsVertex> = Vec::new();
        let mut triangles: Vec<JmsTriangle> = Vec::new();

        for bi in 0..coll_bsps.len() {
            let bsp = coll_bsps.element(bi).unwrap();
            let surfaces = match bsp.field("surfaces").and_then(|f| f.as_block()) { Some(b) => b, None => continue };
            let edges = match bsp.field("edges").and_then(|f| f.as_block()) { Some(b) => b, None => continue };
            let bsp_verts = match bsp.field("vertices").and_then(|f| f.as_block()) { Some(b) => b, None => continue };
            Self::emit_collision_bsp(
                &surfaces, &edges, &bsp_verts, 0, None,
                &materials_block, "collision", 0,
                &mut materials, &mut vertices, &mut triangles,
            );
        }

        // One region for the triangles' 0 to name, as the render JMS has.
        let regions = vec![CE_UNNAMED_REGION.to_owned()];
        Ok(Self { nodes, materials, regions, vertices, triangles, ..Default::default() })
    }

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

    /// Serialize as JMS text at the given format `version`. Use
    /// [`crate::game::Game::jms_version`] to pick it per engine: 8200
    /// (Halo CE), 8210 (Halo 2), 8213 (Halo 3+). The in-memory section
    /// data is version-neutral; this method emits the version-correct
    /// field layout, with every 8205–8213 difference taken from
    /// [`JmsLayout::for_version`], the same table the parser reads with.
    /// Section ordering and helper comments match the embedded source
    /// files so byte-diffs against artist originals stay focused on the
    /// data. The older 8200 layout (region section, child/sibling nodes,
    /// 2-node vertices) is a separate path added with the Halo CE reader.
    pub fn write<W: Write>(&self, w: &mut W, version: u16) -> Result<(), JmsError> {
        // The old (Halo CE, <= 8200) format is structurally different — a
        // bare numeric layout with child/sibling node links, a separate
        // REGIONS section, two-influence vertices, and per-triangle region
        // indices — so it has its own writer.
        if version <= 8200 {
            return self.write_jms_old(w, version);
        }
        writeln!(w, ";### VERSION ###")?;
        writeln!(w, "{version}")?;
        writeln!(w)?;

        // (modern format continues below)
        self.write_modern_after_version(w, JmsLayout::for_version(version))
    }

    /// Old (Halo CE, <= 8200) bare JMS: no comment scaffolding, child/
    /// sibling node links (8197), name+texture materials (8197), a
    /// dedicated REGIONS section (8197), two-influence vertices (8199:
    /// node0 / pos / normal / node1 / node1-weight / uv / unused), and
    /// per-triangle region indices (8198).
    ///
    /// Nodes are held in world space, in the H2/H3 quaternion convention; Halo
    /// CE tool.exe reads them parent-relative and builds each node's matrix
    /// from the *conjugate* of the stored quaternion (`sub_4391E0`,
    /// `sub_4CAB60`), so each is written as `inverse(parent) * node`,
    /// conjugated — the values a gbxmodel's own `nodes` block holds.
    fn write_jms_old<W: Write>(&self, w: &mut W, version: u16) -> Result<(), JmsError> {
        writeln!(w, "{version}")?;
        writeln!(w, "0")?; // node list checksum (unused by importers)

        let (children, siblings) = derive_child_sibling(&self.nodes);
        writeln!(w, "{}", self.nodes.len())?;
        for (i, n) in self.nodes.iter().enumerate() {
            let (rotation, translation) = parent_relative_node(&self.nodes, i);
            writeln!(w, "{}", name_token(&n.name))?;
            writeln!(w, "{}", children[i])?;
            writeln!(w, "{}", siblings[i])?;
            write_floats(w, &rotation.conjugate().to_array())?;
            write_floats(w, &translation.to_array())?;
        }

        writeln!(w, "{}", self.materials.len())?;
        for m in &self.materials {
            writeln!(w, "{}", name_token(&m.name))?;
            writeln!(w, "{}", m.material_name)?; // 8197 "texture path" slot
        }

        writeln!(w, "{}", self.markers.len())?;
        for m in &self.markers {
            writeln!(w, "{}", name_token(&m.name))?;
            // Region -1: Halo CE tool.exe gives the marker the region of the
            // nearest vertex skinned to its node (`sub_42C350`).
            writeln!(w, "-1")?;
            writeln!(w, "{}", m.node_index)?;
            // Node-local in every version; only the quaternion convention
            // differs, as for nodes.
            write_floats(w, &m.rotation.conjugate().to_array())?;
            write_floats(w, &m.translation.to_array())?;
            write_floats(w, &[m.radius])?;
        }

        writeln!(w, "{}", self.regions.len())?;
        for r in &self.regions {
            writeln!(w, "{r}")?;
        }

        writeln!(w, "{}", self.vertices.len())?;
        for v in &self.vertices {
            let n0 = v.node_sets.first().copied().unwrap_or((-1, 0.0));
            let n1 = v.node_sets.get(1).copied().unwrap_or((-1, 0.0));
            writeln!(w, "{}", n0.0)?;
            write_floats(w, &v.position.to_array())?;
            write_floats(w, &v.normal.to_array())?;
            writeln!(w, "{}", n1.0)?;
            write_floats(w, &[n1.1])?;
            let uv = v.uvs.first().map(|u| u.to_array()).unwrap_or([0.0, 0.0]);
            write_floats(w, &uv)?;
            writeln!(w, "0")?; // unused flag
        }

        writeln!(w, "{}", self.triangles.len())?;
        for t in &self.triangles {
            writeln!(w, "{}", t.region)?;
            writeln!(w, "{}", t.material)?;
            writeln!(w, "{}\t{}\t{}", t.v[0], t.v[1], t.v[2])?;
        }
        Ok(())
    }

    fn write_modern_after_version<W: Write>(
        &self, w: &mut W, layout: JmsLayout,
    ) -> Result<(), JmsError> {
        writeln!(w, ";### NODES ###")?;
        writeln!(w, "{}", self.nodes.len())?;
        writeln!(w, ";\t<name>")?;
        writeln!(w, ";\t<parent node index>")?;
        writeln!(w, ";\t<default rotation <i,j,k,w>>")?;
        writeln!(w, ";\t<default translation <x,y,z>>")?;
        writeln!(w)?;
        for (i, n) in self.nodes.iter().enumerate() {
            writeln!(w, ";NODE {i}")?;
            writeln!(w, "{}", name_token(&n.name))?;
            writeln!(w, "{}", n.parent)?;
            write_floats(w, &n.rotation.to_array())?;
            write_floats(w, &n.translation.to_array())?;
            writeln!(w)?;
        }

        writeln!(w, ";### MATERIALS ###")?;
        writeln!(w, "{}", self.materials.len())?;
        writeln!(w, ";\t<name>")?;
        writeln!(w, ";\t<material name>")?;
        writeln!(w)?;
        for (i, m) in self.materials.iter().enumerate() {
            writeln!(w, ";MATERIAL {i}")?;
            writeln!(w, "{}", name_token(&m.name))?;
            writeln!(w, "{}", m.material_name)?;
            writeln!(w)?;
        }

        writeln!(w, ";### MARKERS ###")?;
        writeln!(w, "{}", self.markers.len())?;
        writeln!(w, ";\t<name>")?;
        writeln!(w, ";\t<node index>")?;
        writeln!(w, ";\t<rotation <i,j,k,w>>")?;
        writeln!(w, ";\t<translation <x,y,z>>")?;
        writeln!(w, ";\t<radius>")?;
        writeln!(w)?;
        for (i, m) in self.markers.iter().enumerate() {
            writeln!(w, ";MARKER {i}")?;
            writeln!(w, "{}", name_token(&m.name))?;
            writeln!(w, "{}", m.node_index)?;
            write_floats(w, &m.rotation.to_array())?;
            write_floats(w, &m.translation.to_array())?;
            write_floats(w, &[m.radius])?;
            writeln!(w)?;
        }

        writeln!(w, ";### INSTANCE XREF PATHS ###")?;
        writeln!(w, "0")?;
        writeln!(w, ";\t<path>")?;
        writeln!(w, ";\t<name>")?;
        writeln!(w)?;

        writeln!(w, ";### INSTANCE MARKERS ###")?;
        writeln!(w, "0")?;
        writeln!(w, ";\t<name>")?;
        writeln!(w, ";\t<unique identifier>")?;
        writeln!(w, ";\t<path index>")?;
        writeln!(w, ";\t<rotation <i,j,k,w>>")?;
        writeln!(w, ";\t<translation <x,y,z>>")?;
        writeln!(w)?;

        writeln!(w, ";### VERTICES ###")?;
        writeln!(w, "{}", self.vertices.len())?;
        writeln!(w, ";\t<position>")?;
        writeln!(w, ";\t<normal>")?;
        writeln!(w, ";\t<node influences count>")?;
        writeln!(w, ";\t\t<node influences <index, weight>>")?;
        writeln!(w, ";\t\t<...>")?;
        writeln!(w, ";\t<texture coordinate count>")?;
        writeln!(w, ";\t\t<texture coordinates <u,v>>")?;
        writeln!(w, ";\t\t<...>")?;
        if layout.vertex_color {
            writeln!(w, ";\t\t<vertex color <r,g,b>>")?;
            writeln!(w, ";\t\t<...>")?;
        }
        writeln!(w)?;
        for (i, v) in self.vertices.iter().enumerate() {
            writeln!(w, ";VERTEX {i}")?;
            write_floats(w, &v.position.to_array())?;
            write_floats(w, &v.normal.to_array())?;
            writeln!(w, "{}", v.node_sets.len())?;
            for (idx, wt) in &v.node_sets {
                writeln!(w, "{}", idx)?;
                write_floats(w, &[*wt])?;
            }
            writeln!(w, "{}", v.uvs.len())?;
            for uv in &v.uvs {
                write_floats(w, &uv.to_array())?;
            }
            if layout.vertex_color {
                let c = v.color.unwrap_or_default();
                write_floats(w, &[c.x, c.y, c.z])?;
            }
            writeln!(w)?;
        }

        writeln!(w, ";### TRIANGLES ###")?;
        writeln!(w, "{}", self.triangles.len())?;
        writeln!(w, ";\t<material index>")?;
        writeln!(w, ";\t<vertex indices <v0,v1,v2>>")?;
        writeln!(w)?;
        for (i, t) in self.triangles.iter().enumerate() {
            writeln!(w, ";TRIANGLE {i}")?;
            writeln!(w, "{}", t.material)?;
            writeln!(w, "{}\t{}\t{}", t.v[0], t.v[1], t.v[2])?;
            writeln!(w)?;
        }

        // Phmo / coll trailing sections. Section headers + helper
        // comment lines mirror the embedded source JMS layout
        // exactly so byte diffs stay focused on data. Sections that
        // we don't currently populate (CAR_WHEEL, POINT_TO_POINT,
        // PRISMATIC, BOUNDING SPHERE, SKYLIGHT) emit empty, and only in
        // the versions whose reader expects them.
        if layout.physics {
            self.write_physics_sections(w, layout)?;
        }

        for (name, helps) in EMPTY_SECTIONS_TRAILING {
            let present = match *name {
                "CAR_WHEEL" | "POINT_TO_POINT" | "PRISMATIC" => layout.extra_constraints,
                "BOUNDING SPHERE" => layout.bounding_sphere,
                "SKYLIGHT" => layout.skylight,
                _ => true,
            };
            if !present {
                continue;
            }
            writeln!(w, ";### {name} ###")?;
            writeln!(w, "0")?;
            for h in *helps { writeln!(w, ";\t{h}")?; }
            writeln!(w)?;
        }
        writeln!(w)?;
        Ok(())
    }

    /// SPHERES through HINGES, the sections a JMS carries from 8206 on.
    fn write_physics_sections<W: Write>(&self, w: &mut W, layout: JmsLayout) -> Result<(), JmsError> {
        writeln!(w, ";### SPHERES ###")?;
        writeln!(w, "{}", self.spheres.len())?;
        for h in shape_headers(layout, &["<rotation <i,j,k,w>>", "<translation <x,y,z>>", "<radius>"]) {
            writeln!(w, ";\t{h}")?;
        }
        writeln!(w)?;
        for (i, s) in self.spheres.iter().enumerate() {
            writeln!(w, ";SPHERE {i}")?;
            writeln!(w, "{}", s.name)?;
            writeln!(w, "{}", s.parent)?;
            if layout.shape_material {
                writeln!(w, "{}", s.material)?;
            }
            write_floats(w, &s.rotation.to_array())?;
            write_floats(w, &s.translation.to_array())?;
            write_floats(w, &[s.radius])?;
            writeln!(w)?;
        }

        writeln!(w, ";### BOXES ###")?;
        writeln!(w, "{}", self.boxes.len())?;
        for h in shape_headers(layout, &["<rotation <i,j,k,w>>", "<translation <x,y,z>>", "<width (x)>", "<length (y)>", "<height (z)>"]) {
            writeln!(w, ";\t{h}")?;
        }
        writeln!(w)?;
        for (i, b) in self.boxes.iter().enumerate() {
            writeln!(w, ";BOX {i}")?;
            writeln!(w, "{}", b.name)?;
            writeln!(w, "{}", b.parent)?;
            if layout.shape_material {
                writeln!(w, "{}", b.material)?;
            }
            write_floats(w, &b.rotation.to_array())?;
            write_floats(w, &b.translation.to_array())?;
            write_floats(w, &[b.width])?;
            write_floats(w, &[b.length])?;
            write_floats(w, &[b.height])?;
            writeln!(w)?;
        }

        writeln!(w, ";### CAPSULES ###")?;
        writeln!(w, "{}", self.capsules.len())?;
        for h in shape_headers(layout, &["<rotation <i,j,k,w>>", "<translation <x,y,z>>", "<height>", "<radius>"]) {
            writeln!(w, ";\t{h}")?;
        }
        writeln!(w)?;
        for (i, c) in self.capsules.iter().enumerate() {
            writeln!(w, ";CAPSULE {i}")?;
            writeln!(w, "{}", c.name)?;
            writeln!(w, "{}", c.parent)?;
            if layout.shape_material {
                writeln!(w, "{}", c.material)?;
            }
            write_floats(w, &c.rotation.to_array())?;
            write_floats(w, &c.translation.to_array())?;
            write_floats(w, &[c.height])?;
            write_floats(w, &[c.radius])?;
            writeln!(w)?;
        }

        writeln!(w, ";### CONVEX SHAPES ###")?;
        writeln!(w, "{}", self.convex_shapes.len())?;
        // The 8213 source variant we observed (masterchief_ragdoll.jms)
        // omits the "height" field that 8207 carried — emit
        // name/parent/material/rotation/translation/vertex_count then
        // the vertex list directly.
        for h in shape_headers(layout, &["<rotation <i,j,k,w>>", "<translation <x,y,z>>", "<vertex count>", "<...vertices>"]) {
            writeln!(w, ";\t{h}")?;
        }
        writeln!(w)?;
        for (i, c) in self.convex_shapes.iter().enumerate() {
            writeln!(w, ";CONVEX SHAPE {i}")?;
            writeln!(w, "{}", c.name)?;
            writeln!(w, "{}", c.parent)?;
            if layout.shape_material {
                writeln!(w, "{}", c.material)?;
            }
            write_floats(w, &c.rotation.to_array())?;
            write_floats(w, &c.translation.to_array())?;
            writeln!(w, "{}", c.vertices.len())?;
            for v in &c.vertices {
                write_floats(w, &v.to_array())?;
            }
            writeln!(w)?;
        }

        writeln!(w, ";### RAGDOLLS ###")?;
        writeln!(w, "{}", self.ragdolls.len())?;
        {
            let mut headers: Vec<&str> = vec!["<name>", "<attached index>", "<referenced index>", "<attached transform>", "<reference transform>", "<min twist>", "<max twist>", "<min cone>", "<max cone>", "<min plane>", "<max plane>"];
            if layout.ragdoll_friction { headers.push("<friction limit>"); }
            for h in headers { writeln!(w, ";\t{h}")?; }
        }
        writeln!(w)?;
        for (i, r) in self.ragdolls.iter().enumerate() {
            writeln!(w, ";RAGDOLL {i}")?;
            writeln!(w, "{}", r.name)?;
            writeln!(w, "{}", r.attached)?;
            writeln!(w, "{}", r.referenced)?;
            write_floats(w, &r.attached_rotation.to_array())?;
            write_floats(w, &r.attached_translation.to_array())?;
            write_floats(w, &r.referenced_rotation.to_array())?;
            write_floats(w, &r.referenced_translation.to_array())?;
            write_floats(w, &[r.min_twist])?;
            write_floats(w, &[r.max_twist])?;
            write_floats(w, &[r.min_cone])?;
            write_floats(w, &[r.max_cone])?;
            write_floats(w, &[r.min_plane])?;
            write_floats(w, &[r.max_plane])?;
            if layout.ragdoll_friction {
                write_floats(w, &[r.friction_limit])?;
            }
            writeln!(w)?;
        }

        writeln!(w, ";### HINGES ###")?;
        writeln!(w, "{}", self.hinges.len())?;
        for h in ["<name>", "<body A index>", "<body B index>", "<body A transform>", "<body B transform>", "<is limited>", "<friction limit>", "<min angle>", "<max angle>"] {
            writeln!(w, ";\t{h}")?;
        }
        writeln!(w)?;
        for (i, h) in self.hinges.iter().enumerate() {
            writeln!(w, ";HINGE {i}")?;
            writeln!(w, "{}", h.name)?;
            writeln!(w, "{}", h.body_a)?;
            writeln!(w, "{}", h.body_b)?;
            write_floats(w, &h.a_rotation.to_array())?;
            write_floats(w, &h.a_translation.to_array())?;
            write_floats(w, &h.b_rotation.to_array())?;
            write_floats(w, &h.b_translation.to_array())?;
            writeln!(w, "{}", h.is_limited)?;
            write_floats(w, &[h.friction_limit])?;
            write_floats(w, &[h.min_angle])?;
            write_floats(w, &[h.max_angle])?;
            writeln!(w)?;
        }

        Ok(())
    }
}

//================================================================================
// Node / material / marker / geometry walkers
//================================================================================

/// Read a 3-component field that may be declared as either
/// `real_point_3d` or `real_vector_3d` (the classic engines differ from
/// gen3+ on several geometry fields).
pub(crate) fn read_point_or_vec(s: &TagStruct<'_>, name: &str) -> RealPoint3d {
    match s.field(name).and_then(|f| f.value()) {
        Some(TagFieldData::RealPoint3d(p)) => p,
        Some(TagFieldData::RealVector3d(v)) => RealPoint3d { x: v.i, y: v.j, z: v.k },
        _ => RealPoint3d::ZERO,
    }
}

/// Derive the (first-child, next-sibling) index pair for each node from
/// the flat parent links — the form the old 8197 JMS node section uses.
/// `-1` where there is no child / sibling.
fn derive_child_sibling(nodes: &[JmsNode]) -> (Vec<i32>, Vec<i32>) {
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

fn read_nodes(root: &TagStruct<'_>) -> Result<Vec<JmsNode>, JmsError> {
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
fn ce_reorient_rest(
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
#[cfg(feature = "iostore")]
pub(crate) fn metahuman_face_transform(
    face_bones: &[crate::iostore::skeletal_mesh::SkelBone],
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
    let rf = xform_dir(x, [fr[0] - fl[0], fr[1] - fl[1], fr[2] - fl[2]]);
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
fn parent_relative_node(nodes: &[JmsNode], index: usize) -> (RealQuaternion, RealPoint3d) {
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
fn chain_local_to_world(local: &[JmsNode]) -> Vec<JmsNode> {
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

//================================================================================
// physics_model walkers
//================================================================================

/// Give a phmo/coll node list the rest-pose transforms it does not store,
/// matched by bone name. Bones absent from the skeleton keep identity, so a
/// collision tag shared with a differently-rigged model degrades to unposed
/// rather than to wrong.
fn overlay_skeleton(nodes: &mut [JmsNode], skeleton: &[JmsNode]) {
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
fn read_phmo_nodes(root: &TagStruct<'_>) -> Result<Vec<JmsNode>, JmsError> {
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
fn build_phmo_parent_lookup(root: &TagStruct<'_>) -> std::collections::HashMap<(i64, i64), i32> {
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

/// The region a Halo CE JMS names when the tag gives it none to name: a
/// structure BSP has no regions, and a collision model without any still
/// needs one for its triangles' region index to point at.
const CE_UNNAMED_REGION: &str = "unnamed";

const SHAPE_TYPE_SPHERE: i64 = 0;
const SHAPE_TYPE_PILL: i64 = 1;
const SHAPE_TYPE_BOX: i64 = 2;
const SHAPE_TYPE_POLYHEDRON: i64 = 4;
/// Havok `hkpListShape` — a bag of child shapes, sliced out of the flat
/// `list shapes` block.
const SHAPE_TYPE_LIST: i64 = 14;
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

fn read_phmo_spheres(root: &TagStruct<'_>, parents: &std::collections::HashMap<(i64, i64), i32>) -> Vec<JmsSphere> {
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

/// The index-buffer run a UE mesh section draws. `base_index` and the
/// triangle count come from the package unchecked, so a section that
/// starts past the buffer draws nothing (slicing it would panic) and one
/// that runs past the end stops there.
#[cfg_attr(not(feature = "iostore"), allow(dead_code))]
fn section_indices(indices: &[u32], base_index: u32, num_triangles: u32) -> &[u32] {
    let start = base_index as usize;
    let end = start.saturating_add((num_triangles as usize).saturating_mul(3)).min(indices.len());
    indices.get(start..end).unwrap_or(&[])
}

/// How many `polyhedron four vectors` elements a polyhedron owns,
/// starting at `offset` in a block of `available` elements. The size is
/// read from the tag, so a negative one counts as none and one running
/// past the block stops at its end: either would otherwise loop for
/// close to `usize::MAX` iterations or overflow the running offset.
fn four_vector_run(size: Option<i128>, offset: usize, available: usize) -> usize {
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

/// A name as the writer puts it on its own line. The reader, like
/// tool's, skips blank lines, so an empty name would drop a token and
/// shift every field after it; it is written as `unnamed` instead.
fn name_token(name: &str) -> &str {
    if name.trim().is_empty() { "unnamed" } else { name }
}

/// A JMS pill's origin: the tip of its bottom cap, one radius beyond
/// `bottom` away from `top`. A pill whose ends coincide is a sphere with no
/// axis; its rotation comes out as the identity, so the body runs up local
/// +Z and the tip is one radius below `bottom`. Without that the origin
/// stayed at the cap's centre and the sphere sat a radius too high.
fn pill_anchor(bottom: RealVector3d, top: RealVector3d, radius: f32) -> RealVector3d {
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

fn read_phmo_h2_boxes(root: &TagStruct<'_>, parent_map: &std::collections::HashMap<(i64, i64), i32>, name_to_node: &std::collections::HashMap<String, i32>, default_node: i32) -> Vec<JmsBox> {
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

/// A gbxmodel permutation's markers, in the H2/H3 quaternion convention every
/// `JmsFile` holds: a gbxmodel stores the conjugate, as it does for a node. A
/// marker can repeat across permutations, and the JMS needs it once.
fn read_gbxmodel_permutation_markers(perm: &TagStruct<'_>, markers: &mut Vec<JmsMarker>) {
    let Some(block) = perm.field("markers").and_then(|f| f.as_block()) else {
        return;
    };
    for mi in 0..block.len() {
        let m = block.element(mi).unwrap();
        let marker = JmsMarker {
            name: m.read_string("name").unwrap_or_default(),
            node_index: crate::render_model::marker_node_index(&m),
            rotation: m.read_quat("rotation").conjugate(),
            translation: m.read_point3d("translation") * SCALE,
            radius: -1.0,
        };
        let repeats = markers.iter().any(|other| {
            other.name == marker.name
                && other.node_index == marker.node_index
                && other.translation == marker.translation
                && other.rotation == marker.rotation
        });
        if !repeats {
            markers.push(marker);
        }
    }
}

fn read_markers(root: &TagStruct<'_>) -> Result<Vec<JmsMarker>, JmsError> {
    // The modern JMS (8205+) has no separate region/permutation columns for
    // markers — that scoping is encoded IN the marker name as
    // `(<permutation> <region>)<name>` (e.g. `(base l_pod)fx_boost`). Global
    // markers (region index -1) keep the plain group name. Build a name table
    // so we can reconstruct that prefix the way tool.exe / the H3 exporter does.
    let region_perms = read_region_permutation_names(root);
    let block = root.field_path("marker groups").and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("marker groups"))?;
    let mut out = Vec::new();
    for i in 0..block.len() {
        let g = block.element(i).unwrap();
        let group_name = g.read_string_id("name").unwrap_or_default();
        let inner = match g.field("markers").and_then(|f| f.as_block()) {
            Some(b) => b, None => continue,
        };
        for j in 0..inner.len() {
            let m = inner.element(j).unwrap();
            let region_index = m.read_int_any("region index").unwrap_or(-1);
            let permutation_index = m.read_int_any("permutation index").unwrap_or(-1);
            out.push(JmsMarker {
                name: marker_display_name(&group_name, region_index, permutation_index, &region_perms),
                node_index: crate::render_model::marker_node_index(&m),
                rotation: m.read_quat("rotation"),
                translation: m.read_point3d("translation") * SCALE,
                // Tool's own JMS writer (H3 `sub_1400E99D0`) emits a
                // marker's radius as its scale × 100, the factor positions
                // take; a schema with no `scale` keeps the unset `-1`.
                radius: m.read_real("scale").map_or(-1.0, |scale| scale * SCALE),
            });
        }
    }
    Ok(out)
}

/// Region → (region name, permutation names) table, indexed by region /
/// permutation index. Markers reference their scope via these indices.
fn read_region_permutation_names(root: &TagStruct<'_>) -> Vec<(String, Vec<String>)> {
    let mut regions = Vec::new();
    let Some(rblock) = root.field_path("regions").and_then(|f| f.as_block()) else {
        return regions;
    };
    for ri in 0..rblock.len() {
        let region = rblock.element(ri).unwrap();
        let region_name = region.read_string_id("name").unwrap_or_default();
        let mut perms = Vec::new();
        if let Some(pblock) = region.field("permutations").and_then(|f| f.as_block()) {
            for pi in 0..pblock.len() {
                perms.push(pblock.element(pi).unwrap().read_string_id("name").unwrap_or_default());
            }
        }
        regions.push((region_name, perms));
    }
    regions
}

/// Compose a marker's JMS name from its group name and region/permutation
/// scope. Mirrors the H3 exporter convention: `(<permutation> <region>)<name>`
/// for scoped markers, plain `<name>` for global ones (region index < 0).
fn marker_display_name(
    group_name: &str,
    region_index: i128,
    permutation_index: i128,
    region_perms: &[(String, Vec<String>)],
) -> String {
    if region_index < 0 {
        return group_name.to_string();
    }
    let Some((region_name, perms)) = region_perms.get(region_index as usize) else {
        return group_name.to_string();
    };
    let perm_name = if permutation_index >= 0 {
        perms.get(permutation_index as usize).map(String::as_str)
    } else {
        None
    };
    match perm_name {
        Some(perm) => format!("({perm} {region_name}){group_name}"),
        // Region-scoped but applies to every permutation.
        None => format!("({region_name}){group_name}"),
    }
}

/// The JMS materials, each mesh part's material, and the meshes in emit order.
type BuiltMaterials = (Vec<JmsMaterial>, HashMap<(usize, usize), i32>, Vec<usize>);

/// Region × permutation walker that builds:
/// - the JMS material list (one per unique `(shader, perm-region)` cell);
///   a mesh several cells share takes the first cell's label, and the
///   later cells add no materials for it
/// - a `(mesh_index, part_index) → jms_material_index` lookup
/// - the mesh-emit order (only meshes referenced by some `(region, perm)`)
fn build_materials(root: &TagStruct<'_>) -> Result<BuiltMaterials, JmsError> {
    let mats_block = root.field_path("materials").and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("materials"))?;
    let regions_block = root.field_path("regions").and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("regions"))?;
    let meshes = root.field_path("render geometry/meshes").and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("render geometry/meshes"))?;

    let mut materials: Vec<JmsMaterial> = Vec::new();
    let mut part_material_map: HashMap<(usize, usize), i32> = HashMap::new();
    let mut mesh_emit_order: Vec<usize> = Vec::new();

    for ri in 0..regions_block.len() {
        let region = regions_block.element(ri).unwrap();
        let region_name = region.read_string_id("name").unwrap_or_default();
        let perms = match region.field("permutations").and_then(|f| f.as_block()) {
            Some(b) => b, None => continue,
        };
        for pi in 0..perms.len() {
            let perm = perms.element(pi).unwrap();
            let perm_name = perm.read_string_id("name").unwrap_or_default();
            let mesh_idx = perm.read_int_any("mesh index").unwrap_or(-1);
            let mesh_count = perm.read_int_any("mesh count").unwrap_or(0);
            if mesh_idx < 0 || mesh_count <= 0 { continue; }
            for mi_off in 0..mesh_count as usize {
                let mi = mesh_idx as usize + mi_off;
                if mi >= meshes.len() { continue; }
                // A mesh several (region, permutation) cells share is emitted
                // once, labelled with the first cell that names it, as the
                // Halo 2 builder does with its sections: a later cell
                // relabelling it would leave the first cell's materials in the
                // file with no triangles.
                if mesh_emit_order.contains(&mi) { continue; }
                mesh_emit_order.push(mi);
                let mesh = meshes.element(mi).unwrap();
                let parts = match mesh.field("parts").and_then(|f| f.as_block()) {
                    Some(b) => b, None => continue,
                };
                for part_i in 0..parts.len() {
                    let part = parts.element(part_i).unwrap();
                    let shader_idx = part.read_int_any("render method index").unwrap_or(0);
                    let shader_name = if shader_idx >= 0 && (shader_idx as usize) < mats_block.len() {
                        let m = mats_block.element(shader_idx as usize).unwrap();
                        let path = m.read_tag_ref_path("render method").unwrap_or_default();
                        crate::geometry::tag_path_basename(&path).unwrap_or("default").to_owned()
                    } else {
                        "default".to_owned()
                    };
                    let cell_label = format!("{} {}", perm_name, region_name);
                    let jms_idx = material_slot(&mut materials, shader_name, &cell_label);
                    part_material_map.insert((mi, part_i), jms_idx);
                }
            }
        }
    }
    Ok((materials, part_material_map, mesh_emit_order))
}

fn build_geometry(
    root: &TagStruct<'_>,
    part_material_map: &HashMap<(usize, usize), i32>,
    mesh_emit_order: &[usize],
    bounds: &CompressionBounds,
) -> Result<(Vec<JmsVertex>, Vec<JmsTriangle>), JmsError> {
    let pmt_block = root.field_path("render geometry/per mesh temporary")
        .and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("render geometry/per mesh temporary"))?;
    let meshes_block = root.field_path("render geometry/meshes")
        .and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("render geometry/meshes"))?;

    let node_maps = root.field_path("render geometry").and_then(|f| f.as_struct())
        .map(|geo| crate::render_model::read_per_mesh_node_map(&geo))
        .unwrap_or_default();

    let mut vertices: Vec<JmsVertex> = Vec::new();
    let mut triangles: Vec<JmsTriangle> = Vec::new();

    for &mi in mesh_emit_order {
        if mi >= pmt_block.len() { continue; }
        let pmt = pmt_block.element(mi).unwrap();
        let mesh = meshes_block.element(mi).unwrap();

        // A rigid mesh rides its `rigid node index`; the influence its raw
        // vertices carry is palette-local, never the node to bind to.
        let vt = crate::geometry::mesh_vertex_type(&mesh);
        // And its vertices decompress by that type, not the flags word.
        let bounds = bounds.for_vertex_type(vt);
        let rigid_node = crate::render_model::mesh_rigid_node(&mesh);
        // Otherwise a mesh with a node palette indexes it, not the skeleton.
        let node_map = node_maps.get(mi).map(Vec::as_slice).unwrap_or(&[]);

        let raw_v = pmt.field("raw vertices").and_then(|f| f.as_block())
            .ok_or(JmsError::MissingField("per mesh temporary[i]/raw vertices"))?;
        // An empty mesh has no index block either (most of Halo 4
        // storm_masterchief_solo's 416); it adds nothing, it isn't an error.
        if raw_v.is_empty() { continue; }
        let mut decoded = DecodedVertices::new(raw_v, &bounds);
        // 16-bit indices, or 32-bit for meshes too big to address with 16
        // (e.g. bigmuthafucka with 103k unique vertices), widened to u32 —
        // `JmsTriangle.v` is u32 already.
        //
        // Default to "triangle strip" — what every MCC render mesh
        // observed uses. The schema enum value 5 = triangle strip. A strip
        // is read so its 16-bit restarts split it: left as 0xFFFF they only
        // dropped the bridging windows, and every segment after an odd-length
        // one came out with its winding reversed.
        let is_strip = mesh_is_triangle_strip(&mesh);
        let indices = read_mesh_indices_for(&pmt, is_strip)
            .ok_or(JmsError::MissingField("per mesh temporary[i]/raw indices"))?;

        let parts = mesh.field("parts").and_then(|f| f.as_block())
            .ok_or(JmsError::MissingField("meshes[i]/parts"))?;
        for pi in 0..parts.len() {
            let part = parts.element(pi).unwrap();
            let material_index = part_material_map.get(&(mi, pi)).copied().unwrap_or(0);
            // `index start` / `index count` field types differ per
            // engine: H3 declares them as `short_integer` (signed
            // i16, where values >32767 wrap to negative); H4 widened
            // them to `long_integer` (signed i32, no wrap below 2^31).
            // If the raw value is negative, fall back to the H3 u16
            // wrap; otherwise use it directly. This handles both
            // builds without per-engine branching.
            // The count wraps the same way, so a negative one is a part of
            // more than 32,767 indices, not an empty part.
            let start = index_start(part.read_int_any("index start").unwrap_or(0));
            let count = index_count(part.read_int_any("index count").unwrap_or(0));
            if count == 0 || start >= indices.len() { continue; }
            let end = start.saturating_add(count).min(indices.len());
            let part_indices = &indices[start..end];

            let tris: Vec<(u32, u32, u32)> = if is_strip {
                strip_to_list_u32(part_indices)
            } else {
                part_indices.as_chunks::<3>().0.iter().map(|c| (c[0], c[1], c[2])).collect()
            };

            for (a, b, c) in tris {
                let corners = [a, b, c];
                // All three corners or none: a triangle's indices assume three
                // vertices were pushed for it.
                if !corners.iter().all(|&vi| decoded.contains(vi)) { continue; }
                let base = vertices.len() as u32;
                for vi in corners {
                    let mut jv = decoded.get(vi).clone();
                    if let Some(node) = rigid_node {
                        jv.node_sets = vec![(node, 1.0)];
                    } else if !node_map.is_empty() {
                        for (node, _) in &mut jv.node_sets {
                            if let Some(&global) = usize::try_from(*node).ok().and_then(|l| node_map.get(l)) {
                                *node = global as i16;
                            }
                        }
                    }
                    vertices.push(jv);
                }
                triangles.push(JmsTriangle {
                    material: material_index,
                    v: [base, base + 1, base + 2],
                                region: 0,
                });
            }
        }
    }
    Ok((vertices, triangles))
}

/// Walk `instance placements[]` and bake each as additional triangles
/// referencing `meshes[instance_mesh_index].subparts[i]`. No-op when
/// `instance mesh index < 0` or there are no placements.
///
/// Per-placement transform mirrors Foundry's `InstancePlacement.matrix`:
/// the 3×3 rotation has `(forward, left, up)` as columns and `position`
/// as the translation column. `scale` is applied to the vertex before
/// rotation. Vertex weights are overridden to a single bone — the
/// placement's `node_index` — since the runtime engine attaches the
/// instance to that bone rather than the original mesh's skin weights.
///
/// Material naming: each placement gets a unique JMS material slot whose
/// `material_name` is `(slot) <placement_name>`, so they appear as
/// distinct named pieces in Blender. Shader name is inherited from the
/// subpart's referenced `parts[].render method index`.
fn append_instance_geometry(
    root: &TagStruct<'_>,
    materials: &mut Vec<JmsMaterial>,
    vertices: &mut Vec<JmsVertex>,
    triangles: &mut Vec<JmsTriangle>,
    bounds: &CompressionBounds,
) -> Result<(), JmsError> {
    let instance_mesh_index = root.read_int_any("instance mesh index").unwrap_or(-1);
    if instance_mesh_index < 0 { return Ok(()); }
    let instance_mesh_index = instance_mesh_index as usize;

    let placements = match root.field("instance placements").and_then(|f| f.as_block()) {
        Some(b) if !b.is_empty() => b,
        _ => return Ok(()),
    };

    let mats_block = root.field_path("materials").and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("materials"))?;
    let meshes_block = root.field_path("render geometry/meshes")
        .and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("render geometry/meshes"))?;
    let pmt_block = root.field_path("render geometry/per mesh temporary")
        .and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("render geometry/per mesh temporary"))?;

    if instance_mesh_index >= meshes_block.len() || instance_mesh_index >= pmt_block.len() {
        return Ok(());
    }
    let mesh = meshes_block.element(instance_mesh_index).unwrap();
    let pmt = pmt_block.element(instance_mesh_index).unwrap();
    let bounds = bounds.for_mesh(&mesh);

    let raw_v = pmt.field("raw vertices").and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("per mesh temporary[i]/raw vertices"))?;
    let mut decoded = DecodedVertices::new(raw_v, &bounds);
    let is_strip = mesh_is_triangle_strip(&mesh);
    let indices = read_mesh_indices_for(&pmt, is_strip)
        .ok_or(JmsError::MissingField("per mesh temporary[i]/raw indices"))?;

    let parts = mesh.field("parts").and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("meshes[i]/parts"))?;
    let subparts = mesh.field("subparts").and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("meshes[i]/subparts"))?;

    for ii in 0..placements.len() {
        let placement = placements.element(ii).unwrap();
        let name = placement.read_string_id("name").unwrap_or_else(|| format!("instance_{ii}"));
        let node_index = placement.read_int_any("node_index").map(|v| v as i16).unwrap_or(-1);
        let scale = placement.read_real("scale").unwrap_or(1.0);
        let forward = placement.read_vec3("forward");
        let left = placement.read_vec3("left");
        let up = placement.read_vec3("up");
        let position = placement.read_point3d("position") * SCALE;
        // A negative scale mirrors the copy: the position takes the sign
        // through the pre-scale, but the normal must take it too and the
        // winding must reverse, or the copy exports inside out.
        let mirrored = scale < 0.0;
        let normal_sign = if mirrored { -1.0 } else { 1.0 };

        // Pair instance i with subpart i. Skip silently if the runtime
        // tag has fewer subparts than placements (defensive — should
        // never happen in practice).
        let subpart = match subparts.element(ii) { Some(s) => s, None => continue };
        let part_index = subpart.read_int_any("part index").unwrap_or(-1);
        // H3: short_integer (i16, may wrap negative); H4: long_integer
        // (i32, no wrap < 2^31). See `build_geometry` for the same fix.
        let start = index_start(subpart.read_int_any("index start").unwrap_or(0));
        let count = index_count(subpart.read_int_any("index count").unwrap_or(0));
        if count == 0 || start >= indices.len() { continue; }
        let end = start.saturating_add(count).min(indices.len());
        let part_indices = &indices[start..end];

        // Resolve the shader name via parts[part_index].render method
        // index. Falls back to "default" so we never lose triangles
        // even on malformed tags.
        let shader_name = if part_index >= 0 && (part_index as usize) < parts.len() {
            let part = parts.element(part_index as usize).unwrap();
            let shader_idx = part.read_int_any("render method index").unwrap_or(0);
            if shader_idx >= 0 && (shader_idx as usize) < mats_block.len() {
                let m = mats_block.element(shader_idx as usize).unwrap();
                let path = m.read_tag_ref_path("render method").unwrap_or_default();
                crate::geometry::tag_path_basename(&path).unwrap_or("default").to_owned()
            } else { "default".to_owned() }
        } else { "default".to_owned() };

        let slot = materials.len() + 1;
        let material_index = materials.len() as i32;
        materials.push(JmsMaterial {
            name: shader_name,
            material_name: format!("({}) {}", slot, name),
        });

        let tris: Vec<(u32, u32, u32)> = if is_strip {
            strip_to_list_u32(part_indices)
        } else {
            part_indices.as_chunks::<3>().0.iter().map(|c| (c[0], c[1], c[2])).collect()
        };

        for (a, b, c) in tris {
            let corners = [a, b, c];
            // All three corners or none: a triangle's indices assume three
            // vertices were pushed for it.
            if !corners.iter().all(|&vi| decoded.contains(vi)) { continue; }
            let base = vertices.len() as u32;
            for vi in corners {
                let mut jv = decoded.get(vi).clone();
                // Transform vertex by placement basis. Foundry packs
                // `(forward, left, up)` as columns of the 3×3 rotation,
                // i.e. `new = forward*x + left*y + up*z + position`,
                // with the vertex pre-scaled.
                let p = jv.position;
                let sx = p.x * scale; let sy = p.y * scale; let sz = p.z * scale;
                jv.position = crate::math::RealPoint3d {
                    x: forward.i * sx + left.i * sy + up.i * sz + position.x,
                    y: forward.j * sx + left.j * sy + up.j * sz + position.y,
                    z: forward.k * sx + left.k * sy + up.k * sz + position.z,
                };
                let n = jv.normal;
                jv.normal = crate::math::RealVector3d {
                    i: (forward.i * n.i + left.i * n.j + up.i * n.k) * normal_sign,
                    j: (forward.j * n.i + left.j * n.j + up.j * n.k) * normal_sign,
                    k: (forward.k * n.i + left.k * n.j + up.k * n.k) * normal_sign,
                };
                // Override skin weights — instance is rigidly attached
                // to its placement bone, regardless of mesh-N's original
                // multi-bone weights.
                jv.node_sets.clear();
                if node_index >= 0 {
                    jv.node_sets.push((node_index, 1.0));
                }
                vertices.push(jv);
            }
            triangles.push(JmsTriangle {
                material: material_index,
                v: if mirrored { [base, base + 2, base + 1] } else { [base, base + 1, base + 2] },
                                region: 0,
            });
        }
    }
    Ok(())
}

/// The JMS material slot for `shader_name` in the cell `cell_label`
/// (`"{permutation} {region}"`), added as `(slot) {cell_label}` if it is new.
///
/// The cell is compared exactly. Matching the stored name's *ending* made a
/// `damaged base` cell reuse an `undamaged base` slot.
fn material_slot(materials: &mut Vec<JmsMaterial>, shader_name: String, cell_label: &str) -> i32 {
    let in_cell = |m: &JmsMaterial| {
        m.material_name.split_once(") ").is_some_and(|(_, label)| label == cell_label)
    };
    if let Some(index) = materials.iter().position(|m| m.name == shader_name && in_cell(m)) {
        return index as i32;
    }
    let slot = materials.len() + 1;
    materials.push(JmsMaterial { name: shader_name, material_name: format!("({slot}) {cell_label}") });
    (materials.len() - 1) as i32
}

/// A mesh's raw vertices, each decoded on first use and kept. The JMS output
/// is unwelded — every triangle corner gets its own copy — and a strip mesh
/// shares a vertex between ~6 triangles, so decoding per corner decoded (and
/// looked up every field of) each vertex that many times.
struct DecodedVertices<'a, 'b> {
    block: crate::api::TagBlock<'a>,
    bounds: &'b CompressionBounds,
    decoded: Vec<Option<JmsVertex>>,
}

impl<'a, 'b> DecodedVertices<'a, 'b> {
    fn new(block: crate::api::TagBlock<'a>, bounds: &'b CompressionBounds) -> Self {
        Self { block, bounds, decoded: vec![None; block.len()] }
    }

    /// Whether `index` names a vertex of the mesh.
    fn contains(&self, index: u32) -> bool {
        (index as usize) < self.decoded.len()
    }

    /// The vertex at `index`, which [`Self::contains`] must have accepted.
    fn get(&mut self, index: u32) -> &JmsVertex {
        let (block, bounds) = (self.block, self.bounds);
        self.decoded[index as usize].get_or_insert_with(|| {
            read_vertex(&block.element(index as usize).expect("index checked by contains"), bounds)
        })
    }
}

fn read_vertex(v: &TagStruct<'_>, bounds: &CompressionBounds) -> JmsVertex {
    let raw_pos = v.read_point3d("position");
    let position = bounds.decompress_position(raw_pos) * SCALE;
    // The "normal" schema field is `real_point_3d` despite being a
    // direction — JMS exporters treat it as a vector once read.
    let normal = v.read_point3d("normal").as_vector();
    let raw_uv = v.read_point2d("texcoord");
    let texcoord = bounds.decompress_texcoord(raw_uv);
    let mut node_sets = Vec::with_capacity(4);
    if let (Some(idx_arr), Some(wt_arr)) = (
        v.field("node indices").and_then(|f| f.as_array()),
        v.field("node weights").and_then(|f| f.as_array()),
    ) {
        for k in 0..idx_arr.len().min(wt_arr.len()) {
            let idx_e = idx_arr.element(k).unwrap();
            let wt_e = wt_arr.element(k).unwrap();
            // The same unsigned node byte the preview reads, so nodes
            // 128-255 do not sign-extend into negative indices.
            let idx = idx_e.fields().next().and_then(|f| f.value())
                .and_then(|value| crate::render_model::node_index_byte(&value))
                .map_or(-1, i16::from);
            let wt = wt_e.fields().next().and_then(|f| f.value())
                .and_then(|v| if let TagFieldData::Real(r) = v { Some(r) } else { None })
                .unwrap_or(0.0);
            if wt > 0.0 { node_sets.push((idx, wt)); }
        }
    }
    JmsVertex {
        position, normal, node_sets,
        tangent: None, binormal: None,
        uvs: vec![crate::math::RealPoint2d { x: texcoord.x, y: 1.0 - texcoord.y }],
        // Every gen3 `raw_vertex_block` carries one, and the importer
        // writes it back, so it survives a round trip.
        color: match v.field("vertex color").and_then(|f| f.value()) {
            Some(TagFieldData::RealPoint3d(color)) => Some(color),
            _ => None,
        },
    }
}

/// Read one Halo 2 `raw vertices[]` element into a JMS vertex. Positions
/// and texcoords are already decompressed floats (the per-section
/// compression bounds are vestigial), so no dequantization is applied.
/// Node influences are left empty: they depend on the section, and the
/// caller fills them through [`crate::render_model::H2SectionSkin`].
pub(crate) fn read_h2_vertex(v: &TagStruct<'_>) -> JmsVertex {
    let position = v.read_point3d("position") * SCALE;
    // H2 declares the vertex normal as `real_vector_3d` (Halo 3 used
    // `real_point_3d`).
    let normal = v.read_vec3("normal");
    let uv = v.read_point2d("texcoord");
    // H2 raw vertices carry the engine's authored tangent-space basis.
    let read_basis = |name: &str| {
        let b = v.read_vec3(name);
        (b.i * b.i + b.j * b.j + b.k * b.k > 0.25).then_some(b)
    };
    JmsVertex {
        position,
        normal,
        tangent: read_basis("tangent"),
        binormal: read_basis("binormal"),
        // Skinning needs the section (its node map and classification):
        // [`crate::render_model::H2SectionSkin`] resolves it.
        node_sets: Vec::new(),
        uvs: vec![crate::math::RealPoint2d { x: uv.x, y: 1.0 - uv.y }],
        color: None,
    }
}

/// Read one Halo CE `uncompressed vertices[]` element into a JMS vertex.
/// Node binding is the fixed two-influence `node0/node1` index+weight pair,
/// through the part's local node table when the model has one.
fn read_ce_vertex(v: &TagStruct<'_>, local_nodes: Option<&[i32]>) -> JmsVertex {
    let position = v.read_point3d("position") * SCALE;
    let normal = v.read_vec3("normal");
    let uv = v.read_point2d("texture coords");
    let node_sets = crate::render_model::gbxmodel_vertex_influences(v, local_nodes)
        .into_iter()
        .filter(|&(node, weight)| node >= 0 && weight > 0.0)
        .map(|(node, weight)| (node as i16, weight))
        .collect();
    JmsVertex {
        position,
        normal,
        tangent: None,
        binormal: None,
        node_sets,
        uvs: vec![crate::math::RealPoint2d { x: uv.x, y: 1.0 - uv.y }],
        color: None,
    }
}

//================================================================================
// Writer helpers
//================================================================================

const EMPTY_SECTIONS_TRAILING: &[(&str, &[&str])] = &[
    ("CAR_WHEEL", &["<name>", "<chassis index>", "<wheel index>", "<chassis transform>", "<wheel transform>", "<suspension transform>", "<suspension min limit>", "<suspension max limit>"]),
    ("POINT_TO_POINT", &["<name>", "<body A index>", "<body B index>", "<body A transform>", "<body B transform>", "<constraint type>", "<x min>", "<x max>", "<y min>", "<y max>", "<z min>", "<z max>", "<spring length>"]),
    ("PRISMATIC", &["<name>", "<body A index>", "<body B index>", "<body A transform>", "<body B transform>", "<is limited>", "<friction limit>", "<min limit>", "<max limit>"]),
    ("BOUNDING SPHERE", &["<translation <x,y,z>>", "<radius>"]),
    ("SKYLIGHT", &["<direction <x,y,z>>", "<radiant intensity <x,y,z>>", "<solid angle>"]),
];

/// Which optional parts a modern (8205–8213) JMS carries.
///
/// One table for the writer and [`JmsFile::parse`], so the two cannot
/// disagree about a version. Each gate is the comparison the MCC tools'
/// own JMS reader makes (`intermediate_geometry_jms.cpp`; H3 `tool.exe`
/// `sub_1400E5200` and its section readers, and H2 `halo2_mcc_tool.exe`
/// `sub_46925A`, which accepts 8197–8210 and agrees on every gate it has).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JmsLayout {
    /// A `<vertex color <r,g,b>>` after each vertex's texture
    /// coordinates. Read when the version is above 8210.
    pub vertex_color: bool,
    /// SPHERES, BOXES, CAPSULES, CONVEX SHAPES, RAGDOLLS and HINGES.
    /// Read when the version is above 8205; an 8205 file ends after
    /// TRIANGLES.
    pub physics: bool,
    /// A `<material>` index on each sphere, box, capsule and convex shape,
    /// after `<parent>`. Read when the version is above 8206; below that
    /// Tool sets the material to -1.
    pub shape_material: bool,
    /// The BOUNDING SPHERE section. Read when the version is above 8208.
    pub bounding_sphere: bool,
    /// The CAR WHEEL, POINT TO POINT and PRISMATIC sections, after HINGES.
    /// Read when the version is above 8209.
    pub extra_constraints: bool,
    /// The SKYLIGHT section, last in the file. Read when the version is
    /// above 8211.
    pub skylight: bool,
    /// A `<friction limit>` closing each ragdoll. Read when the version is
    /// above 8212; H2's reader, which tops out at 8210, never reads one.
    pub ragdoll_friction: bool,
}

impl JmsLayout {
    /// The layout of JMS `version`, for 8205 and above.
    pub const fn for_version(version: u16) -> Self {
        Self {
            vertex_color: version > 8210,
            physics: version > 8205,
            shape_material: version > 8206,
            bounding_sphere: version > 8208,
            extra_constraints: version > 8209,
            skylight: version > 8211,
            ragdoll_friction: version > 8212,
        }
    }
}

/// A primitive section's helper comments: name, parent, the material when
/// the version has one, then the section's own fields.
fn shape_headers<'a>(layout: JmsLayout, rest: &[&'a str]) -> Vec<&'a str> {
    let mut out = vec!["<name>", "<parent>"];
    if layout.shape_material {
        out.push("<material>");
    }
    out.extend_from_slice(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::{four_vector_run, section_indices};
    use super::marker_display_name;
    use super::material_slot;
    use super::{overlay_skeleton, JmsFile, JmsNode};
    use crate::math::{RealPoint3d, RealQuaternion};

    /// A gen3 raw vertex's colour is read, so a render_model -> JMS ->
    /// render_model round trip keeps it rather than writing black.
    #[test]
    fn a_gen3_raw_vertex_keeps_its_colour() {
        use crate::fields::TagFieldData;
        let mut tag = crate::file::TagFile::new(crate::test_kits::definition("haloreach_mcc/render_model.json")).unwrap();
        let color = RealPoint3d { x: 0.25, y: 0.5, z: 1.0 };
        {
            let mut root = tag.root_mut();
            let mut pmt = root.field_path_mut("render geometry/per mesh temporary").unwrap();
            let mut pmt = pmt.as_block_mut().unwrap();
            let m = pmt.add_element();
            let mut mesh = pmt.element_mut(m).unwrap();
            let mut raw = mesh.field_mut("raw vertices").unwrap();
            let mut raw = raw.as_block_mut().unwrap();
            let v = raw.add_element();
            raw.element_mut(v).unwrap().field_mut("vertex color").unwrap().set(TagFieldData::RealPoint3d(color)).unwrap();
        }
        let root = tag.root();
        let raw = root.field_path("render geometry/per mesh temporary").unwrap().as_block().unwrap();
        let mesh = raw.element(0).unwrap();
        let vertex = mesh.field("raw vertices").unwrap().as_block().unwrap().element(0).unwrap();
        let jms = super::read_vertex(&vertex, &crate::geometry::CompressionBounds::identity());
        assert_eq!(jms.color, Some(color));
    }

    /// A gen3 marker's scale exports as its radius at the position factor,
    /// as Tool writes it, and a node past 127 keeps its node.
    #[test]
    fn a_marker_exports_its_scale_as_a_radius_and_keeps_a_high_node() {
        use crate::fields::TagFieldData;
        let mut tag = crate::file::TagFile::new(crate::test_kits::definition("halo3_mcc/render_model.json")).unwrap();
        {
            let mut root = tag.root_mut();
            let mut groups = root.field_mut("marker groups").unwrap();
            let mut groups = groups.as_block_mut().unwrap();
            let g = groups.add_element();
            let mut group = groups.element_mut(g).unwrap();
            let mut markers = group.field_mut("markers").unwrap();
            let mut markers = markers.as_block_mut().unwrap();
            let m = markers.add_element();
            let mut marker = markers.element_mut(m).unwrap();
            marker.field_mut("scale").unwrap().set(TagFieldData::Real(1.0)).unwrap();
            marker.field_mut("node index").unwrap().set(TagFieldData::CharInteger(-1)).unwrap();
        }
        let markers = super::read_markers(&tag.root()).unwrap();
        assert!((markers[0].radius - 1.0 * super::SCALE).abs() < 1e-4, "{}", markers[0].radius);
        assert_eq!(markers[0].node_index, 255);
    }

    /// A mesh two permutations share is labelled with the first one, and the
    /// second leaves no material behind with no triangles.
    #[test]
    fn a_shared_mesh_keeps_the_first_cells_label_and_leaves_no_orphan_material() {
        use crate::fields::TagFieldData;
        use crate::tag_writer::string_id;
        let mut tag = crate::file::TagFile::new(crate::test_kits::definition("halo3_mcc/render_model.json")).unwrap();
        {
            let mut root = tag.root_mut();
            let mut meshes = root.field_path_mut("render geometry/meshes").unwrap();
            let mut meshes = meshes.as_block_mut().unwrap();
            let m = meshes.add_element();
            let mut mesh = meshes.element_mut(m).unwrap();
            let mut parts = mesh.field_mut("parts").unwrap();
            let mut parts = parts.as_block_mut().unwrap();
            let p = parts.add_element();
            parts.element_mut(p).unwrap().field_mut("render method index").unwrap().set(TagFieldData::ShortBlockIndex(-1)).unwrap();
        }
        {
            let mut root = tag.root_mut();
            let mut regions = root.field_mut("regions").unwrap();
            let mut regions = regions.as_block_mut().unwrap();
            let r = regions.add_element();
            let mut region = regions.element_mut(r).unwrap();
            region.field_mut("name").unwrap().set(string_id("body")).unwrap();
            let mut perms = region.field_mut("permutations").unwrap();
            let mut perms = perms.as_block_mut().unwrap();
            for name in ["base", "damaged"] {
                let p = perms.add_element();
                let mut perm = perms.element_mut(p).unwrap();
                perm.field_mut("name").unwrap().set(string_id(name)).unwrap();
                perm.field_mut("mesh index").unwrap().set(TagFieldData::ShortInteger(0)).unwrap();
                perm.field_mut("mesh count").unwrap().set(TagFieldData::ShortInteger(1)).unwrap();
            }
        }
        let (materials, parts, order) = super::build_materials(&tag.root()).unwrap();
        assert_eq!(order, vec![0]);
        let labels: Vec<&str> = materials.iter().map(|m| m.material_name.as_str()).collect();
        assert_eq!(materials.len(), 1, "{labels:?}");
        assert!(labels[0].ends_with("base body"), "{labels:?}");
        assert_eq!(parts.get(&(0, 0)), Some(&0));
    }

    /// A Halo CE collision model's JMS lists the tag's regions, and each
    /// triangle names its node's region; a CE structure BSP's lists one
    /// region for its triangles' 0 to name.
    #[test]
    fn halo_ce_collision_triangles_name_a_region_the_file_lists() {
        use crate::fields::TagFieldData;
        let mut tag = crate::file::TagFile::new(crate::test_kits::definition("haloce_mcc/model_collision_geometry.json")).unwrap();
        {
            let mut root = tag.root_mut();
            let mut regions = root.field_mut("regions").unwrap();
            let mut regions = regions.as_block_mut().unwrap();
            for name in ["body", "head"] {
                let r = regions.add_element();
                regions.element_mut(r).unwrap().field_mut("name").unwrap().set(TagFieldData::String(name.into())).unwrap();
            }
        }
        {
            let mut root = tag.root_mut();
            let mut nodes = root.field_mut("nodes").unwrap();
            let mut nodes = nodes.as_block_mut().unwrap();
            let n = nodes.add_element();
            let mut node = nodes.element_mut(n).unwrap();
            node.field_mut("name").unwrap().set(TagFieldData::String("head".into())).unwrap();
            node.field_mut("region").unwrap().set(TagFieldData::ShortBlockIndex(1)).unwrap();
            node.field_mut("parent node").unwrap().set(TagFieldData::ShortBlockIndex(-1)).unwrap();
            node.field_mut("next sibling node").unwrap().set(TagFieldData::ShortBlockIndex(-1)).unwrap();
            node.field_mut("first child node").unwrap().set(TagFieldData::ShortBlockIndex(-1)).unwrap();
            let mut bsps = node.field_mut("bsps").unwrap();
            let mut bsps = bsps.as_block_mut().unwrap();
            let b = bsps.add_element();
            let mut bsp = bsps.element_mut(b).unwrap();
            {
                let mut surfaces = bsp.field_mut("surfaces").unwrap();
                let mut surfaces = surfaces.as_block_mut().unwrap();
                let s = surfaces.add_element();
                let mut surface = surfaces.element_mut(s).unwrap();
                surface.field_mut("first edge").unwrap().set(TagFieldData::LongInteger(0)).unwrap();
                surface.field_mut("material").unwrap().set(TagFieldData::ShortInteger(-1)).unwrap();
            }
            {
                // One triangle, its three edges all on surface 0's left.
                let mut edges = bsp.field_mut("edges").unwrap();
                let mut edges = edges.as_block_mut().unwrap();
                for k in 0..3i32 {
                    let e = edges.add_element();
                    let mut edge = edges.element_mut(e).unwrap();
                    for (field, value) in [
                        ("start vertex", k),
                        ("end vertex", (k + 1) % 3),
                        ("forward edge", (k + 1) % 3),
                        ("reverse edge", -1),
                        ("left surface", 0),
                        ("right surface", -1),
                    ] {
                        edge.field_mut(field).unwrap().set(TagFieldData::LongInteger(value)).unwrap();
                    }
                }
            }
            let mut vertices = bsp.field_mut("vertices").unwrap();
            let mut vertices = vertices.as_block_mut().unwrap();
            for x in [0.0f32, 1.0, 0.0] {
                let v = vertices.add_element();
                let point = TagFieldData::RealPoint3d(RealPoint3d { x, y: x, z: 0.0 });
                vertices.element_mut(v).unwrap().field_mut("point").unwrap().set(point).unwrap();
            }
        }
        let jms = JmsFile::from_model_collision_geometry(&tag).unwrap();
        assert_eq!(jms.regions, ["body", "head"]);
        assert_eq!(jms.triangles.iter().map(|t| t.region).collect::<Vec<_>>(), [1]);

        let sbsp = crate::file::TagFile::new(crate::test_kits::definition("haloce_mcc/scenario_structure_bsp.json")).unwrap();
        let collision = JmsFile::from_scenario_structure_bsp_ce_collision(&sbsp).unwrap();
        assert_eq!(collision.regions, [super::CE_UNNAMED_REGION]);
    }

    /// A kit's tags folder from the environment variable `var` (a kit root,
    /// or its `tags` folder), or `None` with a note that the test skipped.
    fn kit_tags(var: &str) -> Option<std::path::PathBuf> {
        let Some(root) = std::env::var_os(var).map(std::path::PathBuf::from) else {
            eprintln!("skipping: set {var}");
            return None;
        };
        Some(if root.join("tags").is_dir() { root.join("tags") } else { root })
    }

    #[test]
    fn a_pill_with_no_height_anchors_below_its_centre() {
        use crate::math::RealVector3d;
        let centre = RealVector3d { i: 1.0, j: 2.0, k: 3.0 };
        let tip = super::pill_anchor(centre, centre, 0.5);
        assert!((tip.i - 1.0).abs() < 1e-6 && (tip.j - 2.0).abs() < 1e-6 && (tip.k - 2.5).abs() < 1e-6, "{tip:?}");
        let top = RealVector3d { i: 1.0, j: 2.0, k: 5.0 };
        let tip = super::pill_anchor(centre, top, 0.5);
        assert!((tip.k - 2.5).abs() < 1e-6, "{tip:?}");
    }

    #[test]
    fn an_empty_node_or_material_name_does_not_shift_the_file() {
        use crate::jms::JmsMaterial;
        for version in [8205u16, 8213] {
            let jms = JmsFile {
                nodes: vec![JmsNode {
                    name: String::new(),
                    parent: -1,
                    rotation: RealQuaternion::IDENTITY,
                    translation: RealPoint3d::default(),
                }],
                materials: vec![JmsMaterial { name: String::new(), material_name: "(1) default default".into() }],
                ..Default::default()
            };
            let mut out = Vec::new();
            jms.write(&mut out, version).unwrap();
            let (back, _) = JmsFile::parse(&String::from_utf8(out).unwrap()).expect("reparses");
            assert_eq!(back.nodes.len(), 1, "version {version}");
            assert_eq!(back.nodes[0].name, "unnamed");
            assert_eq!(back.materials[0].name, "unnamed");
        }
    }

    /// The hinge legend is written whole, the way the artist files carry it.
    #[test]
    fn the_hinge_legend_closes_its_last_bracket() {
        let mut out = Vec::new();
        JmsFile::default().write(&mut out, 8213).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains(";\t<max angle>\n"), "{text}");
    }

    /// A section whose base index is past the index buffer draws nothing
    /// instead of slicing backwards, and one running off the end stops there.
    #[test]
    fn a_section_past_the_index_buffer_draws_nothing_rather_than_panicking() {
        let indices = [0u32, 1, 2, 3, 4, 5];
        assert!(section_indices(&indices, 9, 1).is_empty());
        assert_eq!(section_indices(&indices, 3, 5), &[3, 4, 5]);
        assert_eq!(section_indices(&indices, 0, 1), &[0, 1, 2]);
        assert!(section_indices(&indices, u32::MAX, u32::MAX).is_empty());
    }

    /// A negative `four vectors size` owns no elements, and a size running
    /// past the block is clamped to what is left of it.
    #[test]
    fn a_negative_or_oversized_four_vector_count_is_clamped_to_the_block() {
        assert_eq!(four_vector_run(Some(-1), 0, 10), 0);
        assert_eq!(four_vector_run(Some(i128::MIN), 0, 10), 0);
        assert_eq!(four_vector_run(Some(4), 8, 10), 2);
        assert_eq!(four_vector_run(Some(4), 12, 10), 0);
        assert_eq!(four_vector_run(Some(3), 2, 10), 3);
        assert_eq!(four_vector_run(None, 0, 10), 0);
    }

    /// A cell reuses only its own slot, not one whose label ends the same way
    /// (`active shield` vs `inactive shield`, from instantcover).
    #[test]
    fn a_material_cell_is_matched_exactly() {
        let mut materials = Vec::new();
        assert_eq!(material_slot(&mut materials, "glow".into(), "inactive shield"), 0);
        assert_eq!(material_slot(&mut materials, "glow".into(), "active shield"), 1);
        assert_eq!(material_slot(&mut materials, "glow".into(), "inactive shield"), 0);
        assert_eq!(material_slot(&mut materials, "base".into(), "active shield"), 2);
        assert_eq!(materials[1].material_name, "(2) active shield");
    }

    fn node(name: &str, x: f32) -> JmsNode {
        JmsNode {
            name: name.to_owned(),
            parent: -1,
            rotation: RealQuaternion::IDENTITY,
            translation: RealPoint3d { x, y: 0.0, z: 0.0 },
        }
    }

    /// A collision/physics tag stores bone names and parents but no transforms.
    /// The rest pose has to be laid over it by name -- and a bone the skeleton
    /// does not have must stay put rather than pick up a neighbour's transform.
    #[test]
    fn skeleton_overlay_poses_bones_by_name() {
        let mut nodes = vec![node("hip_l", 0.0), node("not_in_skeleton", 0.0), node("head_m", 0.0)];
        let skeleton = vec![node("head_m", 80.0), node("hip_l", 24.0)];
        overlay_skeleton(&mut nodes, &skeleton);
        assert_eq!(nodes[0].translation.x, 24.0);
        assert_eq!(nodes[1].translation.x, 0.0);
        assert_eq!(nodes[2].translation.x, 80.0);
    }

    /// A pill is stored as two end centres, but JMS gives it an origin and an
    /// orientation and leaves the consumer to build the body along its own
    /// local +Z. So the emitted rotation has to carry +Z onto `top - bottom`:
    /// reconstructing both ends from what we write must land back on the tag's
    /// own `bottom` and `top`, each pushed out by one radius.
    ///
    /// Carrying -Z instead points every pill backwards out of its own anchor
    /// and displaces it by its whole length — the flood tank's legs and lower
    /// arm ended up below the floor and its upper arm out beside the body.
    /// Across Halo 3 and Halo Reach that was 639 of 639 pills wrong, every far
    /// tip off by exactly twice the pill's length.
    ///
    /// Ignored by default — it needs a loose Halo 3 tag tree.
    ///
    /// Run with:
    ///   BLAM_TEST_H3EK=~/Halo/H3EK cargo test pill_runs_from -- --ignored
    #[test]
    #[ignore = "requires a loose Halo 3 tag tree; set BLAM_TEST_H3EK"]
    fn pill_runs_from_its_anchor_toward_the_far_end() {
        let Some(root) = kit_tags("BLAM_TEST_H3EK") else { return };
        let path = root
            .join("objects/characters/flood_tank/flood_tank.physics_model");
        let tag = crate::TagFile::read(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let jms = super::JmsFile::from_physics_model(&tag).expect("physics jms");
        let block = tag
            .root()
            .field_path("pills")
            .and_then(|f| f.as_block())
            .expect("pills block");
        assert!(!jms.capsules.is_empty(), "this model has no pills to check");

        const SCALE: f32 = 100.0;
        let up = crate::math::RealVector3d { i: 0.0, j: 0.0, k: 1.0 };
        for (i, capsule) in jms.capsules.iter().enumerate() {
            let element = block.element(i).expect("pill element");
            let bottom = element.read_vec3("bottom") * SCALE;
            let top = element.read_vec3("top") * SCALE;
            let unit = (top - bottom).normalized();
            let length = capsule.height + 2.0 * capsule.radius;
            let tolerance = 0.01 * length;

            let origin = capsule.translation.as_vector();
            assert!(
                (origin - (bottom - unit * capsule.radius)).length() < tolerance,
                "pill '{}' starts at {origin:?}, not at the bottom cap's tip",
                capsule.name,
            );
            let tip = origin + capsule.rotation.rotate(up) * length;
            let want = top + unit * capsule.radius;
            assert!(
                (tip - want).length() < tolerance,
                "pill '{}' reaches {tip:?} instead of {want:?} — off by {:.0}% of its \
                 own length, which at ~200% is the pill pointing out of its anchor",
                capsule.name,
                100.0 * (tip - want).length() / length,
            );
        }
    }

    /// A collision node spells its parent link `parent node`, not `parent` —
    /// reading only the physics spelling gave every collision bone the
    /// missing-field default of -1, so the emitted armature was a flat pile of
    /// roots. Checked against the render_model, which is where that hierarchy
    /// really comes from: across the 1,347 Halo 3 models carrying both, this
    /// went from 1,341 bone parents agreeing (307 armatures entirely
    /// parentless) to 4,464 of 4,464.
    ///
    /// Ignored by default — it needs a loose Halo 3 tag tree.
    ///
    /// Run with:
    ///   BLAM_TEST_H3EK=~/Halo/H3EK cargo test collision_armature -- --ignored
    #[test]
    #[ignore = "requires a loose Halo 3 tag tree; set BLAM_TEST_H3EK"]
    fn collision_armature_matches_the_render_models_hierarchy() {
        let Some(root) = kit_tags("BLAM_TEST_H3EK") else { return };
        let open = |relative: &str| {
            crate::TagFile::read(root.join(relative))
                .unwrap_or_else(|e| panic!("read {relative}: {e}"))
        };
        let stem = "objects/characters/flood_tank/flood_tank";
        let render = super::JmsFile::from_render_model(&open(&format!("{stem}.render_model")))
            .expect("render jms");
        let collision =
            super::JmsFile::from_collision_model(&open(&format!("{stem}.collision_model")))
                .expect("collision jms");

        assert!(collision.nodes.len() > 1, "this model has no rig to check");
        assert!(
            collision.nodes.iter().any(|n| n.parent >= 0),
            "every collision bone came out parentless"
        );
        for node in &collision.nodes {
            let Some(source) = render.nodes.iter().find(|n| n.name == node.name) else {
                continue;
            };
            let expected = (source.parent >= 0).then(|| &render.nodes[source.parent as usize].name);
            let actual = (node.parent >= 0).then(|| &collision.nodes[node.parent as usize].name);
            assert_eq!(
                expected, actual,
                "collision bone {} names the wrong parent",
                node.name
            );
        }
    }


    fn regions() -> Vec<(String, Vec<String>)> {
        vec![
            ("l_pod".into(), vec!["base".into(), "medium".into(), "major".into()]),
            ("r_pod".into(), vec!["base".into(), "medium".into(), "major".into()]),
        ]
    }

    #[test]
    fn global_marker_keeps_plain_name() {
        // region index < 0 => no scope prefix (matches `fx_boost_rear`).
        assert_eq!(marker_display_name("fx_boost_rear", -1, -1, &regions()), "fx_boost_rear");
        assert_eq!(marker_display_name("fx_boost_rear", -1, 0, &regions()), "fx_boost_rear");
    }

    #[test]
    fn scoped_marker_gets_permutation_region_prefix() {
        // `(<permutation> <region>)<name>` — the H3 exporter convention.
        assert_eq!(marker_display_name("fx_boost", 0, 0, &regions()), "(base l_pod)fx_boost");
        assert_eq!(marker_display_name("fx_boost_damaged", 1, 2, &regions()), "(major r_pod)fx_boost_damaged");
    }

    #[test]
    fn region_scoped_but_all_permutations() {
        // region valid, permutation -1 => region-only prefix.
        assert_eq!(marker_display_name("fx_boost", 0, -1, &regions()), "(l_pod)fx_boost");
    }

    #[test]
    fn out_of_range_indices_fall_back_to_plain_name() {
        assert_eq!(marker_display_name("m", 9, 0, &regions()), "m");
        // Region ok, permutation out of range => region-only.
        assert_eq!(marker_display_name("m", 0, 9, &regions()), "(l_pod)m");
    }

    /// Reach meshes index a per-mesh node palette (`per mesh node map`); the
    /// spartans' body palette has 29 entries, so its raw indices read as
    /// global land on the pedestal, pelvis and legs. Rigid meshes bind to
    /// their `rigid node index`, whatever local index their vertices carry.
    #[test]
    fn reach_meshes_export_through_their_node_palettes() {
        let Some(tags) = kit_tags("BLAM_TEST_HREK") else { return };
        let path = tags.join("objects/characters/spartans/spartans.render_model");
        let tag = crate::TagFile::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let jms = JmsFile::from_render_model(&tag).expect("jms");

        let cell = |label: &str| -> Vec<&super::JmsVertex> {
            jms.triangles
                .iter()
                .filter(|t| jms.materials[t.material as usize].material_name.split_once(") ").map(|(_, l)| l) == Some(label))
                .flat_map(|t| t.v.iter().map(|&v| &jms.vertices[v as usize]))
                .collect()
        };
        let heaviest = |v: &super::JmsVertex| {
            v.node_sets.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0 as usize
        };
        let node = |name: &str| jms.nodes.iter().position(|n| n.name == name).unwrap();

        let helmet = cell("default head");
        assert!(!helmet.is_empty());
        assert!(helmet.iter().all(|v| v.node_sets == vec![(node("b_helmet") as i16, 1.0)]));

        let body = cell("default body");
        assert!(!body.is_empty());
        let distance = |v: &super::JmsVertex, n: usize| {
            let b = jms.nodes[n].translation;
            let p = v.position;
            ((p.x - b.x).powi(2) + (p.y - b.y).powi(2) + (p.z - b.z).powi(2)).sqrt()
        };
        let median = |mut d: Vec<f32>| { d.sort_by(f32::total_cmp); d[d.len() / 2] };
        let bound = median(body.iter().map(|v| distance(v, heaviest(v))).collect());
        let nearest = median(body.iter().map(|v| (0..jms.nodes.len()).map(|n| distance(v, n)).fold(f32::MAX, f32::min)).collect());
        eprintln!("body: median distance to bound bone {bound}, to nearest bone {nearest}");
        assert!(bound < nearest * 2.0, "body skinned to its bones: {bound} vs nearest {nearest}");
    }

    /// Most of Halo 4 storm_masterchief_solo's meshes are empty, with no index
    /// block; each used to fail the whole export. The rest index byte-typed
    /// node palettes.
    #[test]
    fn halo4_export_skips_empty_meshes_and_follows_palettes() {
        let Some(tags) = kit_tags("BLAM_TEST_H4EK") else { return };
        let path = tags.join("objects/characters/storm_masterchief/storm_masterchief_solo.render_model");
        let tag = crate::TagFile::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let jms = JmsFile::from_render_model(&tag).expect("jms");
        assert!(!jms.vertices.is_empty());
        let bones: std::collections::BTreeSet<i16> =
            jms.vertices.iter().flat_map(|v| v.node_sets.iter().map(|&(n, _)| n)).collect();
        assert!(bones.len() > 50, "skinned across the skeleton: {} bones", bones.len());
        assert!(bones.iter().all(|&n| n >= 0 && (n as usize) < jms.nodes.len()));
    }

    /// A Halo CE level's rendered vertices store V downward, as a gbxmodel's
    /// do, so the structure JMS flips it back: each vertex carries the UV the
    /// level's source JMS gave it. Reads the kit (its `tags` and `data`) from
    /// `BLAM_TEST_HCEEK`.
    #[test]
    fn a_halo_ce_level_jms_carries_its_source_texture_coordinates() {
        let Some(kit) = std::env::var_os("BLAM_TEST_HCEEK").map(std::path::PathBuf::from) else {
            eprintln!("skipping: set BLAM_TEST_HCEEK");
            return;
        };
        // The kit root, or its tags folder.
        let kit = if kit.join("tags").is_dir() { kit } else { kit.parent().map(std::path::Path::to_path_buf).unwrap_or(kit) };
        let bsp = kit.join("tags/levels/test/tutorial/tutorial.scenario_structure_bsp");
        let source = kit.join("data/levels/test/tutorial/models/tutorial.JMS");
        if !bsp.is_file() || !source.is_file() {
            eprintln!("skipping: the kit has no tutorial level tag and source");
            return;
        }
        let layout = crate::TagLayout::from_json(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../definitions/haloce_mcc/scenario_structure_bsp.json"),
        )
        .expect("layout");
        let tag = crate::classic::read_classic_tag_file(&std::fs::read(&bsp).unwrap(), layout).unwrap();
        let jms = JmsFile::from_scenario_structure_bsp_ce(&tag).unwrap();

        // The source is JMS 8200, older than the parser reads: walk its
        // counted sections to the vertices (eight lines each: node, position,
        // normal, node, weight, u, v, w).
        let text = String::from_utf8_lossy(&std::fs::read(&source).unwrap()).into_owned();
        let lines: Vec<&str> = text.lines().map(str::trim).collect();
        let count = |at: usize| lines[at].parse::<usize>().unwrap();
        let mut at = 2;
        at += 1 + count(at) * 5;
        at += 1 + count(at) * 2;
        at += 1 + count(at) * 6;
        at += 1 + count(at);
        let vertices = count(at);
        at += 1;
        let key = |x: f32, y: f32, z: f32| ((x * 10.0).round() as i64, (y * 10.0).round() as i64, (z * 10.0).round() as i64);
        let mut source_uvs: std::collections::HashMap<(i64, i64, i64), Vec<(f32, f32)>> = Default::default();
        for _ in 0..vertices {
            let position: Vec<f32> = lines[at + 1].split_whitespace().filter_map(|n| n.parse().ok()).collect();
            // Some authored UVs are NaN (`-1.#QNAN0`), which match nothing.
            if let ([x, y, z], Ok(u), Ok(v)) = (position.as_slice(), lines[at + 5].parse::<f32>(), lines[at + 6].parse::<f32>()) {
                source_uvs.entry(key(*x, *y, *z)).or_default().push((u, v));
            }
            at += 8;
        }
        let (mut agree, mut disagree) = (0usize, 0usize);
        for vertex in &jms.vertices {
            let Some(uvs) = source_uvs.get(&key(vertex.position.x, vertex.position.y, vertex.position.z)) else { continue };
            let uv = vertex.uvs[0];
            if uvs.iter().any(|&(u, v)| (u - uv.x).abs() < 2e-3 && (v - uv.y).abs() < 2e-3) {
                agree += 1;
            } else {
                disagree += 1;
            }
        }
        assert!(agree > 1000, "only {agree} vertices matched a source vertex");
        assert_eq!(disagree, 0, "{disagree} vertices disagree with their source UV ({agree} agree)");
    }
}

/// Campaign Evolved keeps geometry in Unreal and the rig in a `skeleton_model`,
/// so these paths only have real data to run against when the game is installed.
#[cfg(all(test, feature = "iostore"))]
mod campaign_evolved_physics_tests {
    use super::JmsFile;
    use crate::file::TagFile;
    use crate::iostore::IoStoreArchive;

    /// Campaign Evolved's `pakchunk0-WinGDK.utoc`, named by `BLAM_TEST_CE_PAK0`.
    fn pak0() -> Option<std::path::PathBuf> {

        std::env::var_os("BLAM_TEST_CE_PAK0").map(std::path::PathBuf::from)

    }
    const PELICAN: &str = "objects/vehicles/human/pelican/pelican";

    fn read(archive: &IoStoreArchive, group: &str) -> Option<TagFile> {
        let needle = format!("{PELICAN}-{group}.ubulk");
        let entry = archive
            .ublock_entries()
            .find(|e| e.path.to_ascii_lowercase().replace('\\', "/").ends_with(&needle))?;
        let path = entry.path.clone();
        TagFile::read_from_bytes(&archive.read(&path).ok()?).ok()
    }

    /// The Pelican's whole hull is 38 polyhedra behind a MOPP-wrapped list, and
    /// its doors hang off bones the physics tag does not store transforms for.
    /// Both were exported wrong: every hull piece unparented, every bone at the
    /// origin.
    #[test]
    fn pelican_physics_binds_its_hull_and_poses_its_bones() {
        let Some(pak0) = pak0() else {
            eprintln!("skipped: no BLAM_TEST_CE_PAK0");
            return;
        };
        let archive = IoStoreArchive::open(&pak0).expect("open pakchunk0");
        let (Some(phmo), Some(skel)) = (read(&archive, "physics_model"), read(&archive, "skeleton_model"))
        else {
            panic!("pelican physics_model/skeleton_model not found in pakchunk0");
        };
        let rest = JmsFile::skeleton_rest_pose(&skel).expect("rest pose");
        let jms = JmsFile::from_physics_model_with_skeleton(&phmo, &rest).expect("physics jms");

        assert_eq!(jms.convex_shapes.len(), 38, "the hull is 38 convex pieces");
        let unparented = jms
            .spheres
            .iter()
            .map(|s| s.parent)
            .chain(jms.capsules.iter().map(|c| c.parent))
            .chain(jms.boxes.iter().map(|b| b.parent))
            .chain(jms.convex_shapes.iter().map(|c| c.parent))
            .filter(|p| *p < 0)
            .count();
        assert_eq!(unparented, 0, "every shape reaches a bone through the mopp/list");

        let posed = jms
            .nodes
            .iter()
            .filter(|n| {
                n.translation.x != 0.0 || n.translation.y != 0.0 || n.translation.z != 0.0
            })
            .count();
        assert!(posed > 50, "expected a posed armature, got {posed}/{} bones", jms.nodes.len());
    }

    /// Reorienting the armature to match the render JMS must not move anything:
    /// bone positions are preserved by construction, and each node-local shape is
    /// counter-rotated so its world placement holds.
    #[test]
    fn reorienting_preserves_where_every_shape_sits() {
        let Some(pak0) = pak0() else {
            eprintln!("skipped: no BLAM_TEST_CE_PAK0");
            return;
        };
        let archive = IoStoreArchive::open(&pak0).expect("open pakchunk0");
        let (Some(phmo), Some(skel)) = (read(&archive, "physics_model"), read(&archive, "skeleton_model"))
        else {
            panic!("pelican physics_model/skeleton_model not found in pakchunk0");
        };
        let rest = JmsFile::skeleton_rest_pose(&skel).expect("rest pose");
        let before = JmsFile::from_physics_model_with_skeleton(&phmo, &rest).expect("physics jms");
        let mut after = JmsFile::from_physics_model_with_skeleton(&phmo, &rest).expect("physics jms");
        after.reorient_for_campaign_evolved(&skel);

        // World placement of a shape = its bone's transform composed with its own.
        let world = |jms: &JmsFile, parent: i32, local: crate::math::RealPoint3d| {
            let node = &jms.nodes[parent.max(0) as usize];
            node.translation + node.rotation * local.as_vector()
        };
        let mut rotated = 0;
        for (a, b) in before.boxes.iter().zip(after.boxes.iter()) {
            let (wa, wb) = (world(&before, a.parent, a.translation), world(&after, b.parent, b.translation));
            let drift = (wa.x - wb.x).abs() + (wa.y - wb.y).abs() + (wa.z - wb.z).abs();
            assert!(drift < 0.01, "box {} moved by {drift}", a.name);
        }
        // A hull point is placed by the hull's own transform first, as the
        // physics importer places it, then by its bone.
        let in_node = |hull: &super::JmsConvex, v: crate::math::RealPoint3d| {
            hull.translation + hull.rotation * v.as_vector()
        };
        for (a, b) in before.convex_shapes.iter().zip(after.convex_shapes.iter()) {
            for (va, vb) in a.vertices.iter().zip(b.vertices.iter()) {
                let (wa, wb) =
                    (world(&before, a.parent, in_node(a, *va)), world(&after, b.parent, in_node(b, *vb)));
                let drift = (wa.x - wb.x).abs() + (wa.y - wb.y).abs() + (wa.z - wb.z).abs();
                assert!(drift < 0.05, "hull point of {} moved by {drift}", a.name);
            }
        }
        for (a, b) in before.nodes.iter().zip(after.nodes.iter()) {
            let drift = (a.translation.x - b.translation.x).abs()
                + (a.translation.y - b.translation.y).abs()
                + (a.translation.z - b.translation.z).abs();
            assert!(drift < 0.001, "bone {} moved", a.name);
            let dot = a.rotation.i * b.rotation.i
                + a.rotation.j * b.rotation.j
                + a.rotation.k * b.rotation.k
                + a.rotation.w * b.rotation.w;
            if dot.abs() < 0.9999 {
                rotated += 1;
            }
        }
        assert!(rotated > 40, "expected the armature to actually be reoriented, {rotated} bones changed");
    }

    /// A collision JMS used to carry an armature of bones all sitting at the
    /// origin, whatever skeleton it was given.
    #[test]
    fn pelican_collision_carries_a_posed_armature() {
        let Some(pak0) = pak0() else {
            eprintln!("skipped: no BLAM_TEST_CE_PAK0");
            return;
        };
        let archive = IoStoreArchive::open(&pak0).expect("open pakchunk0");
        let (Some(coll), Some(skel)) = (read(&archive, "collision_model"), read(&archive, "skeleton_model"))
        else {
            panic!("pelican collision_model/skeleton_model not found in pakchunk0");
        };
        let rest = JmsFile::skeleton_rest_pose(&skel).expect("rest pose");
        let plain = JmsFile::from_collision_model(&coll).expect("collision jms");
        let posed = JmsFile::from_collision_model_with_skeleton(&coll, &rest).expect("collision jms");

        assert!(
            plain.nodes.iter().all(|n| n.translation.x == 0.0 && n.translation.z == 0.0),
            "without a skeleton there is nothing to pose with"
        );
        let posed_bones = posed
            .nodes
            .iter()
            .filter(|n| {
                n.translation.x != 0.0 || n.translation.y != 0.0 || n.translation.z != 0.0
            })
            .count();
        assert!(posed_bones > 50, "expected a posed armature, got {posed_bones}");
        // And the geometry itself lands out at the wings rather than stacked on
        // the fuselage centre.
        let spread = |jms: &JmsFile| {
            let (mut lo, mut hi) = (f32::MAX, f32::MIN);
            for v in &jms.vertices {
                lo = lo.min(v.position.y);
                hi = hi.max(v.position.y);
            }
            hi - lo
        };
        assert!(spread(&posed) > spread(&plain) + 100.0, "composing should spread the hulls out");
    }
    /// Every gen3 physics sphere used to export as a point: radius 0 at the node
    /// origin. The reader asked the sphere element for `radius`, but the struct
    /// keeps it in `sphere shape` and the centre in `translate shape`, and `field`
    /// does not descend — so both reads fell through to their defaults, and a tag
    /// with a hundred spheres produced a hundred zero-radius points stacked on the
    /// same vertex. H3, ODST, Reach, H4 and CE all use this layout; only H2, whose
    /// spheres are flat, was right.
    ///
    /// Built from the definitions rather than a shipped tag, so it runs anywhere.
    #[test]
    fn a_gen3_physics_sphere_exports_its_radius_and_its_centre() {
        use super::read_phmo_spheres;
        use crate::fields::TagFieldData;
        use crate::math::RealVector3d;
        use crate::TagFile;
        use std::collections::HashMap;

        let mut tag = TagFile::new("../definitions/halo3_mcc/physics_model.json")
            .expect("a Reach/H3 physics_model");
        {
            let mut root = tag.root_mut();
            let mut field = root.field_path_mut("spheres").expect("the spheres block");
            field.as_block_mut().expect("spheres is a block").add_element();
        }
        {
            let mut root = tag.root_mut();
            root.field_path_mut("spheres[0]/sphere shape/radius")
                .expect("a radius inside `sphere shape`")
                .set(TagFieldData::Real(1.64))
                .expect("set the radius");
            root.field_path_mut("spheres[0]/translate shape/translation")
                .expect("a translation inside `translate shape`")
                .set(TagFieldData::RealVector3d(RealVector3d { i: 0.5, j: 0.25, k: 0.0 }))
                .expect("set the translation");
        }

        let spheres = read_phmo_spheres(&tag.root(), &HashMap::new());

        assert_eq!(spheres.len(), 1);
        let near = |a: f32, b: f32| (a - b).abs() < 1e-3;
        assert!(
            near(spheres[0].radius, 1.64 * super::SCALE),
            "sphere radius read as {}, not the {} in `sphere shape/radius`",
            spheres[0].radius,
            1.64 * super::SCALE,
        );
        assert!(
            near(spheres[0].translation.x, 0.5 * super::SCALE)
                && near(spheres[0].translation.y, 0.25 * super::SCALE),
            "sphere centre read as {:?}, not the {} in `translate shape/translation`",
            spheres[0].translation,
            "0.5, 0.25",
        );
    }

    /// A polyhedron reached through a list a rigid body names takes that
    /// body's node, with the shape types read by option name.
    #[test]
    fn a_shape_behind_a_list_takes_its_rigid_bodys_node() {
        use crate::fields::TagFieldData;
        use crate::tag_writer::try_set_option;
        use crate::TagFile;
        let mut tag = TagFile::new("../definitions/halo3_mcc/physics_model.json").expect("a physics_model");
        for block in ["rigid bodies", "lists", "list shapes"] {
            let mut root = tag.root_mut();
            let mut field = root.field_path_mut(block).unwrap();
            field.as_block_mut().unwrap().add_element();
        }
        {
            let mut root = tag.root_mut();
            root.field_path_mut("rigid bodies[0]/node").unwrap().set(TagFieldData::ShortBlockIndex(3)).unwrap();
            root.field_path_mut("lists[0]/child shapes size").unwrap().set(TagFieldData::LongInteger(1)).unwrap();
        }
        for (path, kind) in [("rigid bodies[0]/shape reference", "list"), ("list shapes[0]/shape reference", "polyhedron")] {
            let mut root = tag.root_mut();
            let mut field = root.field_path_mut(path).unwrap();
            let mut reference = field.as_struct_mut().unwrap();
            assert!(try_set_option(&mut reference, "shape type", kind));
            reference.field_mut("shape").unwrap().set(TagFieldData::CustomShortBlockIndex(0)).unwrap();
        }
        let lookup = super::build_phmo_parent_lookup(&tag.root());
        assert_eq!(lookup.get(&(super::SHAPE_TYPE_POLYHEDRON, 0)), Some(&3));
        assert_eq!(lookup.get(&(super::SHAPE_TYPE_LIST, 0)), Some(&3));
    }

    /// H2's Tool builds a box from half the JMS dimensions and takes no
    /// convex radius off, so nothing is added back on export: the shipped
    /// elevator_lockout box, 120 × 160 × 20 in its source JMS, stores half
    /// extents 0.6, 0.8, 0.1. The rotation columns read straight through.
    #[test]
    fn an_h2_box_exports_its_stored_size_without_a_radius() {
        use super::read_phmo_h2_boxes;
        use crate::fields::TagFieldData;
        use crate::math::{RealQuaternion, RealVector3d};
        use crate::TagFile;
        use std::collections::HashMap;

        let mut tag = TagFile::new("../definitions/halo2_mcc/physics_model.json")
            .expect("an H2 physics_model");
        {
            let mut root = tag.root_mut();
            let mut field = root.field_path_mut("boxes").expect("the boxes block");
            field.as_block_mut().expect("boxes is a block").add_element();
        }
        let yaw = RealQuaternion::from_yaw(30f32.to_radians());
        let cols = yaw.to_basis_columns();
        let v = |c: [f32; 3]| TagFieldData::RealVector3d(RealVector3d { i: c[0], j: c[1], k: c[2] });
        {
            let mut root = tag.root_mut();
            for (path, value) in [
                ("boxes[0]/half extents", v([0.6, 0.8, 0.1])),
                ("boxes[0]/radius", TagFieldData::Real(0.05)),
                ("boxes[0]/rotation i", v(cols[0])),
                ("boxes[0]/rotation j", v(cols[1])),
                ("boxes[0]/rotation k", v(cols[2])),
            ] {
                root.field_path_mut(path)
                    .unwrap_or_else(|| panic!("{path}"))
                    .set(value)
                    .unwrap_or_else(|_| panic!("set {path}"));
            }
        }

        let boxes = read_phmo_h2_boxes(&tag.root(), &HashMap::new(), &HashMap::new(), -1);
        assert_eq!(boxes.len(), 1);
        let near = |a: f32, b: f32| (a - b).abs() < 1e-3;
        let b = &boxes[0];
        assert!(near(b.width, 120.0) && near(b.length, 160.0) && near(b.height, 20.0),
            "box read as {} × {} × {}", b.width, b.length, b.height);
        let dot = yaw.i * b.rotation.i + yaw.j * b.rotation.j + yaw.k * b.rotation.k + yaw.w * b.rotation.w;
        assert!(dot.abs() > 1.0 - 1e-5, "rotation {:?} is not the stored {yaw:?}", b.rotation);
    }

}

