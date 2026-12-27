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

use std::io;

use crate::tag_files::tag_groups::TagStruct;
use crate::tag_files::tag_fields::TagFieldData;
use crate::math::{RealPoint3d, RealQuaternion, RealVector3d};

mod collision;
mod game;
pub mod generation;
mod markers;
mod nodes;
pub mod parse;
mod physics;
mod render;
mod speartest;
pub mod split;
mod ue;
mod write;

use markers::read_markers;
#[cfg(feature = "iostore")]
#[cfg(feature = "iostore")]
use nodes::ce_reorient_rest;
use nodes::{
    chain_local_to_world, overlay_skeleton, parent_relative_node, read_nodes, read_phmo_nodes,
};
pub use nodes::{render_model_skeleton, render_model_skeleton_nodes, single_root, TwoRoots};
pub(crate) use render::read_h2_vertex;
#[cfg(feature = "iostore")]
pub use ue::ue_bind_world;
pub use write::JmsLayout;
pub use game::{collision_jms_for_game, halo1_collision_jms, physics_jms_for_game};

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
    pub mesh: &'a crate::iostore::asset::skeletal_mesh::SkeletalMesh,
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
    pub mesh: &'a crate::iostore::asset::static_mesh::StaticMesh,
    /// Skeleton node the piece rides on (`RuntimeStaticMesh.ParentBoneName`).
    pub bone_name: String,
    pub region: String,
    pub permutation: String,
    pub name: String,
    pub material_names: Vec<String>,
    /// The component's transform relative to `bone_name` (from
    /// `RuntimeStaticMesh.Transform`); `MeshTransform::default` = identity.
    pub rel_transform: crate::iostore::object::unversioned::MeshTransform,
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
    pub mesh: &'a crate::iostore::asset::skeletal_mesh::SkeletalMesh,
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

/// A JMS `SKYLIGHT` entry: one directional light sampled from a sky,
/// which tool imports into the render_model's `sky lights` (H3 MCC
/// tool.exe reads each in `sub_1400E78B0` and the render import appends
/// them in `sub_14010B880`). Values are as the file holds them: tool
/// normalizes `direction` while reading, and the importer does the same.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JmsSkylight {
    pub direction: RealVector3d,
    /// The radiant intensity, per colour channel.
    pub intensity: RealVector3d,
    pub solid_angle: f32,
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
    /// The SKYLIGHT section (8212 and later): a sky's lights, which only a
    /// sky's render model carries. Older versions have no such section,
    /// so writing one leaves them out.
    pub skylights: Vec<JmsSkylight>,
}

/// The name H3 MCC tool's JMS loader gives the material it adds to a file
/// with triangles but no materials (`sub_1400E39B0` writes it into both of
/// the material's lines); see [`JmsFile::as_loaded`].
pub const NO_MATERIAL_NAME: &str = "none";

impl JmsFile {
    /// How many triangles have a corner naming a vertex this file does not
    /// have, which H3 MCC tool's JMS loader discards (`sub_1400E3F40`,
    /// intermediate_geometry.cpp:951, "JMS '%s' discarded %d triangles
    /// because of invalid vertex indices"). A corner is invalid when it is
    /// below 0 or not below the vertex count; the parser keeps a negative
    /// index as its bit pattern, past any vertex list, so `>=` the count
    /// covers both.
    pub fn invalid_vertex_triangles(&self) -> usize {
        self.triangles.iter().filter(|t| !self.triangle_has_valid_vertices(t)).count()
    }

    fn triangle_has_valid_vertices(&self, tri: &JmsTriangle) -> bool {
        tri.v.iter().all(|&v| (v as usize) < self.vertices.len())
    }

    /// This file as H3 MCC tool's shared JMS loader hands it to every
    /// importer (`sub_1400E39B0`, then `sub_1400E3F40`), with the
    /// import-report lines for what the loader repaired, in tool's order:
    ///
    /// 1. A file with triangles but no materials is given one material, with
    ///    both lines `none` ([`NO_MATERIAL_NAME`]).
    /// 2. A triangle with an out-of-range material is kept and read as
    ///    material 0 ([`Self::triangle_material`]), counted over every
    ///    triangle, as tool counts it before discarding any.
    /// 3. A triangle with an invalid corner
    ///    ([`Self::invalid_vertex_triangles`]) is discarded, the rest keeping
    ///    their order.
    ///
    /// Borrowed when nothing is added or discarded. Every JMS importer starts
    /// here, so none of them indexes a vertex list by a corner it does not
    /// have, and every triangle it sees has a material.
    pub fn as_loaded(&self) -> (std::borrow::Cow<'_, JmsFile>, Vec<String>) {
        let mut loaded = std::borrow::Cow::Borrowed(self);
        let mut notes = Vec::new();
        if self.materials.is_empty() && !self.triangles.is_empty() {
            loaded.to_mut().materials.push(JmsMaterial {
                name: NO_MATERIAL_NAME.to_owned(),
                material_name: NO_MATERIAL_NAME.to_owned(),
            });
            notes.push(format!(
                "the file has no materials: its triangles use one named \"{NO_MATERIAL_NAME}\", as tool adds it"
            ));
        }
        notes.extend(loaded.invalid_material_note());
        let discarded = loaded.invalid_vertex_triangles();
        if discarded > 0 {
            notes.push(format!(
                "{discarded} triangle(s) discarded because a corner names a vertex the file does not have, as tool discards them"
            ));
            loaded.to_mut().triangles.retain(|t| self.triangle_has_valid_vertices(t));
        }
        (loaded, notes)
    }

    /// The material `tri` is imported with, as Halo 3 MCC tool.exe repairs
    /// it when it loads the JMS (`sub_1400E3F40`, intermediate_geometry.cpp:
    /// "JMS '%s' had %d triangles with invalid material indices"): a material
    /// index below 0 or past the list is set to material 0, not dropped. The
    /// triangle keeps its vertices, so they stay in the mesh and in its
    /// compression bounds. `None` only when the file has no materials: tool's
    /// check asserts on that, but its loader never reaches it with triangles
    /// and no materials, because `sub_1400E39B0` first adds a `none` material
    /// ([`Self::as_loaded`]). The one way past that is the JMS reader's flag
    /// bit 0 (`+1120`, the constructor `sub_1400E1250`'s last argument),
    /// which skips everything after the nodes, repairs included; every
    /// caller in H3 MCC tool.exe passes 0, so it is never set.
    pub fn triangle_material(&self, tri: &JmsTriangle) -> Option<usize> {
        if self.materials.is_empty() {
            return None;
        }
        Some(usize::try_from(tri.material).ok().filter(|&m| m < self.materials.len()).unwrap_or(0))
    }

    /// How many triangles name a material that is not in the list, which
    /// [`Self::triangle_material`] repairs to material 0.
    pub fn invalid_material_triangles(&self) -> usize {
        let count = self.materials.len();
        self.triangles
            .iter()
            .filter(|t| usize::try_from(t.material).map_or(true, |m| m >= count))
            .count()
    }

    /// The import-report line for the triangles [`Self::triangle_material`]
    /// repairs, as tool warns about them when it loads the JMS ("JMS '%s' had
    /// %d triangles with invalid material indices"); `None` when there are
    /// none, or when the file has no materials to repair them to. Every JMS
    /// importer reports it through [`Self::as_loaded`], since tool's loader
    /// is shared.
    pub fn invalid_material_note(&self) -> Option<String> {
        let repaired = if self.materials.is_empty() { 0 } else { self.invalid_material_triangles() };
        (repaired > 0).then(|| {
            format!(
                "{repaired} triangle(s) with an invalid material index repaired to material 0, as tool repairs them"
            )
        })
    }
}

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

#[cfg(test)]
mod tests;

/// Campaign Evolved keeps geometry in Unreal and the rig in a `skeleton_model`,
/// so these paths only have real data to run against when the game is installed.
#[cfg(all(test, feature = "iostore"))]
mod campaign_evolved_physics_tests;

