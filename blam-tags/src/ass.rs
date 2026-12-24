//! ASS (Bungie Amalgam) static-scene export from `scenario_structure_bsp` tags.
//!
//! ASS is the level-geometry counterpart to JMS — same family, but
//! authored for static scene structure rather than rigged objects.
//! H3 targets version 7. Sections: HEADER, MATERIALS, OBJECTS,
//! INSTANCES.
//!
//! [`AssFile::from_scenario_structure_bsp`] reconstructs a complete
//! ASS scene from a parsed `scenario_structure_bsp` tag:
//!
//! - cluster MESHes (one per cluster, identity-transform INSTANCE);
//! - per-IGD-def MESHes + per-placement INSTANCEs for instanced
//!   geometry;
//! - cluster portals (each as a `+portal_N`-named MESH, fan-triangulated);
//! - weather polyhedra (convex hull from plane set, as `+weather_N`);
//! - sbsp markers (SPHERE primitives matching construct's
//!   `frame construct` convention);
//! - environment_objects (xref-only OBJECTs pointing at scenery
//!   palette tag-refs);
//! - structure collision BSP merged into a single `@CollideOnly` MESH.
//!
//! Real lighting and per-material BM_LIGHTING_* metadata are
//! contributed by [`AssFile::add_lights_from_stli`] — fed an
//! `.scenario_structure_lighting_info` (.stli) tag the caller pairs
//! against the sbsp via the scenario's `structure_bsps[]` entry.
//!
//! sbsp's `render geometry` struct is structurally identical to
//! render_model's, so the per-mesh data path reuses the shared
//! [`crate::geometry`] helpers (`CompressionBounds`, `strip_to_list`,
//! bounds-decompression). What's different from JMS export: clusters
//! replace regions/perms, materials don't get `(slot) perm region`
//! expansion (no perm/region cells in sbsp), and triangles emit
//! per-OBJECT rather than into one global list.

use std::collections::HashMap;
use std::io::{self, Write};

use crate::tag_files::tag_groups::TagStruct;
use crate::tag_files::single_tag_file::TagFile;
use crate::geometry::{
    index_count, index_range, index_start, mesh_is_triangle_strip, read_compression_bounds_at,
    read_mesh_indices, read_mesh_indices_for, strip_to_list_u32, write_floats, CompressionBounds,
    SCALE,
};
use crate::math::{RealOrientation, RealPlane3d, RealPoint3d, RealQuaternion, RealRgbColor, RealVector3d};

// SCALE constant lives in crate::geometry (re-exported above).

/// ASS export errors.
#[derive(Debug)]
pub enum AssError {
    MissingField(&'static str),
    /// An instance's bone-group list is not as long as its object's vertices
    /// need, so Tool would read the following instance's lines as groups.
    BoneGroupCount { instance: String, listed: usize, needed: usize },
    Io(io::Error),
}

impl std::fmt::Display for AssError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingField(p) => write!(f, "scenario_structure_bsp is missing required field: {p}"),
            Self::BoneGroupCount { instance, listed, needed } => write!(
                f,
                "instance `{instance}` lists {listed} bone groups, but its object's vertices use {needed}"
            ),
            Self::Io(e) => write!(f, "ASS write failed: {e}"),
        }
    }
}

impl std::error::Error for AssError {}

impl From<io::Error> for AssError {
    fn from(e: io::Error) -> Self { Self::Io(e) }
}

/// ASS material entry: `name` is the material's shader and `material_name`
/// the second string tool reads, its "material name" (H3 MCC tool.exe ASS
/// reader `sub_1400F1BF0`: material shader at +0, material name at +256).
/// For a render model that name is the cell, `"[lN] <permutation> <region>"`
/// (tool's MAX material-name parser `sub_14010FE80` takes the first two
/// tokens after an optional LOD as permutation and region, and fails on a
/// single token once any material name has a space). `bm_strings` are the per-material
/// metadata lines: every material gets a `BM_FLAGS` placeholder + a
/// real `BM_LMRES` line carrying the lightmap resolution from the
/// sbsp material's `properties[type=0]`. Emissive materials gain
/// `BM_LIGHTING_BASIC` / `_ATTEN` / `_FRUS` lines layered on by
/// [`AssFile::add_lights_from_stli`] from the paired stli's
/// `material info[i]` block.
#[derive(Debug, Clone)]
pub struct AssMaterial {
    pub name: String,
    pub material_name: String,
    pub bm_strings: Vec<String>,
}

/// One vertex of an ASS MESH object. UV is `(u, v, w)` — the w
/// component was added in v5 and is always emitted; we set it to 0.
#[derive(Debug, Clone)]
pub struct AssVertex {
    pub position: RealPoint3d,
    pub normal: RealVector3d,
    pub color: RealRgbColor,
    /// `(node_index, weight)` pairs — empty for static geometry,
    /// populated for skinned meshes.
    pub node_set: Vec<(i32, f32)>,
    /// Texture coordinates as `(u, v, w)` triples. ASS v5 added the
    /// `w` component (always 0 for the 2D textures we emit), so we
    /// model the triple as a [`RealPoint3d`] in `(u, v, w)` order.
    pub uvs: Vec<RealPoint3d>,
}

/// ASS triangle: material slot + 3 vertex indices into `AssObject::vertices`.
#[derive(Debug, Clone)]
pub struct AssTriangle {
    pub material: i32,
    pub v: [u32; 3],
}

/// One ASS object. The class determines the per-object payload —
/// MESH carries vertices+triangles; light classes carry the light
/// data block; primitive classes carry their own dimensions.
#[derive(Debug, Clone)]
pub struct AssObject {
    pub xref_filepath: String,
    pub xref_objectname: String,
    pub payload: AssObjectPayload,
}

impl AssObject {
    /// How many bone groups an instance of this object lists. A vertex's
    /// node indices are local to the instance's list, so the list runs to
    /// the highest index any vertex uses, plus one: Tool's mesh reader
    /// (`intermediate_scene.cpp`) asserts
    /// `node_count == maximum_node_index + 1` and then reads that many
    /// instance node indices. The format
    /// writes no count in front, so a reader works it out from the object.
    pub fn bone_group_count(&self) -> usize {
        let AssObjectPayload::Mesh { vertices, .. } = &self.payload else {
            return 0;
        };
        vertices
            .iter()
            .flat_map(|vertex| &vertex.node_set)
            .filter_map(|&(node, _)| usize::try_from(node).ok())
            .max()
            .map_or(0, |highest| highest + 1)
    }
}

/// Per-class data carried inline on each ASS OBJECT.
#[derive(Debug, Clone)]
pub enum AssObjectPayload {
    Mesh {
        vertices: Vec<AssVertex>,
        triangles: Vec<AssTriangle>,
    },
    /// `GENERIC_LIGHT` with a sub-class (`SPOT_LGT` / `DIRECT_LGT` /
    /// `OMNI_LGT` / `AMBIENT_LGT`). Per-light parameters in the
    /// sub-struct.
    GenericLight(AssLight),
    /// `SPHERE` primitive — `material_index` (-1 for no material) +
    /// `radius` (cm).
    Sphere { material: i32, radius: f32 },
    // Box / Pill / Bone primitives can be added if a future caller needs them.
}

/// ASS light parameters (shared across light sub-classes).
#[derive(Debug, Clone)]
pub struct AssLight {
    pub kind: AssLightKind,
    pub color: RealRgbColor,
    pub intensity: f32,
    /// Cone angles in DEGREES (tag stores radians; converted on read).
    pub hotspot_size: f32,
    pub hotspot_falloff: f32,
    pub use_near_attenuation: bool,
    pub near_atten_min: f32,
    pub near_atten_max: f32,
    pub use_far_attenuation: bool,
    pub far_atten_min: f32,
    pub far_atten_max: f32,
    /// Spot shape — 1=circle, 0=rectangle.
    pub shape: i32,
    pub aspect: f32,
}

/// `GENERIC_LIGHT` sub-class — written verbatim as the OBJECT's
/// class line in the ASS file (`SPOT_LGT` / `DIRECT_LGT` / etc).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssLightKind {
    SpotLgt,
    DirectLgt,
    OmniLgt,
    AmbientLgt,
}

impl AssLightKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::SpotLgt => "SPOT_LGT",
            Self::DirectLgt => "DIRECT_LGT",
            Self::OmniLgt => "OMNI_LGT",
            Self::AmbientLgt => "AMBIENT_LGT",
        }
    }
}

impl AssObject {
    /// Top-level class label as written into the ASS file.
    fn class_str(&self) -> &'static str {
        match &self.payload {
            AssObjectPayload::Mesh { .. } => "MESH",
            AssObjectPayload::GenericLight(_) => "GENERIC_LIGHT",
            AssObjectPayload::Sphere { .. } => "SPHERE",
        }
    }

    /// Convenience: build an empty MESH object.
    pub fn empty_mesh() -> Self {
        Self {
            xref_filepath: String::new(),
            xref_objectname: String::new(),
            payload: AssObjectPayload::Mesh { vertices: Vec::new(), triangles: Vec::new() },
        }
    }

    /// Vertex count for MESH payloads (`0` for non-MESH).
    pub fn vertices_len(&self) -> usize {
        match &self.payload {
            AssObjectPayload::Mesh { vertices, .. } => vertices.len(),
            _ => 0,
        }
    }

    /// Triangle count for MESH payloads (`0` for non-MESH).
    pub fn triangles_len(&self) -> usize {
        match &self.payload {
            AssObjectPayload::Mesh { triangles, .. } => triangles.len(),
            _ => 0,
        }
    }
}

/// One ASS instance — a placement of an Object at a transform. For
/// the cluster pass we emit one Instance per Object at world origin
/// with identity rotation and unit scale.
#[derive(Debug, Clone)]
pub struct AssInstance {
    pub object_index: i32,
    pub name: String,
    pub unique_id: i32,
    pub parent_id: i32,
    pub inheritance_flag: i32,
    pub local_rotation: RealQuaternion,
    pub local_translation: RealPoint3d,
    pub local_scale: f32,
    pub pivot_rotation: RealQuaternion,
    pub pivot_translation: RealPoint3d,
    pub pivot_scale: f32,
    pub bone_groups: Vec<i32>,
}

impl Default for AssInstance {
    fn default() -> Self {
        Self {
            object_index: 0, name: String::new(), unique_id: 0,
            parent_id: -1, inheritance_flag: 0,
            local_rotation: RealQuaternion::IDENTITY,
            local_translation: RealPoint3d::ZERO,
            local_scale: 1.0,
            pivot_rotation: RealQuaternion::IDENTITY,
            pivot_translation: RealPoint3d::ZERO,
            pivot_scale: 1.0,
            bone_groups: Vec::new(),
        }
    }
}

impl AssInstance {
    /// INSTANCE 0 of every scene: "Scene Root", a parent-only marker
    /// (`object_index = -1`, no parent) that every placement chains off.
    pub fn scene_root() -> Self {
        Self { object_index: -1, name: "Scene Root".to_owned(), unique_id: 0, parent_id: -1, ..Default::default() }
    }
}

/// A reconstructed ASS file in memory.
#[derive(Debug, Clone, Default)]
pub struct AssFile {
    pub header_tool: String,
    pub header_tool_version: String,
    pub header_user: String,
    pub header_machine: String,
    pub materials: Vec<AssMaterial>,
    pub objects: Vec<AssObject>,
    pub instances: Vec<AssInstance>,
}

impl AssFile {
    /// A scene with the header `(tool, tool version, user)` and no
    /// machine name.
    fn with_header(
        (tool, tool_version, user): (&str, &str, &str),
        materials: Vec<AssMaterial>,
        objects: Vec<AssObject>,
        instances: Vec<AssInstance>,
    ) -> Self {
        Self {
            header_tool: tool.to_owned(),
            header_tool_version: tool_version.to_owned(),
            header_user: user.to_owned(),
            header_machine: String::new(),
            materials,
            objects,
            instances,
        }
    }

    /// Walk a parsed `scenario_structure_bsp` tag and reconstruct an
    /// ASS scene. Returns a complete `AssFile` ready for [`Self::write`]
    /// — call [`Self::add_lights_from_stli`] afterwards to layer in
    /// real lighting from the paired stli tag.
    ///
    /// OBJECTs emitted:
    /// - one MESH per cluster (vertices already in world units, no
    ///   compression bounds applied)
    /// - one MESH per `instanced geometries definitions[]` entry
    ///   (definition-local space, decompressed against the def's own
    ///   `compression index`; content-deduped so byte-identical defs
    ///   collapse to one shared OBJECT). On a BSP with no render
    ///   geometry at all — an empty `render geometry/per mesh
    ///   temporary`, which is how Halo: Campaign Evolved ships, Unreal
    ///   owning the rendered mesh — these come from each definition's
    ///   `collision info` instead, under `@collision_only`.
    /// - one MESH per cluster portal (`+portal_N` name, fan-triangulated
    ///   from `cluster portals[i].vertices`)
    /// - one MESH per weather polyhedron (`+weather_N` name, convex hull
    ///   recovered via triple-plane intersection of the polyhedron's
    ///   bounding planes)
    /// - one MESH for the structure collision BSP (`@CollideOnly`
    ///   instance; each surface on `@` and its collision material's
    ///   shader name, or the `@collision_only` marker where it names
    ///   none, and every surface on the marker on a Campaign Evolved BSP
    ///   — surfaces walked via the shared edge-ring algorithm in
    ///   [`crate::geometry`])
    /// - one SPHERE per sbsp marker (matching the H3 source-tree
    ///   `frame construct` convention; marker name is carried on the
    ///   per-instance INSTANCE record, not the OBJECT)
    /// - one xref-only OBJECT per `environment_object_palette[]` entry
    ///
    /// INSTANCEs emitted:
    /// - INSTANCE 0 is always "Scene Root" (`object_index = -1`); every
    ///   subsequent record uses it as the parent
    /// - one identity-transform INSTANCE per cluster MESH
    /// - one INSTANCE per `instanced geometry instances[]` placement
    ///   with the per-placement transform (3-vec3 forward/left/up
    ///   rotation matrix → quaternion, position × 100 cm, uniform scale)
    /// - one INSTANCE per portal / weather polyhedron / collision BSP
    /// - one INSTANCE per sbsp marker (rotation+position from the tag,
    ///   parented to Scene Root)
    /// - one INSTANCE per `environment_objects[]` placement (xref to the
    ///   palette OBJECT, transform from the placement)
    ///
    /// Materials gain `+portal` / `+weather` / `@collision_only` marker
    /// entries, and an `@<shader>` entry per collision material, on demand
    /// so Tool.exe re-extracts each recompile-only category back into its
    /// proper tag block.
    ///
    /// sbsp `render geometry` is structurally identical to render_model's,
    /// so the per-mesh data path reuses the shared [`crate::geometry`]
    /// helpers (`CompressionBounds`, generic field readers, BSP edge-ring
    /// walker). The triangle-strip → list converter [`crate::geometry`]
    /// also exposes is *not* used here — H3 sbsp meshes are always
    /// triangle lists despite some carrying a misleading `index buffer
    /// type = triangle strip` enum value.
    ///
    /// Each material carries its shader's own name; use
    /// [`Self::from_scenario_structure_bsp_naming`] with the kit's shader
    /// collections for names that re-import to the same shaders.
    pub fn from_scenario_structure_bsp(tag: &TagFile) -> Result<Self, AssError> {
        Self::from_scenario_structure_bsp_naming(tag, &crate::shader_collections::NoShaders)
    }

    /// [`Self::from_scenario_structure_bsp`], naming each material as
    /// [`ShaderResolver::ass_name`](crate::shader_collections::ShaderResolver::ass_name)
    /// does: with a kit's
    /// [`ShaderCollections`](crate::shader_collections::ShaderCollections),
    /// a shader only a named collection reaches is written
    /// `<collection> <name>`, so tool (and
    /// [`crate::sbsp_import::structure_bsp_from_ass_resolving`]) resolves
    /// the exported scene to the shaders it came from.
    pub fn from_scenario_structure_bsp_naming(
        tag: &TagFile,
        shaders: &dyn crate::shader_collections::ShaderResolver,
    ) -> Result<Self, AssError> {
        let root = tag.root();
        // Materials grow as parts naming no sbsp material get the
        // `default` fallback and as recompile-only categories (portals,
        // weather, collision) need their own `+portal` / `+weather` /
        // `@collision` marker materials so Tool.exe re-extracts them into
        // the right tag blocks. A part's index is checked against the
        // sbsp's own count, taken before any of those are appended.
        let mut materials = read_materials(&root, shaders)?;
        let sbsp_materials = materials.len();

        let clusters = root.field_path("clusters").and_then(|f| f.as_block())
            .ok_or(AssError::MissingField("clusters"))?;
        let meshes = root.field_path("render geometry/meshes").and_then(|f| f.as_block())
            .ok_or(AssError::MissingField("render geometry/meshes"))?;
        let pmt = root.field_path("render geometry/per mesh temporary").and_then(|f| f.as_block())
            .ok_or(AssError::MissingField("render geometry/per mesh temporary"))?;

        // Halo: Campaign Evolved is a Blam/Unreal hybrid: the Blam tag
        // owns collision and placement while Unreal owns everything
        // rendered. Its BSPs therefore carry no render geometry at all
        // — `per mesh temporary` is empty and every mesh reports
        // `index buffer index = -1` — but a complete collision model,
        // one `collision info` per instanced geometry definition.
        // Recognise that shape and source the definition meshes from
        // collision instead, so these BSPs export their real content
        // rather than an almost-empty scene.
        //
        // Deliberately gated on the whole block being empty rather than
        // per-definition: H3/ODST/Reach/H4 also have definitions whose
        // render mesh is missing, and quietly emitting collision for
        // just those would change their long-standing output (51 of 428
        // definitions on Reach's cex_beaver_creek alone).
        let collision_only = pmt.is_empty();

        let mut objects: Vec<AssObject> = Vec::new();
        let mut instances: Vec<AssInstance> = Vec::new();

        // INSTANCE 0 is always "Scene Root" — a parent-only marker
        // (object_index = -1) that all geometry/light placements
        // chain off via parent_id. Matches the H3 source-tree
        // authoring convention from Maya/Max where every instance
        // is a child of the world Scene Root node.
        instances.push(AssInstance::scene_root());

        // Clusters → MESH OBJECTs at origin.
        // Per the H3 sbsp partitioning rule (verified empirically by
        // the H3 Blender Toolset's `_mesh_decoder.py`): a mesh whose
        // index is >= `render geometry/compression info` count is a
        // CLUSTER mesh, vertices already in world units — no
        // compression bounds applied (identity). The bounds-compressed
        // path is for instanced geometries (handled below, where each
        // def carries its own `compression index`).
        let cluster_bounds = CompressionBounds::identity();
        for ci in 0..clusters.len() {
            let cluster = clusters.element(ci).unwrap();
            let mesh_idx = cluster.read_int_any("mesh index").unwrap_or(-1);
            if mesh_idx < 0 || (mesh_idx as usize) >= meshes.len() { continue; }
            let mesh = meshes.element(mesh_idx as usize).unwrap();
            if (mesh_idx as usize) >= pmt.len() { continue; }
            let mesh_pmt = pmt.element(mesh_idx as usize).unwrap();

            let object = build_cluster_object(&mesh, &mesh_pmt, &cluster_bounds, &mut materials, sbsp_materials)?;
            if object.vertices_len() == 0 { continue; }
            let object_index = objects.len() as i32;
            objects.push(object);
            instances.push(AssInstance {
                object_index,
                name: format!("cluster_{ci}"),
                unique_id: instances.len() as i32,
                parent_id: 0, // Scene Root
                ..Default::default()
            });
        }
        // Cluster portals. Each portal is a convex polygon separating
        // two clusters. To round-trip through Tool.exe we emit each
        // portal as a `+portal`-named MESH so the compiler re-extracts
        // it into `cluster_portals[]`. Vertices are stored in
        // world-space (ASS cm = tag world units × 100).
        push_portals(&root, &mut materials, &mut objects, &mut instances);

        // Instanced geometries definitions → OBJECTs +
        // instanced geometry instances → INSTANCEs.
        // Definitions live in the raw_resources block (an inline
        // resource container that holds collision BSP + instance
        // defs, distinct from the api-resource pageables).
        let defs = root.field_path("resource interface/raw_resources[0]/raw_items/instanced geometries definitions")
            .and_then(|f| f.as_block());
        let inst_block = root.field_path("instanced geometry instances")
            .and_then(|f| f.as_block());
        if let (Some(defs), Some(inst_block)) = (defs, inst_block) {
            // Build one OBJECT per definition, with content-based
            // deduplication so two definitions whose decompressed
            // (vertex, triangle) data is byte-identical share a
            // single OBJECT. This matches what source ASS files
            // emit — the artist-side toolchain dedupes by mesh
            // content because Maya/Max materializes shared meshes
            // as instances pointing at one underlying mesh.
            let mut def_object_index: Vec<Option<i32>> = vec![None; defs.len()];
            let mut content_to_object_index: HashMap<Vec<u8>, i32> = HashMap::new();
            // Collision-sourced definition meshes carry the
            // `@collision_only` marker material, same as the structure
            // collision BSP below, so Tool.exe re-extracts them into
            // collision rather than treating them as render geometry.
            let def_coll_mat_idx = if collision_only {
                ensure_special_material(&mut materials, "@collision_only") as i32
            } else {
                -1
            };
            let comp_count = root
                .field_path("render geometry/compression info")
                .and_then(|f| f.as_block())
                .map(|b| b.len())
                .unwrap_or(0);
            // `di` addresses the definition block and its object index in step.
            #[allow(clippy::needless_range_loop)]
            for di in 0..defs.len() {
                let def = defs.element(di).unwrap();
                let object = if collision_only {
                    let mut verts: Vec<AssVertex> = Vec::new();
                    let mut tris: Vec<AssTriangle> = Vec::new();
                    if let Some(coll) = def.field("collision info").and_then(|f| f.as_struct()) {
                        append_collision_surfaces(&coll, &mut |_| def_coll_mat_idx, &mut verts, &mut tris);
                    }
                    AssObject {
                        xref_filepath: String::new(),
                        xref_objectname: String::new(),
                        payload: AssObjectPayload::Mesh { vertices: verts, triangles: tris },
                    }
                } else {
                    let mesh_idx = def.read_int_any("mesh index").unwrap_or(-1);
                    let comp_idx = def.read_int_any("compression index").unwrap_or(0).max(0) as usize;
                    if mesh_idx < 0 || (mesh_idx as usize) >= meshes.len() { continue; }
                    if (mesh_idx as usize) >= pmt.len() { continue; }
                    // The same rule the cluster path above uses, and it
                    // is about the *mesh* index rather than the
                    // compression one: a mesh at or past the compression
                    // info count is already in world units. A definition
                    // whose mesh is one of those must read identity too —
                    // reading bounds out of an empty block hands back an
                    // inverted box, and an odd number of negative spans
                    // mirrors the geometry through the origin.
                    let mesh = meshes.element(mesh_idx as usize).unwrap();
                    let bounds = if (mesh_idx as usize) >= comp_count {
                        CompressionBounds::identity()
                    } else {
                        read_compression_bounds_at(&root, comp_idx)
                    }
                    .for_mesh(&mesh);
                    // No winding swap for an inverted span: decompression
                    // is `min + q·(max − min)`, which returns the authored
                    // point whatever the span's sign, so the stored winding
                    // is already the authored one. (None of 157,593 shipped
                    // H3/ODST/Reach/H4 instanced definitions has an
                    // inverted span anyway.)
                    let mesh_pmt = pmt.element(mesh_idx as usize).unwrap();
                    build_cluster_object(&mesh, &mesh_pmt, &bounds, &mut materials, sbsp_materials)?
                };
                if object.vertices_len() == 0 { continue; }
                def_object_index[di] = Some(dedupe_insert(&mut content_to_object_index, &mut objects, object));
            }

            // Now walk placements; emit one INSTANCE per placement
            // pointing at the definition's object with the placement's
            // 3-vec3-rotation + position + scale transform.
            for ii in 0..inst_block.len() {
                let inst = inst_block.element(ii).unwrap();
                let def_idx = inst.read_int_any("instance definition").unwrap_or(-1);
                if def_idx < 0 || (def_idx as usize) >= def_object_index.len() { continue; }
                let Some(object_index) = def_object_index[def_idx as usize] else { continue; };
                let scale = inst.read_real("scale").unwrap_or(1.0);
                // Schema: forward/left/up are `real_vector_3d`,
                // position is `real_point_3d`.
                let f = inst.read_vec3("forward");
                let l = inst.read_vec3("left");
                let u = inst.read_vec3("up");
                let p = inst.read_point3d("position");
                // A mirrored placement has a basis with negative
                // determinant, and no quaternion describes one. Levels
                // mirror a prop rather than author its twin, so this is
                // ordinary content: `construct` has three, and they came
                // back ten metres from where they belong.
                //
                // An improper basis is a proper rotation with the sign
                // pulled out -- B = -R, so `scale * B` is `(-scale) * R`.
                // The rotation goes in the quaternion and the sign goes
                // in the scale, which loses nothing and needs no field
                // the format does not already have.
                let (rot, scale) = rotation_and_signed_scale(f, l, u, scale);
                // Tool stores the name without the `%` that made the source
                // instance instanced geometry (H3 MCC tool.exe
                // `sub_140189700`); it goes back on, or tool would read the
                // placement back as structure.
                let name = format!("%{}", inst.read_string_id("name").unwrap_or_else(|| format!("instance_{ii}")));
                instances.push(AssInstance {
                    object_index,
                    name,
                    unique_id: instances.len() as i32,
                    parent_id: 0, // Scene Root
                    inheritance_flag: 0,
                    local_rotation: rot,
                    local_translation: p * SCALE,
                    local_scale: scale,
                    pivot_rotation: RealQuaternion::IDENTITY,
                    pivot_translation: RealPoint3d::ZERO,
                    pivot_scale: 1.0,
                    bone_groups: Vec::new(),
                });
            }
        }

        push_weather_polyhedra(&root, &mut materials, &mut objects, &mut instances);
        push_markers(&root, &mut objects, &mut instances);
        push_environment_objects(&root, &mut objects, &mut instances);

        // Structure collision BSP. Lives at
        // `resource interface/raw_resources[0]/raw_items/collision bsp`.
        // Same shape as collision_model BSPs — surfaces walk an
        // edge ring (each edge belongs to two surfaces; matching
        // side decides start-vs-end vertex emission). Emit as a
        // single MESH OBJECT with `@collision_only`-named material
        // so Tool.exe re-extracts it into the tag's collision BSP
        // on recompile. Reuses crate::geometry::walk_surface_ring.
        // Which field holds the sealed world varies by generation, and
        // reading only one silently loses it: H3/ODST have just
        // `collision bsp` (and Campaign Evolved fills the same one),
        // while Reach/H4/H2A moved it to `large collision bsp` — same
        // surfaces/edges/vertices shape, 46,178 surfaces on Reach's
        // cex_beaver_creek. Read whichever are present.
        let coll_blocks: Vec<_> = ["collision bsp", "large collision bsp"]
            .into_iter()
            .filter_map(|name| {
                root.field_path(&format!(
                    "resource interface/raw_resources[0]/raw_items/{name}"
                ))
                .and_then(|f| f.as_block())
            })
            .collect();
        if !coll_blocks.is_empty() {
            // Each surface on its collision material's own `@` material
            // ([`collision_surface_material`]), except on a Campaign
            // Evolved BSP, whose export keeps every collision face on the
            // one `@collision_only` marker as it always has.
            let names = if collision_only {
                Vec::new()
            } else {
                collision_material_names(&root, |entry| match entry.read_tag_ref_with_group("render method") {
                    Some((group_tag, path)) if !path.is_empty() => {
                        Some(shaders.ass_name(&crate::shader_collections::ShaderTag { group_tag, path }))
                    }
                    _ => None,
                })
            };
            let marker = collision_only.then(|| ensure_special_material(&mut materials, "@collision_only") as i32);
            let mut assigned = HashMap::new();
            let mut material_of = |surface_material: i32| {
                marker.unwrap_or_else(|| {
                    collision_surface_material(&names, surface_material, &mut assigned, &mut materials)
                })
            };
            let mut coll_verts: Vec<AssVertex> = Vec::new();
            let mut coll_tris: Vec<AssTriangle> = Vec::new();
            for coll_block in &coll_blocks {
                for ci in 0..coll_block.len() {
                    let bsp = coll_block.element(ci).unwrap();
                    append_collision_surfaces(&bsp, &mut material_of, &mut coll_verts, &mut coll_tris);
                }
            }
            if !coll_verts.is_empty() {
                let object_index = objects.len() as i32;
                objects.push(AssObject {
                    xref_filepath: String::new(),
                    xref_objectname: String::new(),
                    payload: AssObjectPayload::Mesh { vertices: coll_verts, triangles: coll_tris },
                });
                instances.push(AssInstance {
                    object_index,
                    name: "@CollideOnly".to_owned(),
                    unique_id: instances.len() as i32,
                    parent_id: 0,
                    ..Default::default()
                });
            }
        }

        Ok(Self::with_header(("blam-tags", "0.1", "blam-tag-shell"), materials, objects, instances))
    }

    /// Reconstruct an ASS scene from a Halo 2 `scenario_structure_bsp`.
    /// Same overall shape as [`Self::from_scenario_structure_bsp`] (the
    /// H3 reader) — clusters → MESH, instanced geometries → MESH +
    /// INSTANCE, portals/weather/markers/environment-objects/collision
    /// as recompile marker geometry — but H2 stores render geometry in
    /// the section format (`cluster data[0]/section`, like the H2
    /// render_model) rather than H3's `render geometry/meshes`, and its
    /// collision BSP lives in the top-level `collision bsp` block rather
    /// than an inline raw-resource. Emitted ASS targets **version 2**.
    pub fn from_scenario_structure_bsp_h2(tag: &TagFile) -> Result<Self, AssError> {
        let root = tag.root();
        let mut materials = read_materials_h2(&root)?;
        let materials_count = materials.len();

        let mut objects: Vec<AssObject> = Vec::new();
        let mut instances: Vec<AssInstance> = Vec::new();

        // INSTANCE 0 = Scene Root (parent-only marker).
        instances.push(AssInstance::scene_root());

        // Clusters → MESH OBJECTs at origin. H2 cluster geometry is a
        // single section under `cluster data[0]/section`.
        let clusters = root.field_path("clusters").and_then(|f| f.as_block())
            .ok_or(AssError::MissingField("clusters"))?;
        for ci in 0..clusters.len() {
            let cluster = clusters.element(ci).unwrap();
            let Some(section) = cluster.field_path("cluster data[0]/section").and_then(|f| f.as_struct())
            else { continue };
            let object = build_h2_section_object(&section, materials_count);
            if object.vertices_len() == 0 { continue; }
            let object_index = objects.len() as i32;
            objects.push(object);
            instances.push(AssInstance {
                object_index,
                name: format!("cluster_{ci}"),
                unique_id: instances.len() as i32,
                parent_id: 0,
                ..Default::default()
            });
        }

        // Cluster portals → `+portal`-named MESHes (recompile markers).
        push_portals(&root, &mut materials, &mut objects, &mut instances);

        // Instanced geometries → one MESH per definition (content-deduped)
        // + one INSTANCE per placement. H2 IGD geometry is a section under
        // `render info/render data[0]/section`.
        let defs = root.field_path("instanced geometries definitions").and_then(|f| f.as_block());
        let inst_block = root.field_path("instanced geometry instances").and_then(|f| f.as_block());
        if let (Some(defs), Some(inst_block)) = (defs, inst_block) {
            let mut def_object_index: Vec<Option<i32>> = vec![None; defs.len()];
            let mut content_to_object_index: HashMap<Vec<u8>, i32> = HashMap::new();
            // `di` addresses the definition block and its object index in step.
            #[allow(clippy::needless_range_loop)]
            for di in 0..defs.len() {
                let def = defs.element(di).unwrap();
                let Some(section) = def.field_path("render info/render data[0]/section").and_then(|f| f.as_struct())
                else { continue };
                let object = build_h2_section_object(&section, materials_count);
                if object.vertices_len() == 0 { continue; }
                def_object_index[di] = Some(dedupe_insert(&mut content_to_object_index, &mut objects, object));
            }
            for ii in 0..inst_block.len() {
                let inst = inst_block.element(ii).unwrap();
                let def_idx = inst.read_int_any("instance definition").unwrap_or(-1);
                if def_idx < 0 || (def_idx as usize) >= def_object_index.len() { continue; }
                let Some(object_index) = def_object_index[def_idx as usize] else { continue; };
                let scale = inst.read_real("scale").unwrap_or(1.0);
                let f = inst.read_vec3("forward");
                let l = inst.read_vec3("left");
                let u = inst.read_vec3("up");
                let p = inst.read_point3d("position");
                // A mirrored placement has an improper basis; its mirror
                // rides in the sign of the scale, as on the Halo 3 path.
                let (rot, scale) = rotation_and_signed_scale(f, l, u, scale);
                let name = inst.read_string_id("name").unwrap_or_else(|| format!("instance_{ii}"));
                instances.push(AssInstance {
                    object_index,
                    name,
                    unique_id: instances.len() as i32,
                    parent_id: 0,
                    inheritance_flag: 0,
                    local_rotation: rot,
                    local_translation: p * SCALE,
                    local_scale: scale,
                    pivot_rotation: RealQuaternion::IDENTITY,
                    pivot_translation: RealPoint3d::ZERO,
                    pivot_scale: 1.0,
                    bone_groups: Vec::new(),
                });
            }
        }

        push_weather_polyhedra(&root, &mut materials, &mut objects, &mut instances);
        push_markers(&root, &mut objects, &mut instances);
        push_environment_objects(&root, &mut objects, &mut instances);

        // Structure collision BSP → single `@CollideOnly` MESH. H2 keeps
        // it in the top-level `collision bsp` block.
        if let Some(coll_block) = root.field_path("collision bsp").and_then(|f| f.as_block()) {
            // Each surface on its collision material's own `@` material
            // ([`collision_surface_material`]), named as `materials` are
            // above: the shader in use, else the one it replaced.
            let names = collision_material_names(&root, |entry| {
                let path = entry
                    .read_tag_ref_path("new shader")
                    .filter(|path| !path.is_empty())
                    .or_else(|| entry.read_tag_ref_path("old shader"))
                    .filter(|path| !path.is_empty())?;
                Some(crate::geometry::shader_basename(&path))
            });
            let mut assigned = HashMap::new();
            let mut material_of = |surface_material: i32| {
                collision_surface_material(&names, surface_material, &mut assigned, &mut materials)
            };
            // The same edge-ring walk as H3's, so the faces get the same
            // ring-derived normals rather than all pointing up.
            let mut verts = Vec::new();
            let mut tris = Vec::new();
            for ci in 0..coll_block.len() {
                if let Some(bsp) = coll_block.element(ci) {
                    append_collision_surfaces(&bsp, &mut material_of, &mut verts, &mut tris);
                }
            }
            if !verts.is_empty() {
                let object_index = objects.len() as i32;
                objects.push(AssObject {
                    xref_filepath: String::new(),
                    xref_objectname: String::new(),
                    payload: AssObjectPayload::Mesh { vertices: verts, triangles: tris },
                });
                instances.push(AssInstance {
                    object_index,
                    name: "@CollideOnly".to_owned(),
                    unique_id: instances.len() as i32,
                    parent_id: 0,
                    ..Default::default()
                });
            }
        }

        Ok(Self::with_header(("blam-tags", "0.1", "blam-tag-shell"), materials, objects, instances))
    }

    /// Walk a parsed `render_model` tag and reconstruct an ASS scene
    /// suitable for re-import via Tool. Counterpart to
    /// [`crate::JmsFile::from_render_model`] for the same input —
    /// ASS is the format Bungie's pipeline used for any render_model
    /// that needs **instance geometry** (decorators, level objects).
    ///
    /// Skin weights are not exported, and tool would not read them:
    /// every vertex is written with no influences. H3 MCC tool.exe binds
    /// each ASS mesh vertex rigidly to the node it creates for the
    /// mesh's instance, with weight 1.0, and copies only position,
    /// normal and UVs from the ASS vertex (`sub_1400F5700`, reached
    /// with `a5 = 1` for every ASS instance through `sub_1400F4F00`).
    /// A skinned model therefore re-imports through ASS as rigid
    /// geometry at bind pose; use [`crate::JmsFile::from_render_model`]
    /// to keep its weights.
    ///
    /// Empirically across halo3_mcc: every render_model with
    /// `instance mesh index >= 0` was sourced from a `.ass` file (141
    /// of them); every `.jms`-sourced render_model has no instance
    /// geometry. JMS literally has no `INSTANCES` section to carry
    /// the per-placement transforms, so going round-trip-through-Tool
    /// for these requires emitting ASS.
    ///
    /// OBJECTs emitted:
    /// - one MESH per `(region, permutation, mesh_index_off)` cell
    ///   — same content-grouping the JMS path uses, but each cell is
    ///   its own OBJECT here (vs JMS where everything lives in a
    ///   global vertex/triangle pool keyed by material).
    /// - one MESH per `instance placements[i]`, holding only
    ///   `subparts[i]` of the instance mesh (`meshes[instance mesh
    ///   index]`), vertices in mesh-local space. Placements whose
    ///   subparts are identical share one MESH.
    /// - one SPHERE per `marker_groups[].markers[]` entry. SPHERE
    ///   class with `# <group>` instance name parented to the marker's
    ///   `node_index` bone. Mirrors the H3 source-tree convention.
    ///
    /// INSTANCEs emitted:
    /// - INSTANCE 0 is "Scene Root" (object_index = -1).
    /// - one frame INSTANCE per render_model node (bones), named
    ///   `b_<node>` as the sources name them and tool's skeleton search
    ///   needs, parented through the node hierarchy. These carry no mesh — they're
    ///   the armature scaffolding Tool uses to round-trip the
    ///   skeleton on re-compile.
    /// - one INSTANCE per region-permutation MESH parented to its
    ///   rigid-fallback bone (or Scene Root if none).
    /// - one INSTANCE per `instance placements[]` entry, named exactly as
    ///   the tag stores the placement (the source's `%name`) — each
    ///   placement spawns its own subpart's OBJECT, parented to
    ///   `node_index`. The tag's `(forward, left, up, position) × scale`
    ///   is in model space, so the local is the bone's bind undone and
    ///   tool's `parent world × local × pivot` gives the placement back.
    ///   **This is the round-trip-critical bit Tool re-extracts back into
    ///   `instance placements[]` on recompile.**
    ///
    /// A material is one `(shader, cell)` pair: its `name` is the shader's
    /// tag basename and its `material_name` the cell, `"<perm> <region>"`,
    /// the two tokens tool's material-name parser reads. A placement's cell
    /// is the one the instance masks recover:
    /// empty for a region-less model, the permutation its instance mask
    /// singles out (Reach, Halo 4), else `default default` (tool's legacy
    /// single-region cell) standing in. No `(slot)` prefix is written: tool
    /// parses none on the ASS path.
    ///
    /// A rigid mesh's INSTANCE is parented to its rigid node's bone, so its
    /// unweighted vertices bind to that node, with a pivot that cancels the
    /// bone's bind transform. Tool's rule (H3 MCC tool.exe `sub_140112240` /
    /// `sub_1400F0050` / `sub_1400F7200`, Reach's the same): the model root
    /// ("origin") is the first instance named `!…`, not Scene Root or the
    /// root bone; with `R` = inverse(the origin's world), or identity when
    /// there is none, a mesh's vertices go to `R × parent world × local ×
    /// pivot`, except that a mesh parented to the origin gets its pivot only;
    /// Scene Root's own transform is used, not assumed identity. This export
    /// writes Scene Root at identity and no `!` instance, so `R` is identity,
    /// and the pivot inverse(bone world) leaves the model-space vertices
    /// where they are: the pivot round-trips exactly.
    pub fn from_render_model(tag: &TagFile) -> Result<Self, AssError> {
        let root = tag.root();

        let mut materials: Vec<AssMaterial> = Vec::new();
        let mut objects: Vec<AssObject> = Vec::new();
        let mut instances: Vec<AssInstance> = Vec::new();

        // INSTANCE 0: Scene Root.
        instances.push(AssInstance::scene_root());

        // Bones: emit one frame INSTANCE per render_model node, with
        // parent_id chained through the node hierarchy. Indices into
        // `instances` for each node are recorded in `node_to_instance`
        // so later mesh placements (regions/permutations + instance
        // placements + markers) can parent themselves to the right bone.
        let nodes = read_rm_nodes_local(&root)?;
        let mut node_to_instance: Vec<i32> = vec![-1; nodes.len()];
        // Each node's bind transform relative to the model, in ASS units, as
        // tool chains the bone INSTANCEs below.
        let mut node_world: Vec<RealOrientation> = Vec::with_capacity(nodes.len());
        for (i, n) in nodes.iter().enumerate() {
            // Parent INSTANCE: Scene Root (0) for root nodes; otherwise
            // the bone's parent's INSTANCE. The render_model nodes block
            // stores parent-before-child, so node_to_instance[parent]
            // is always populated when we get here.
            let parent_inst = if n.parent < 0 {
                0
            } else {
                node_to_instance.get(n.parent as usize).copied().unwrap_or(0)
            };
            let inst_idx = instances.len() as i32;
            instances.push(AssInstance {
                object_index: -1,
                name: bone_instance_name(&n.name),
                unique_id: inst_idx,
                parent_id: parent_inst,
                inheritance_flag: 0,
                local_rotation: n.rotation,
                local_translation: n.translation * SCALE,
                local_scale: 1.0,
                pivot_rotation: RealQuaternion::IDENTITY,
                pivot_translation: RealPoint3d::ZERO,
                pivot_scale: 1.0,
                bone_groups: Vec::new(),
            });
            node_to_instance[i] = inst_idx;
            let local = RealOrientation { rotation: n.rotation, translation: n.translation * SCALE, scale: 1.0 };
            let world = usize::try_from(n.parent)
                .ok()
                .and_then(|parent| node_world.get(parent).copied())
                .map_or(local, |parent| parent.multiply(local));
            node_world.push(world);
        }

        // Cache geometry blocks once.
        let bounds = crate::geometry::read_compression_bounds(&root);
        let meshes = root.field_path("render geometry/meshes").and_then(|f| f.as_block())
            .ok_or(AssError::MissingField("render geometry/meshes"))?;
        let pmt = root.field_path("render geometry/per mesh temporary").and_then(|f| f.as_block())
            .ok_or(AssError::MissingField("render geometry/per mesh temporary"))?;
        let mats_block = root.field_path("materials").and_then(|f| f.as_block())
            .ok_or(AssError::MissingField("materials"))?;
        let regions_block = root.field_path("regions").and_then(|f| f.as_block())
            .ok_or(AssError::MissingField("regions"))?;

        // Walk regions × permutations and emit one MESH OBJECT per
        // mesh referenced by a permutation, plus one INSTANCE per
        // (region, permutation) cell parented to the rigid-fallback
        // bone where applicable.
        for ri in 0..regions_block.len() {
            let region = regions_block.element(ri).unwrap();
            let region_name = region.read_string_id("name").unwrap_or_default();
            let perms = match region.field("permutations").and_then(|f| f.as_block()) {
                Some(b) => b,
                None => continue,
            };
            for pi in 0..perms.len() {
                let perm = perms.element(pi).unwrap();
                let perm_name = perm.read_string_id("name").unwrap_or_default();
                let mesh_idx = perm.read_int_any("mesh index").unwrap_or(-1);
                let mesh_count = perm.read_int_any("mesh count").unwrap_or(0);
                if mesh_idx < 0 || mesh_count <= 0 { continue; }

                for mi_off in 0..mesh_count as usize {
                    let mi = mesh_idx as usize + mi_off;
                    if mi >= meshes.len() || mi >= pmt.len() { continue; }
                    let mesh = meshes.element(mi).unwrap();
                    let mesh_pmt = pmt.element(mi).unwrap();
                    let cell_label = format!("{} {}", perm_name, region_name);
                    let object = build_render_model_object(
                        &mesh, &mesh_pmt, &mats_block, &bounds.for_mesh(&mesh), &mut materials, &cell_label,
                        None,
                    )?;
                    if object.vertices_len() == 0 { continue; }
                    let object_index = objects.len() as i32;
                    objects.push(object);

                    // Rigid-fallback parenting: if the mesh has a
                    // `rigid node index >= 0`, parent the INSTANCE
                    // there; otherwise hang it off Scene Root.
                    let rigid_node = mesh.read_int_any("rigid node index")
                        .map(|v| v as i32).filter(|&v| v >= 0);
                    let bone = rigid_node
                        .and_then(|n| Some((node_to_instance.get(n as usize).copied()?, node_world.get(n as usize)?)))
                        .filter(|&(v, _)| v >= 0);
                    let parent_inst = bone.map_or(0, |(v, _)| v);
                    // Tool places the vertices at the bone's world times the
                    // pivot; the vertices are model space already, so the
                    // pivot undoes the bone (the model root is Scene Root,
                    // at identity).
                    let pivot = bone.map_or(RealOrientation::IDENTITY, |(_, world)| rigid_mesh_pivot(world));
                    instances.push(AssInstance {
                        object_index,
                        name: format!("{}:{}", region_name, perm_name),
                        unique_id: instances.len() as i32,
                        parent_id: parent_inst,
                        pivot_rotation: pivot.rotation,
                        pivot_translation: pivot.translation,
                        pivot_scale: pivot.scale,
                        ..Default::default()
                    });
                }
            }
        }

        // Instance placements — the round-trip-critical bit.
        // `instance mesh index` points at one mesh whose subparts hold
        // the modular geometry, and `instance placements[i]` draws
        // `subparts[i]` and nothing else: the game walks the two blocks
        // in step, one visibility bit per placement selecting the subpart
        // of the same index. So each placement places an OBJECT holding
        // only its own subpart, parented to its `node_index`. Placing the
        // whole mesh at every placement drew every piece N times over.
        // Placements whose subparts carry the same geometry share one
        // OBJECT, which is what an instanced definition is.
        let instance_mesh_index = root.read_int_any("instance mesh index").unwrap_or(-1);
        if instance_mesh_index >= 0 {
            let imi = instance_mesh_index as usize;
            if imi < meshes.len() && imi < pmt.len() {
                let placements = root.field("instance placements").and_then(|f| f.as_block());
                if let Some(placements) = placements {
                    let mesh = meshes.element(imi).unwrap();
                    let mesh_pmt = pmt.element(imi).unwrap();
                    let mut by_content: HashMap<Vec<u8>, i32> = HashMap::new();
                    let cells = crate::geometry::instance_placement_cells(&root, placements.len());
                    for (ii, cell) in cells.iter().enumerate() {
                        let object = build_render_model_object(
                            &mesh, &mesh_pmt, &mats_block, &bounds.for_mesh(&mesh), &mut materials,
                            cell, Some(ii),
                        )?;
                        // A placement whose subpart holds nothing draws
                        // nothing, so it has nothing to place.
                        if object.vertices_len() == 0 {
                            continue;
                        }
                        let object_index = *by_content
                            .entry(object_content_key(&object))
                            .or_insert_with(|| {
                                objects.push(object);
                                (objects.len() - 1) as i32
                            });

                        let placement = placements.element(ii).unwrap();
                        let placement_name = placement.read_string_id("name")
                            .unwrap_or_else(|| format!("instance_{ii}"));
                        // The name exactly as the tag stores it: the
                        // sources' own `%name`, with no `(cell) ` prefix
                        // (the cell rides on the materials).
                        let name = placement_name;
                        let node_idx = placement.read_int_any("node_index")
                            .map(|v| v as i32).unwrap_or(-1);
                        let scale = placement.read_real("scale").unwrap_or(1.0);
                        let f = placement.read_vec3("forward");
                        let l = placement.read_vec3("left");
                        let u = placement.read_vec3("up");
                        let p = placement.read_point3d("position");
                        let (rotation, scale) = rotation_and_signed_scale(f, l, u, scale);
                        // The tag stores the placement in model space (the
                        // source's parent world × local × pivot), so under
                        // its bone the local is the bone's bind undone:
                        // tool's parent world × local × pivot is then the
                        // placement again, with the pivot at identity.
                        let placed = RealOrientation { rotation, translation: p * SCALE, scale };
                        let bone = usize::try_from(node_idx).ok().and_then(|node| {
                            Some((node_to_instance.get(node).copied().filter(|&v| v >= 0)?, node_world.get(node)?))
                        });
                        let (parent_inst, local) =
                            bone.map_or((0, placed), |(inst, world)| (inst, placement_local(world, placed)));
                        instances.push(AssInstance {
                            object_index,
                            name,
                            unique_id: instances.len() as i32,
                            parent_id: parent_inst,
                            inheritance_flag: 0,
                            local_rotation: local.rotation,
                            local_translation: local.translation,
                            local_scale: local.scale,
                            pivot_rotation: RealQuaternion::IDENTITY,
                            pivot_translation: RealPoint3d::ZERO,
                            pivot_scale: 1.0,
                            bone_groups: Vec::new(),
                        });
                    }
                }
            }
        }

        // Markers — render_model markers live in `marker groups[].markers[]`.
        // Emit each as a SPHERE primitive parented to its bone, with
        // the `#<group>` source-tree name convention.
        if let Some(groups) = root.field("marker groups").and_then(|f| f.as_block()) {
            for gi in 0..groups.len() {
                let group = groups.element(gi).unwrap();
                let group_name = group.read_string_id("name").unwrap_or_default();
                let markers = match group.field("markers").and_then(|f| f.as_block()) {
                    Some(b) => b, None => continue,
                };
                for mi in 0..markers.len() {
                    let m = markers.element(mi).unwrap();
                    let node_idx = m.read_int_any("node index")
                        .map(|v| v as i32).unwrap_or(-1);
                    let translation = m.read_point3d("translation");
                    let rotation = m.read_quat("rotation");
                    let radius = m.read_real("scale").unwrap_or(0.01);
                    let object_index = objects.len() as i32;
                    objects.push(AssObject {
                        xref_filepath: String::new(),
                        xref_objectname: String::new(),
                        payload: AssObjectPayload::Sphere {
                            material: -1,
                            radius: radius * SCALE,
                        },
                    });
                    let parent_inst = if node_idx >= 0 {
                        node_to_instance.get(node_idx as usize).copied()
                            .filter(|&v| v >= 0).unwrap_or(0)
                    } else {
                        0
                    };
                    instances.push(AssInstance {
                        object_index,
                        name: format!("#{}", group_name),
                        unique_id: instances.len() as i32,
                        parent_id: parent_inst,
                        inheritance_flag: 0,
                        local_rotation: rotation,
                        local_translation: translation * SCALE,
                        local_scale: 1.0,
                        pivot_rotation: RealQuaternion::IDENTITY,
                        pivot_translation: RealPoint3d::ZERO,
                        pivot_scale: 1.0,
                        bone_groups: Vec::new(),
                    });
                }
            }
        }

        Ok(Self::with_header(("MAX", "8.0", "blam-tags"), materials, objects, instances))
    }

    /// Write the ASS as version 7 (H3) text format. Convenience
    /// wrapper over [`Self::write_version`].
    pub fn write<W: Write>(&self, w: &mut W) -> Result<(), AssError> {
        self.write_version(w, 7)
    }

    /// Write the ASS in the given format version. Halo 2 emits version
    /// 2, Halo 3 version 7. The format deltas (from the H3 Blender
    /// Toolset's `file_ass/build_asset.py`) are gated below:
    /// the material BM strings (`BM_FLAGS`, `BM_LMRES`, lighting) appear at `>= 4`,
    /// per-vertex color at `>= 6`, the `index\tweight` node form at
    /// `>= 3` (older writes them on two lines), the 3-component UV at
    /// `>= 5` (older is 2-component), and the inline triangle form at
    /// `>= 3` (older writes material/v0/v1/v2 on four lines).
    pub fn write_version<W: Write>(&self, w: &mut W, version: u32) -> Result<(), AssError> {
        writeln!(w, ";### HEADER ###")?;
        writeln!(w, "{version}")?;
        writeln!(w, "\"{}\"", self.header_tool)?;
        writeln!(w, "\"{}\"", self.header_tool_version)?;
        writeln!(w, "\"{}\"", self.header_user)?;
        writeln!(w, "\"{}\"", self.header_machine)?;
        writeln!(w)?;

        writeln!(w, ";### MATERIALS ###")?;
        writeln!(w, "{}", self.materials.len())?;
        for (i, m) in self.materials.iter().enumerate() {
            writeln!(w)?;
            writeln!(w, ";MATERIAL {i}")?;
            writeln!(w, "\"{}\"", m.name)?;
            writeln!(w, "\"{}\"", m.material_name)?;
            if version >= 4 {
                writeln!(w, "{}", m.bm_strings.len())?;
                for s in &m.bm_strings {
                    writeln!(w, "\"{s}\"")?;
                }
            }
        }
        writeln!(w)?;

        writeln!(w, ";### OBJECTS ###")?;
        writeln!(w, "{}", self.objects.len())?;
        for (i, obj) in self.objects.iter().enumerate() {
            // OBJECT format per the H3 Blender exporter
            // (Halo-Asset-Blender-Development-Toolset
            // build_asset.py, write_objects). Class-specific payload
            // dispatch — MESH carries vertex/triangle data,
            // GENERIC_LIGHT carries the light parameter block,
            // SPHERE carries radius+material.
            writeln!(w)?;
            writeln!(w, ";OBJECT {i}")?;
            writeln!(w, "\"{}\"", obj.class_str())?;
            writeln!(w, "\"{}\"", obj.xref_filepath)?;
            writeln!(w, "\"{}\"", obj.xref_objectname)?;
            match &obj.payload {
                AssObjectPayload::Mesh { vertices, triangles } => {
                    write!(w, "{}", vertices.len())?;
                    for v in vertices {
                        writeln!(w)?;
                        write_floats(w, &v.position.to_array())?;
                        write_floats(w, &v.normal.to_array())?;
                        if version >= 6 {
                            write_floats(w, &[v.color.red, v.color.green, v.color.blue])?;
                        }
                        write!(w, "{}", v.node_set.len())?;
                        for (idx, weight) in &v.node_set {
                            if version >= 3 {
                                write!(w, "\n{}\t{:.10}", idx, weight)?;
                            } else {
                                write!(w, "\n{}\n{:.10}", idx, weight)?;
                            }
                        }
                        write!(w, "\n{}", v.uvs.len())?;
                        for uv in &v.uvs {
                            if version >= 5 {
                                write!(w, "\n{:.10}\t{:.10}\t{:.10}\n", uv.x, uv.y, uv.z)?;
                            } else {
                                write!(w, "\n{:.10}\t{:.10}", uv.x, uv.y)?;
                            }
                        }
                    }
                    write!(w, "\n{}", triangles.len())?;
                    for t in triangles {
                        if version >= 3 {
                            write!(w, "\n{}\t\t{}\t{}\t{}", t.material, t.v[0], t.v[1], t.v[2])?;
                        } else {
                            write!(w, "\n{}\n{}\n{}\n{}", t.material, t.v[0], t.v[1], t.v[2])?;
                        }
                    }
                    writeln!(w)?;
                }
                AssObjectPayload::GenericLight(l) => {
                    // SPOT/DIRECT/OMNI/AMBIENT class line, then
                    // color, intensity, hotspot, falloff,
                    // use_near, near_min, near_max, use_far,
                    // far_min, far_max, shape, aspect.
                    writeln!(w, "\"{}\"", l.kind.as_str())?;
                    write_floats(w, &[l.color.red, l.color.green, l.color.blue])?;
                    writeln!(w, "{:.10}", l.intensity)?;
                    writeln!(w, "{:.10}", l.hotspot_size)?;
                    writeln!(w, "{:.10}", l.hotspot_falloff)?;
                    writeln!(w, "{}", if l.use_near_attenuation { 1 } else { 0 })?;
                    writeln!(w, "{:.10}", l.near_atten_min)?;
                    writeln!(w, "{:.10}", l.near_atten_max)?;
                    writeln!(w, "{}", if l.use_far_attenuation { 1 } else { 0 })?;
                    writeln!(w, "{:.10}", l.far_atten_min)?;
                    writeln!(w, "{:.10}", l.far_atten_max)?;
                    writeln!(w, "{}", l.shape)?;
                    writeln!(w, "{:.10}", l.aspect)?;
                }
                AssObjectPayload::Sphere { material, radius } => {
                    writeln!(w, "{}", material)?;
                    writeln!(w, "{:.10}", radius)?;
                }
            }
        }
        writeln!(w)?;

        writeln!(w, ";### INSTANCES ###")?;
        writeln!(w, "{}", self.instances.len())?;
        for (i, inst) in self.instances.iter().enumerate() {
            writeln!(w)?;
            writeln!(w, ";INSTANCE {i}")?;
            writeln!(w, "{}", inst.object_index)?;
            writeln!(w, "\"{}\"", inst.name)?;
            writeln!(w, "{}", inst.unique_id)?;
            writeln!(w, "{}", inst.parent_id)?;
            writeln!(w, "{}", inst.inheritance_flag)?;
            write_floats(w, &inst.local_rotation.to_array())?;
            write_floats(w, &inst.local_translation.to_array())?;
            writeln!(w, "{:.10}", inst.local_scale)?;
            write_floats(w, &inst.pivot_rotation.to_array())?;
            write_floats(w, &inst.pivot_translation.to_array())?;
            writeln!(w, "{:.10}", inst.pivot_scale)?;
            // A reader takes exactly as many bone groups as the object's
            // vertices need, so a list of any other length would misread
            // everything after it. The groups are instance indices; the
            // vertices' local indices are no stand-in for them.
            let needed = usize::try_from(inst.object_index)
                .ok()
                .and_then(|i| self.objects.get(i))
                .map_or(0, AssObject::bone_group_count);
            if inst.bone_groups.len() != needed {
                return Err(AssError::BoneGroupCount {
                    instance: inst.name.clone(),
                    listed: inst.bone_groups.len(),
                    needed,
                });
            }
            for node_index in &inst.bone_groups {
                writeln!(w, "{node_index}")?;
            }
        }
        Ok(())
    }

    /// Append the lights from a parsed `scenario_structure_lighting_info`
    /// (.stli) tag to this AssFile. Each light definition becomes one
    /// `GENERIC_LIGHT` OBJECT carrying the light parameters (color,
    /// intensity, cone angles in DEGREES, attenuation bounds in cm).
    /// Each light instance becomes one INSTANCE pointing at its
    /// definition's object, with the placement transform built from
    /// `(forward, left=cross(up,forward), up)` columns.
    ///
    /// In the H3 source-tree workflow each scenario_structure_bsp
    /// pairs with one stli per `scenario.structure_bsps[i]` ref;
    /// callers load both and feed the stli here.
    pub fn add_lights_from_stli(&mut self, stli: &TagFile) -> Result<(), AssError> {
        let root = stli.root();

        // First pass: layer per-material emissive/attenuation/frustum
        // data from `material info[i]` onto our existing materials
        // (indexed-aligned with sbsp.materials). Append BM_LIGHTING_*
        // strings only when emissive_power > 0 (matches the H3
        // Blender exporter's `if material.ass_jms.power > 0:` gate).
        if let Some(mi_block) = root.field_path("material info").and_then(|f| f.as_block()) {
            for i in 0..mi_block.len() {
                if i >= self.materials.len() { break; }
                let mi = mi_block.element(i).unwrap();
                let power = mi.read_real("emissive power").unwrap_or(0.0);
                if power <= 0.0 { continue; }
                let color = mi.read_rgb("emissive color");
                let quality = mi.read_real("emissive quality").unwrap_or(0.0);
                let focus = mi.read_real("emissive focus").unwrap_or(0.0);
                let attenuation_enabled = crate::animation::flag_set(&mi, "flags", "use attenuation");
                let atten_falloff = mi.read_real("attenuation falloff").unwrap_or(0.0);
                let atten_cutoff = mi.read_real("attenuation cutoff").unwrap_or(0.0);
                let frustum_blend = mi.read_real("frustum blend").unwrap_or(0.0);
                // Frustum angles stored as `angle` (radians) but
                // ASS writes degrees — mirror the cone-angle
                // convention used for stli lights.
                let frustum_falloff = mi.read_real("frustum falloff angle").unwrap_or(0.0).to_degrees();
                let frustum_cutoff = mi.read_real("frustum cutoffoff angle")
                    .or_else(|| mi.read_real("frustum cutoff angle"))
                    .unwrap_or(0.0).to_degrees();
                self.materials[i].bm_strings.push(format!(
                    "BM_LIGHTING_BASIC {:.10} {:.10} {:.10} {:.10} {:.10} 0 {:.10}",
                    power, color.red, color.green, color.blue, quality, focus,
                ));
                self.materials[i].bm_strings.push(format!(
                    "BM_LIGHTING_ATTEN {} {:.10} {:.10}",
                    if attenuation_enabled { 1 } else { 0 },
                    atten_falloff * SCALE, atten_cutoff * SCALE,
                ));
                self.materials[i].bm_strings.push(format!(
                    "BM_LIGHTING_FRUS {:.10} {:.10} {:.10}",
                    frustum_blend, frustum_falloff, frustum_cutoff,
                ));
            }
        }

        let defs = root.field_path("generic light definitions").and_then(|f| f.as_block());
        let insts = root.field_path("generic light instances").and_then(|f| f.as_block());
        let (defs, insts) = match (defs, insts) {
            (Some(d), Some(i)) => (d, i),
            _ => return Ok(()),  // No light blocks — silent skip
        };

        // Definition_index → object_index in self.objects[].
        let mut def_object_index: Vec<Option<i32>> = vec![None; defs.len()];
        // `di` addresses the definition block and its object index in step.
        #[allow(clippy::needless_range_loop)]
        for di in 0..defs.len() {
            let d = defs.element(di).unwrap();
            let kind = match d.read_enum_option("type").as_deref() {
                Some("spot") => AssLightKind::SpotLgt,
                Some("directional") => AssLightKind::DirectLgt,
                Some("ambient") => AssLightKind::AmbientLgt,
                _ => AssLightKind::OmniLgt,
            };
            let color = d.read_rgb("color");
            let intensity = d.read_real("intensity").unwrap_or(0.0);
            // Tag stores cone angles in radians; ASS writes degrees.
            let hotspot_size = d.read_real("hotspot size").unwrap_or(0.0).to_degrees();
            let hotspot_falloff = d.read_real("hotspot falloff size").unwrap_or(0.0).to_degrees();
            let use_near = crate::animation::flag_set(&d, "flags", "use near attenuation");
            let use_far = crate::animation::flag_set(&d, "flags", "use far attenuation");
            let near = d.read_real_bounds("near attenuation bounds");
            let far = d.read_real_bounds("far attenuation bounds");
            // The ASS line carries the shape as 0 (rectangle) or 1 (circle);
            // a light with no shape field is a circle.
            let shape = match d.read_enum_option("shape").as_deref() {
                Some("rectangle") => 0,
                _ => 1,
            };
            let aspect = d.read_real("aspect").unwrap_or(1.0);

            let light = AssLight {
                kind, color, intensity,
                hotspot_size, hotspot_falloff,
                use_near_attenuation: use_near,
                near_atten_min: near.lower * SCALE,
                near_atten_max: near.upper * SCALE,
                use_far_attenuation: use_far,
                far_atten_min: far.lower * SCALE,
                far_atten_max: far.upper * SCALE,
                shape, aspect,
            };
            def_object_index[di] = Some(self.objects.len() as i32);
            self.objects.push(AssObject {
                xref_filepath: String::new(),
                xref_objectname: String::new(),
                payload: AssObjectPayload::GenericLight(light),
            });
        }

        // Per-instance INSTANCE records. Build the rotation from
        // (forward, left=cross(up, forward), up) — Halo stli only
        // stores forward+up; left is derived. Forward and up are
        // unit vectors, so cross is also unit (assuming orthonormal).
        for ii in 0..insts.len() {
            let inst = insts.element(ii).unwrap();
            let def_idx = inst.read_int_any("definition index").unwrap_or(-1);
            if def_idx < 0 || (def_idx as usize) >= def_object_index.len() { continue; }
            let Some(object_index) = def_object_index[def_idx as usize] else { continue; };
            // Schema: origin is `real_point_3d`, forward/up are `real_vector_3d`.
            let origin = inst.read_point3d("origin");
            let forward = inst.read_vec3("forward");
            let up = inst.read_vec3("up");
            let left = up.cross(forward);
            let rot = RealQuaternion::from_basis_columns(forward, left, up);
            self.instances.push(AssInstance {
                object_index,
                name: format!("light_{ii}"),
                unique_id: self.instances.len() as i32,
                parent_id: 0, // Scene Root
                inheritance_flag: 0,
                local_rotation: rot,
                local_translation: origin * SCALE,
                local_scale: 1.0,
                pivot_rotation: RealQuaternion::IDENTITY,
                pivot_translation: RealPoint3d::ZERO,
                pivot_scale: 1.0,
                bone_groups: Vec::new(),
            });
        }
        Ok(())
    }
}

//================================================================================
// Walkers
//================================================================================

/// The sbsp's `materials`, each named as `shaders` would write its
/// `render method` (a material with none, or a reference without a group,
/// keeps its own name or `default`).
fn read_materials(
    root: &TagStruct<'_>,
    shaders: &dyn crate::shader_collections::ShaderResolver,
) -> Result<Vec<AssMaterial>, AssError> {
    let block = root.field_path("materials").and_then(|f| f.as_block())
        .ok_or(AssError::MissingField("materials"))?;
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let m = block.element(i).unwrap();
        let shader_name = match m.read_tag_ref_with_group("render method") {
            Some((group_tag, path)) if !path.is_empty() => {
                shaders.ass_name(&crate::shader_collections::ShaderTag { group_tag, path })
            }
            other => crate::geometry::shader_basename(&other.map(|(_, path)| path).unwrap_or_default()),
        };
        // Walk per-material properties[] — the `lightmap resolution` type carries the
        // lightmap resolution (the only one we map for now;
        // photon_fidelity etc don't have explicit tag fields and
        // default to the artist convention `1` + all zeros).
        let mut lightmap_res: f32 = 1.0;
        if let Some(props) = m.field("properties").and_then(|f| f.as_block()) {
            for p in 0..props.len() {
                let prop = props.element(p).unwrap();
                if prop.read_enum_option("type").as_deref() == Some("lightmap resolution")
                    && let Some(v) = prop.read_real("real-value") {
                        lightmap_res = v;
                    }
            }
        }
        out.push(AssMaterial {
            name: shader_name,
            material_name: String::new(),
            bm_strings: vec![
                "BM_FLAGS 0000000000000000000000".to_owned(),
                format_bm_lmres(lightmap_res),
            ],
        });
    }
    Ok(out)
}

/// Build the BM_LMRES line for a material. Format (v4+, 11 numbers):
/// `BM_LMRES <res> <photon_fidelity> <2sided_tint(3)> <override(1)> <additive(3)> <gel(1)> <ignore_default_res(1)>`
/// The tag only carries resolution; everything else gets the
/// artist-default values that match shipped sources (photon_fidelity=1,
/// all other parameters zero).
fn format_bm_lmres(res: f32) -> String {
    format!(
        "BM_LMRES {:.10} 1 0.0000000000 0.0000000000 0.0000000000 0 0.0000000000 0.0000000000 0.0000000000 0 0",
        res,
    )
}

/// `sbsp_materials` is how many of `materials` are the sbsp's own. A part
/// whose `render method index` is NONE or past them gets the `default`
/// material, as the render_model path does: unchecked, it landed on the
/// `+portal`, `+weather` or `@collision_only` marker appended after them
/// and re-imported as that geometry.
fn build_cluster_object(
    mesh: &TagStruct<'_>,
    mesh_pmt: &TagStruct<'_>,
    bounds: &CompressionBounds,
    materials: &mut Vec<AssMaterial>,
    sbsp_materials: usize,
) -> Result<AssObject, AssError> {
    let raw_v = mesh_pmt.field("raw vertices").and_then(|f| f.as_block());
    let parts = mesh.field("parts").and_then(|f| f.as_block());
    let subparts = mesh.field("subparts").and_then(|f| f.as_block());
    let (raw_v, parts) = match (raw_v, parts) {
        (Some(v), Some(p)) => (v, p),
        _ => return Ok(empty_mesh()),
    };

    // Try u16 `raw indices` first; fall back to u32 `raw indices32` for
    // meshes with >65k unique vertices (same pattern as JMS path).
    let Some(indices) = read_mesh_indices(mesh_pmt) else { return Ok(empty_mesh()) };

    // H3 sbsp meshes are ALWAYS triangle lists — the schema's
    // `index buffer type` enum labels some meshes as "triangle strip"
    // (value 5), but probing of Guardian confirms list interpretation
    // scores 1.000 face-normal correlation while strip scores ~0.50
    // (random). We ignore the field and hardcode list mode for sbsp;
    // render_model still uses strips and lives in the JMS path
    // unaffected.

    // Walk subparts inside each part for index ranges. Each part
    // owns a contiguous (subpart_start, subpart_count) slice of the
    // subparts block; each subpart has its own (index_start,
    // index_count) and inherits the parent part's material. Empty
    // subparts (index_count == 0) drop out — preserves LOD grouping
    // without emitting zero-tri drawables. Plugin reference:
    // _mesh_decoder.py::_collect_parts.
    let mut tri_pool: Vec<(i32, u32, u32, u32)> = Vec::new();
    for pi in 0..parts.len() {
        let part = parts.element(pi).unwrap();
        let named = part.read_int_any("render method index").unwrap_or(0);
        let material_index = match usize::try_from(named) {
            Ok(i) if i < sbsp_materials => i as i32,
            _ => ensure_special_material(materials, "default") as i32,
        };
        // H3 and ODST declare these `short_integer`, so past 32,767 they
        // read back negative; unwrapped, as the index starts are.
        let sub_start = index_count(part.read_int_any("subpart start").unwrap_or(0));
        let sub_count = index_count(part.read_int_any("subpart count").unwrap_or(0));
        // Read the part's own (start, count) too as a fallback when
        // subparts isn't present or is empty for this part.
        let part_start_i = part.read_int_any("index start").unwrap_or(0);
        let part_count_i = part.read_int_any("index count").unwrap_or(0);

        let mut emit_range = |start_i: i128, count_i: i128| {
            // H3: short_integer (i16, may wrap negative); H4:
            // long_integer (i32, no wrap < 2^31). A negative count is the
            // same wrap, not an empty part.
            let Some(slice) = index_range(&indices, start_i, count_i) else { return };
            for chunk in slice.as_chunks::<3>().0.iter() {
                tri_pool.push((material_index, chunk[0], chunk[1], chunk[2]));
            }
        };

        if let Some(sps) = subparts.as_ref()
            && sub_count > 0 {
                for si in sub_start..sub_start.saturating_add(sub_count) {
                    let Some(sp) = sps.element(si) else { break };
                    let s = sp.read_int_any("index start").unwrap_or(0);
                    let c = sp.read_int_any("index count").unwrap_or(0);
                    emit_range(s, c);
                }
                continue;
            }
        // No subparts → fall back to the part's own range.
        emit_range(part_start_i, part_count_i);
    }

    // ASS triangles reference vertices by index, so we share them
    // across the whole cluster mesh (unlike JMS where every triangle
    // owns its own three vertex copies). Walk the unique vertex
    // indices, build a remap table, then translate triangles.
    //
    // The vertices a triangle uses go out in the mesh's own order, not in
    // the order the parts first use them: the importer keeps an object's
    // vertex order, and regroups triangles into one part per material, so
    // first-use order would move vertices whenever the trip changes the
    // parts (two sbsp materials on one shader merge into one), and the
    // same mesh would come back numbered differently.
    let mut vertex_remap: HashMap<u32, u32> = HashMap::new();
    let mut vertices: Vec<AssVertex> = Vec::new();
    let mut used: Vec<u32> = tri_pool
        .iter()
        .map(|&(_, a, b, c)| [a, b, c])
        .filter(|corners| corners.iter().all(|&i| (i as usize) < raw_v.len()))
        .flatten()
        .collect();
    used.sort_unstable();
    used.dedup();
    for i in used {
        let Some(element) = raw_v.element(i as usize) else { continue };
        vertex_remap.insert(i, vertices.len() as u32);
        vertices.push(read_vertex(&element, bounds));
    }
    let mut triangles: Vec<AssTriangle> = Vec::with_capacity(tri_pool.len());
    for (mat, a, b, c) in tri_pool {
        if let Some(v) = remap_triangle(&mut vertex_remap, &mut vertices, &raw_v, [a, b, c], bounds) {
            triangles.push(AssTriangle { material: mat, v });
        }
    }

    Ok(AssObject {
        xref_filepath: String::new(),
        xref_objectname: String::new(),
        payload: AssObjectPayload::Mesh { vertices, triangles },
    })
}

/// A triangle's three source corners as indices into `out`, adding each
/// vertex the first time it is seen. `None` when any corner is past the raw
/// vertices: a restart that survived as an index, or a corrupt one. The
/// triangle is dropped then, as the JMS path drops it, rather than given a
/// made-up vertex at the origin that draws as a spike.
fn remap_triangle(
    map: &mut HashMap<u32, u32>,
    out: &mut Vec<AssVertex>,
    raw_v: &crate::tag_files::tag_groups::TagBlock<'_>,
    corners: [u32; 3],
    bounds: &CompressionBounds,
) -> Option<[u32; 3]> {
    if corners.iter().any(|&c| c as usize >= raw_v.len()) {
        return None;
    }
    let mut v = [0u32; 3];
    for (slot, &src_idx) in v.iter_mut().zip(&corners) {
        *slot = match map.get(&src_idx) {
            Some(&existing) => existing,
            None => {
                let new_idx = out.len() as u32;
                out.push(read_vertex(&raw_v.element(src_idx as usize)?, bounds));
                map.insert(src_idx, new_idx);
                new_idx
            }
        };
    }
    Some(v)
}

fn read_vertex(v: &TagStruct<'_>, bounds: &CompressionBounds) -> AssVertex {
    let raw_pos = v.read_point3d("position");
    let position = bounds.decompress_position(raw_pos) * SCALE;
    // The "normal" schema field is `real_point_3d` despite being a
    // direction.
    let normal = v.read_point3d("normal").as_vector();
    let raw_uv = v.read_point2d("texcoord");
    let uv = bounds.decompress_texcoord(raw_uv);
    AssVertex {
        position,
        normal,
        color: RealRgbColor::default(),
        node_set: Vec::new(),
        // V-flip + zero w (v5+ convention).
        uvs: vec![RealPoint3d { x: uv.x, y: 1.0 - uv.y, z: 0.0 }],
    }
}

fn empty_mesh() -> AssObject { AssObject::empty_mesh() }

/// Read Halo 2 `materials` (global_geometry_material_block) into ASS
/// materials. H2 stores the shader as a `shader` tag_reference (H3
/// uses `render method`). ASS v2 doesn't emit the per-material lighting
/// strings (`>= 4` only), so `bm_strings` is left empty.
fn read_materials_h2(root: &TagStruct<'_>) -> Result<Vec<AssMaterial>, AssError> {
    let block = root.field_path("materials").and_then(|f| f.as_block())
        .ok_or(AssError::MissingField("materials"))?;
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let m = block.element(i).unwrap();
        let path = m.read_tag_ref_path("shader")
            .or_else(|| m.read_tag_ref_path("old shader"))
            .unwrap_or_default();
        let name = crate::geometry::shader_basename(&path);
        out.push(AssMaterial { name, material_name: String::new(), bm_strings: Vec::new() });
    }
    Ok(out)
}

/// Build an ASS MESH object from a Halo 2 geometry `section` struct
/// (`parts` + `raw vertices` + u16 `strip indices` with 0xFFFF restart,
/// the same layout the H2 render_model path decodes). Triangle material
/// is the part's `material` index into the global materials list (= the
/// ASS materials list, in order); clamped into range. Vertices are
/// static world geometry — no node binding emitted.
fn build_h2_section_object(section: &TagStruct<'_>, materials_count: usize) -> AssObject {
    let (raw_v, strip, parts) = match (
        section.field("raw vertices").and_then(|f| f.as_block()),
        section.field("strip indices").and_then(|f| f.as_block()),
        section.field("parts").and_then(|f| f.as_block()),
    ) {
        (Some(v), Some(s), Some(p)) => (v, s, p),
        _ => return empty_mesh(),
    };
    // Unlike the H2 render_model (strips unless a part sets `override
    // triangle list`, see `geometry::h2_part_triangles`), H2 sbsp
    // cluster/IGD geometry is always stored as triangle LISTS — the
    // `strip indices` block carries no 0xFFFF restarts and every part's
    // `strip length` is a multiple of 3; halo2_mcc never draws structure
    // as strips. (Same as H3 sbsp, whose meshes are also lists despite the
    // "strip" field name.) So read each part's range as index triples.
    let strip_idx: Vec<u32> = (0..strip.len())
        .filter_map(|k| strip.element(k))
        // `index` is a `short_integer`: vertex 32,768 and up reads back
        // negative and is masked back to its sixteen bits.
        .map(|e| e.read_int_any("index").unwrap_or(0) as u16 as u32)
        .collect();
    let mut verts: Vec<AssVertex> = Vec::new();
    let mut tris: Vec<AssTriangle> = Vec::new();
    // Each raw vertex becomes one ASS vertex however many triangles use it,
    // as the Halo 3 path shares them through `remap_vertex`: a corner per
    // triangle made about six times the rows a closed mesh needs, in the
    // file and in its content key.
    let mut shared: crate::fast_hash::IntMap<u32, u32> = Default::default();
    for pi in 0..parts.len() {
        let part = parts.element(pi).unwrap();
        let mut material_index = part.read_int_any("material").unwrap_or(0) as i32;
        if material_index < 0 || (material_index as usize) >= materials_count {
            material_index = 0;
        }
        // Both `short_integer`; past 32,767 they wrap negative.
        let start = index_start(part.read_int_any("strip start index").unwrap_or(0));
        let len = index_count(part.read_int_any("strip length").unwrap_or(0));
        if start >= strip_idx.len() { continue; }
        let end = start.saturating_add(len).min(strip_idx.len());
        'triangle: for tri in strip_idx[start..end].as_chunks::<3>().0.iter() {
            // A triangle naming a vertex the section lacks is dropped whole,
            // before any of its corners is added.
            if tri.iter().any(|&vi| vi as usize >= raw_v.len()) {
                continue;
            }
            let mut corners = [0u32; 3];
            for (corner, &vi) in corners.iter_mut().zip(tri) {
                *corner = match shared.get(&vi) {
                    Some(&at) => at,
                    None => {
                        let Some(v) = raw_v.element(vi as usize) else { continue 'triangle };
                        let jv = crate::jms::read_h2_vertex(&v);
                        let uv = jv.uvs.first().copied().unwrap_or(crate::math::RealPoint2d::ZERO);
                        let at = verts.len() as u32;
                        verts.push(AssVertex {
                            position: jv.position,
                            normal: jv.normal,
                            color: RealRgbColor::default(),
                            node_set: Vec::new(),
                            uvs: vec![RealPoint3d { x: uv.x, y: uv.y, z: 0.0 }],
                        });
                        shared.insert(vi, at);
                        at
                    }
                };
            }
            tris.push(AssTriangle { material: material_index, v: corners });
        }
    }
    AssObject {
        xref_filepath: String::new(),
        xref_objectname: String::new(),
        payload: AssObjectPayload::Mesh { vertices: verts, triangles: tris },
    }
}

/// Weather polyhedra → `+weather`-named MESHes. Each polyhedron is a convex
/// region bounded by planes (`ax+by+cz+d=0`, normal outward, "inside" is
/// `n·p + d <= 0`); its vertices come back through triple-plane intersection,
/// filtered to those inside every other plane, then fan-triangulated per
/// face. One MESH per polyhedron so Tool.exe re-extracts it on recompile.
/// Rare: in the H3 MP corpus only s3d_lockout has any. The `+weather`
/// material is added whether or not there are any.
fn push_weather_polyhedra(
    root: &TagStruct<'_>,
    materials: &mut Vec<AssMaterial>,
    objects: &mut Vec<AssObject>,
    instances: &mut Vec<AssInstance>,
) {
    let weather_mat_idx = ensure_special_material(materials, "+weather") as i32;
    let Some(wp_block) = root.field_path("weather polyhedra").and_then(|f| f.as_block()) else {
        return;
    };
    for wi in 0..wp_block.len() {
        let wp = wp_block.element(wi).unwrap();
        let planes_block = match wp.field("planes").and_then(|f| f.as_block()) { Some(b) => b, None => continue };
        let planes: Vec<RealPlane3d> = (0..planes_block.len())
            .map(|pi| planes_block.element(pi).unwrap().read_plane3d("plane"))
            .collect();
        if planes.len() < 4 { continue; }
        let (verts, tris) = polyhedron_from_planes(&planes, weather_mat_idx);
        if verts.is_empty() { continue; }
        let object_index = objects.len() as i32;
        objects.push(AssObject {
            xref_filepath: String::new(),
            xref_objectname: String::new(),
            payload: AssObjectPayload::Mesh { vertices: verts, triangles: tris },
        });
        instances.push(AssInstance {
            object_index,
            name: format!("+weather_{wi}"),
            unique_id: instances.len() as i32,
            parent_id: 0,
            ..Default::default()
        });
    }
}

/// The sbsp's markers, each a SPHERE primitive OBJECT (the H3 source
/// convention: construct emits `'frame construct'` as a SPHERE marker) plus
/// one INSTANCE carrying the name and transform. Marker OBJECTs have no
/// material and a 10cm radius; Tool.exe re-extracts INSTANCEs of named
/// SPHEREs into `markers` on recompile.
///
/// Halo 2, Halo 3 and ODST give a marker an inline-string `name`. Reach and
/// Halo 4 have no name: a marker is a `marker type` and a `marker parameter`
/// string, and the parameter is what names it here. How the type would be
/// spelled in an instance name for those tools' structure import has not been
/// read from either tool, so the type is not carried. A marker with neither
/// is `marker_<index>`.
fn push_markers(root: &TagStruct<'_>, objects: &mut Vec<AssObject>, instances: &mut Vec<AssInstance>) {
    let Some(markers_block) = root.field_path("markers").and_then(|f| f.as_block()) else {
        return;
    };
    for mi in 0..markers_block.len() {
        let m = markers_block.element(mi).unwrap();
        let name = m
            .read_string("name")
            .or_else(|| m.read_string_id("name"))
            .or_else(|| m.read_string("marker parameter"))
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| format!("marker_{mi}"));
        let object_index = objects.len() as i32;
        objects.push(AssObject {
            xref_filepath: String::new(),
            xref_objectname: String::new(),
            payload: AssObjectPayload::Sphere { material: -1, radius: 10.0 },
        });
        instances.push(placed_instance(object_index, name, instances.len(), m.read_quat("rotation"), m.read_point3d("position"), 1.0));
    }
}

/// Environment objects — sbsp-level scenery placements, one per
/// `environment objects[i]` pointing into `environment object palette[]` — as
/// an XREF OBJECT per palette entry (no geometry, just the scenery tag to
/// re-resolve on recompile) and an INSTANCE per placement.
///
/// The fields are named the same from Halo 2 through Reach: the palette's
/// `definition`, the placement's `translation`, `palette_index` and `scale`
/// (absent in Halo 2, so 1). The older spellings are read as a fallback.
fn push_environment_objects(root: &TagStruct<'_>, objects: &mut Vec<AssObject>, instances: &mut Vec<AssInstance>) {
    let env_objects = root.field_path("environment objects").and_then(|f| f.as_block());
    let env_palette = root.field_path("environment object palette").and_then(|f| f.as_block());
    let (Some(eo), Some(ep)) = (env_objects, env_palette) else { return };
    let mut palette_object_index: Vec<Option<i32>> = vec![None; ep.len()];
    // `pi` addresses the palette block and its object index in step.
    #[allow(clippy::needless_range_loop)]
    for pi in 0..ep.len() {
        let pal = ep.element(pi).unwrap();
        let xref = pal.read_tag_ref_path("definition")
            .or_else(|| pal.read_tag_ref_path("object"))
            .unwrap_or_default();
        if xref.is_empty() { continue; }
        let xref_name = crate::geometry::tag_path_basename(&xref).unwrap_or("env_object").to_owned();
        palette_object_index[pi] = Some(objects.len() as i32);
        objects.push(AssObject {
            xref_filepath: xref,
            xref_objectname: xref_name,
            payload: AssObjectPayload::Mesh { vertices: Vec::new(), triangles: Vec::new() },
        });
    }
    for ei in 0..eo.len() {
        let placement = eo.element(ei).unwrap();
        let pi = placement.read_int_any("palette_index")
            .or_else(|| placement.read_int_any("palette index")).unwrap_or(-1);
        if pi < 0 || (pi as usize) >= palette_object_index.len() { continue; }
        let Some(object_index) = palette_object_index[pi as usize] else { continue; };
        let position = if placement.field("translation").is_some() {
            placement.read_point3d("translation")
        } else {
            placement.read_point3d("position")
        };
        let scale = placement.read_real("scale").unwrap_or(1.0);
        let name = placement.read_string_id("name").or_else(|| placement.read_string("name"))
            .unwrap_or_else(|| format!("env_object_{ei}"));
        instances.push(placed_instance(object_index, name, instances.len(), placement.read_quat("rotation"), position, scale));
    }
}

/// An INSTANCE of `object_index` at a tag-space position (scaled to ASS
/// centimetres), with no pivot and no bones.
fn placed_instance(
    object_index: i32,
    name: String,
    unique_id: usize,
    rotation: RealQuaternion,
    position: RealPoint3d,
    scale: f32,
) -> AssInstance {
    AssInstance {
        object_index,
        name,
        unique_id: unique_id as i32,
        parent_id: 0,
        inheritance_flag: 0,
        local_rotation: rotation,
        local_translation: position * SCALE,
        local_scale: scale,
        pivot_rotation: RealQuaternion::IDENTITY,
        pivot_translation: RealPoint3d::ZERO,
        pivot_scale: 1.0,
        bone_groups: Vec::new(),
    }
}

/// Reconstruct a convex polyhedron's mesh from its bounding planes
/// (each plane: `[i, j, k, d]` with `n·p = d`, the inside at
/// `n·p − d <= 0`: the engine's `plane3d_distance_to_point`, which every
/// one of s3d_lockout's 60 weather planes satisfies at its polyhedron's
/// centre, where `n·p + d <= 0` holds on only 26). Computes triple-plane intersections, filters
/// to those inside ALL planes (within an epsilon), then per face
/// gathers on-plane vertices, sorts radially around the face centroid,
/// and fan-triangulates. Vertices come out in centimeters.
fn polyhedron_from_planes(planes: &[RealPlane3d], material_index: i32) -> (Vec<AssVertex>, Vec<AssTriangle>) {
    let n = planes.len();
    if n < 4 { return (Vec::new(), Vec::new()); }

    // 1. Triple-plane intersections. `RealPlane3d::triple_intersection`
    // already honors the engine's `n·p = d` convention.
    let mut candidates: Vec<RealPoint3d> = Vec::new();
    let eps = 1e-3_f32;
    for i in 0..n {
        for j in (i + 1)..n {
            for k in (j + 1)..n {
                if let Some(p) = RealPlane3d::triple_intersection(planes[i], planes[j], planes[k]) {
                    // Filter: inside the region within epsilon
                    // (`n·p − d <= 0` for every plane).
                    let mut inside = true;
                    for plane in planes {
                        let d = plane.normal().dot(p.as_vector()) - plane.d;
                        if d > eps { inside = false; break; }
                    }
                    if inside { candidates.push(p); }
                }
            }
        }
    }
    if candidates.len() < 4 { return (Vec::new(), Vec::new()); }

    // Dedup vertices that are within epsilon of an existing one,
    // preserving insertion order so face triangulation stays stable.
    let mut unique: Vec<RealPoint3d> = Vec::new();
    let dedup_eps_sq = (eps * 10.0).powi(2);
    for c in &candidates {
        let mut dup = false;
        for u in &unique {
            if c.distance_squared_to(*u) < dedup_eps_sq { dup = true; break; }
        }
        if !dup { unique.push(*c); }
    }

    // Build vertex list (× SCALE for cm).
    let vertices: Vec<AssVertex> = unique.iter().map(|p| AssVertex {
        position: *p * SCALE,
        normal: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
        color: RealRgbColor::default(),
        node_set: Vec::new(),
        uvs: vec![RealPoint3d::ZERO],
    }).collect();

    // 2. Per face, gather vertices that lie on this plane (within
    // a slightly looser epsilon since the dedup step may have
    // shifted positions). Sort radially around the centroid using
    // an in-plane basis. Fan-triangulate.
    let mut tris: Vec<AssTriangle> = Vec::new();
    let face_eps = eps * 100.0;
    for plane in planes {
        let normal = plane.normal();
        let mut on_plane: Vec<u32> = Vec::new();
        for (vi, p) in unique.iter().enumerate() {
            let d = (normal.dot(p.as_vector()) - plane.d).abs();
            if d < face_eps { on_plane.push(vi as u32); }
        }
        if on_plane.len() < 3 { continue; }
        // Centroid + in-plane basis.
        let mut centroid = RealPoint3d::ZERO;
        for &vi in &on_plane {
            let p = unique[vi as usize];
            centroid = RealPoint3d {
                x: centroid.x + p.x,
                y: centroid.y + p.y,
                z: centroid.z + p.z,
            };
        }
        let inv = 1.0 / on_plane.len() as f32;
        centroid = centroid * inv;
        // Pick any reference axis perpendicular to normal.
        let perp_seed = if normal.i.abs() < 0.9 {
            RealVector3d { i: 1.0, j: 0.0, k: 0.0 }
        } else {
            RealVector3d { i: 0.0, j: 1.0, k: 0.0 }
        };
        let u_axis = normal.cross(perp_seed).normalized();
        let v_axis = normal.cross(u_axis).normalized();
        // Sort by angle.
        let mut with_angle: Vec<(f32, u32)> = on_plane.iter().map(|&vi| {
            let offset = unique[vi as usize] - centroid;
            let u = u_axis.dot(offset);
            let v = v_axis.dot(offset);
            (v.atan2(u), vi)
        }).collect();
        with_angle.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let sorted: Vec<u32> = with_angle.into_iter().map(|(_, vi)| vi).collect();
        // Fan from first vertex.
        for k in 1..sorted.len() - 1 {
            tris.push(AssTriangle {
                material: material_index,
                v: [sorted[0], sorted[k], sorted[k + 1]],
            });
        }
    }
    (vertices, tris)
}

/// Fan-triangulate one collision-BSP struct's `surfaces` onto the end
/// of `verts` / `tris`, under `material`.
///
/// The `surfaces` + `edges` + `vertices` triple is the same shape
/// wherever Blam stores collision: the sbsp's own structure collision
/// BSP, and each `instanced geometries definitions[i]/collision info`.
/// A surface is recovered by walking its edge ring — every edge is
/// shared by two surfaces, and which side matches decides whether the
/// edge contributes its start or end vertex — then fanned into
/// triangles. Vertices are converted to ASS centimetres on the way in.
///
/// Vertices are appended rather than indexed into a shared pool, so
/// each surface owns its own ring; that matches how the structure
/// collision path has always emitted and keeps winding independent
/// per surface.
fn append_collision_surfaces(
    bsp: &TagStruct<'_>,
    material_of: &mut dyn FnMut(i32) -> i32,
    verts: &mut Vec<AssVertex>,
    tris: &mut Vec<AssTriangle>,
) {
    let (Some(surfaces), Some(edges), Some(bsp_verts)) = (
        bsp.field("surfaces").and_then(|f| f.as_block()),
        bsp.field("edges").and_then(|f| f.as_block()),
        bsp.field("vertices").and_then(|f| f.as_block()),
    ) else {
        return;
    };

    let edge_cache = crate::geometry::read_edge_rows(&edges);
    let bsp_points: Vec<RealPoint3d> = (0..bsp_verts.len())
        .map(|k| bsp_verts.element(k).unwrap().read_point3d("point") * SCALE)
        .collect();

    for si in 0..surfaces.len() {
        let surface = surfaces.element(si).unwrap();
        let first_edge = crate::geometry::index_field(&surface, "first edge");
        if first_edge < 0 {
            continue;
        }
        let polygon = crate::geometry::walk_surface_ring(si as i32, first_edge, &edge_cache);
        if polygon.len() < 3 {
            continue;
        }
        // A block index (`short_block_index`), which `index_field` does not
        // read; collision materials are few, so the signed value is the index.
        let material = material_of(
            surface.read_int_any("material").and_then(|index| i32::try_from(index).ok()).unwrap_or(-1),
        );
        let ring: Vec<RealPoint3d> = polygon
            .iter()
            .map(|&vi| bsp_points.get(vi as usize).copied().unwrap_or(RealPoint3d::ZERO))
            .collect();
        // Face normal by Newell's method: sum the edge cross-products around
        // the whole ring rather than crossing one arbitrary pair, so a
        // collinear or repeated pair of edges doesn't decide the answer.
        //
        // Derived from the ring rather than read from the surface's `plane`
        // because it is then consistent with the winding of the triangles
        // fanned below by construction. Collision planes are shared between
        // the surfaces on either side of them, so a plane's normal faces the
        // right way for only one of the two, and taking it directly would
        // light half the hull inside-out.
        let mut normal = RealVector3d { i: 0.0, j: 0.0, k: 0.0 };
        for (a, b) in ring.iter().zip(ring.iter().cycle().skip(1)).take(ring.len()) {
            normal.i += (a.y - b.y) * (a.z + b.z);
            normal.j += (a.z - b.z) * (a.x + b.x);
            normal.k += (a.x - b.x) * (a.y + b.y);
        }
        // Degenerate ring (zero area): keep the old constant rather than emit
        // a zero vector, which some importers read as "no normal" and others
        // as a black face.
        let normal = if normal.length_squared() > 0.0 {
            normal.normalized()
        } else {
            RealVector3d { i: 0.0, j: 0.0, k: 1.0 }
        };

        let base_for_fan = verts.len() as u32;
        for &pos in &ring {
            verts.push(AssVertex {
                position: pos,
                normal,
                color: RealRgbColor::default(),
                node_set: Vec::new(),
                uvs: vec![RealPoint3d::ZERO],
            });
        }
        let n = polygon.len() as u32;
        for k in 1..n - 1 {
            tris.push(AssTriangle {
                material,
                v: [base_for_fan, base_for_fan + k, base_for_fan + k + 1],
            });
        }
    }
}

/// Each `collision materials` entry's shader name as `name` reads it off
/// the entry, `None` where it names none: what a collision surface's
/// `material` index is looked up in.
fn collision_material_names(
    root: &TagStruct<'_>,
    name: impl Fn(&TagStruct<'_>) -> Option<String>,
) -> Vec<Option<String>> {
    let Some(block) = root.field_path("collision materials").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    (0..block.len()).map(|i| block.element(i).and_then(|entry| name(&entry))).collect()
}

/// The ASS material a structure collision surface goes on: `@` and its
/// collision material's shader name (`names`, by the surface's `material`
/// index), added to `materials` the first time a surface asks for it, and
/// the `@collision_only` marker for a surface whose index names no entry
/// or an entry naming no shader. `@` makes a material collision only and
/// leaves its shader name as it is (H3 tool's flag characters, see
/// `sbsp_import::MATERIAL_FLAG_CHARACTERS`), so tool builds each surface's
/// collision material from the shader it had, as it merges the material
/// with the render faces' of the same shader, rather than every surface on
/// one material whose shader it cannot find. Two entries naming the same
/// shader share one material, as tool merges them. `assigned` remembers
/// each index's answer.
fn collision_surface_material(
    names: &[Option<String>],
    surface_material: i32,
    assigned: &mut HashMap<i32, i32>,
    materials: &mut Vec<AssMaterial>,
) -> i32 {
    *assigned.entry(surface_material).or_insert_with(|| {
        let name = usize::try_from(surface_material).ok().and_then(|i| names.get(i)).and_then(Option::as_deref);
        let marker = name.map_or_else(|| "@collision_only".to_owned(), |name| format!("@{name}"));
        ensure_special_material(materials, &marker) as i32
    })
}

/// Add `object` to `objects` unless an object with the same content
/// ([`object_content_key`]) is already there, and return the index of the
/// one that is: two instanced geometry definitions whose geometry is
/// byte-identical share one OBJECT, as source ASS files do.
fn dedupe_insert(by_content: &mut HashMap<Vec<u8>, i32>, objects: &mut Vec<AssObject>, object: AssObject) -> i32 {
    *by_content.entry(object_content_key(&object)).or_insert_with(|| {
        objects.push(object);
        objects.len() as i32 - 1
    })
}

/// Each cluster portal as a `+portal`-named MESH OBJECT (the convex polygon
/// triangle-fanned, in world space scaled to ASS centimetres) and an INSTANCE
/// parented to Scene Root, so Tool.exe re-extracts them into
/// `cluster_portals[]`. A portal with fewer than three vertices is skipped.
fn push_portals(
    root: &TagStruct<'_>,
    materials: &mut Vec<AssMaterial>,
    objects: &mut Vec<AssObject>,
    instances: &mut Vec<AssInstance>,
) {
    let portal_mat_idx = ensure_special_material(materials, "+portal") as i32;
    let Some(portals) = root.field_path("cluster portals").and_then(|f| f.as_block()) else {
        return;
    };
    for pi in 0..portals.len() {
        let portal = portals.element(pi).unwrap();
        let verts_block = match portal.field("vertices").and_then(|f| f.as_block()) {
            Some(b) => b, None => continue,
        };
        if verts_block.len() < 3 { continue; }
        let mut verts: Vec<AssVertex> = Vec::with_capacity(verts_block.len());
        for vi in 0..verts_block.len() {
            let p = verts_block.element(vi).unwrap().read_point3d("point");
            verts.push(AssVertex {
                position: p * SCALE,
                normal: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
                color: RealRgbColor::default(),
                node_set: Vec::new(),
                uvs: vec![RealPoint3d::ZERO],
            });
        }
        let tris: Vec<AssTriangle> = (1..verts.len() - 1)
            .map(|k| AssTriangle { material: portal_mat_idx, v: [0, k as u32, k as u32 + 1] })
            .collect();
        let object_index = objects.len() as i32;
        objects.push(AssObject {
            xref_filepath: String::new(),
            xref_objectname: String::new(),
            payload: AssObjectPayload::Mesh { vertices: verts, triangles: tris },
        });
        instances.push(AssInstance {
            object_index,
            name: format!("+portal_{pi}"),
            unique_id: instances.len() as i32,
            parent_id: 0, // Scene Root
            ..Default::default()
        });
    }
}

/// Find or append a "special" material (used by recompile-marker
/// meshes — `+portal`, `+weather`, `@collision_only`, etc). Returns
/// the material's final index. The marker name itself goes into the
/// material's `name` slot so Tool.exe re-recognises it on import.
fn ensure_special_material(materials: &mut Vec<AssMaterial>, marker: &str) -> usize {
    if let Some(idx) = materials.iter().position(|m| m.name == marker) {
        return idx;
    }
    materials.push(AssMaterial {
        name: marker.to_owned(),
        material_name: String::new(),
        bm_strings: vec![
            "BM_FLAGS 0000000000000000000000".to_owned(),
            "BM_LMRES 1.0000000000 1 0.0000000000 0.0000000000 0.0000000000 0 0.0000000000 0.0000000000 0.0000000000 0 0".to_owned(),
        ],
    });
    materials.len() - 1
}

/// A basis and scale as a rotation and a possibly negative scale.
///
/// `from_basis_columns` assumes a proper rotation. A mirrored placement
/// is not one: its basis has negative determinant, and no quaternion
/// describes it. Since an improper basis is `-R` for a proper `R`, the
/// mirror rides along in the sign of the scale and nothing is lost.
fn rotation_and_signed_scale(
    f: RealVector3d,
    l: RealVector3d,
    u: RealVector3d,
    scale: f32,
) -> (RealQuaternion, f32) {
    let det = f.i * (l.j * u.k - l.k * u.j) - l.i * (f.j * u.k - f.k * u.j)
        + u.i * (f.j * l.k - f.k * l.j);
    if det < 0.0 {
        let neg = |v: RealVector3d| RealVector3d { i: -v.i, j: -v.j, k: -v.k };
        (RealQuaternion::from_basis_columns(neg(f), neg(l), neg(u)), -scale)
    } else {
        (RealQuaternion::from_basis_columns(f, l, u), scale)
    }
}

/// Build a content-comparison key for an AssObject's MESH payload.
/// Two definitions whose decompressed vertices+triangles are
/// byte-identical produce the same key, so we collapse them to one
/// shared OBJECT. Every vertex attribute is in the key, not only the
/// position: two definitions with the same shape but different normals,
/// UVs, colors or skinning are different objects, and collapsing them
/// would give the second one's placements the first one's mapping.
/// Non-MESH payloads return an empty key (no dedup — lights/spheres are
/// all kept distinct).
fn object_content_key(obj: &AssObject) -> Vec<u8> {
    match &obj.payload {
        AssObjectPayload::Mesh { vertices, triangles } => {
            let mut key = Vec::with_capacity(vertices.len() * 48 + triangles.len() * 16);
            fn put(key: &mut Vec<u8>, x: f32) {
                key.extend_from_slice(&x.to_le_bytes());
            }
            for v in vertices {
                for x in [v.position.x, v.position.y, v.position.z, v.normal.i, v.normal.j, v.normal.k]
                {
                    put(&mut key, x);
                }
                for x in [v.color.red, v.color.green, v.color.blue] {
                    put(&mut key, x);
                }
                // Counts first, so attribute lists of different lengths
                // cannot run together into the same bytes.
                key.extend_from_slice(&(v.node_set.len() as u32).to_le_bytes());
                for &(node, weight) in &v.node_set {
                    key.extend_from_slice(&node.to_le_bytes());
                    put(&mut key, weight);
                }
                key.extend_from_slice(&(v.uvs.len() as u32).to_le_bytes());
                for uv in &v.uvs {
                    for x in [uv.x, uv.y, uv.z] {
                        put(&mut key, x);
                    }
                }
            }
            for t in triangles {
                key.extend_from_slice(&t.material.to_le_bytes());
                key.extend_from_slice(&t.v[0].to_le_bytes());
                key.extend_from_slice(&t.v[1].to_le_bytes());
                key.extend_from_slice(&t.v[2].to_le_bytes());
            }
            key
        }
        _ => Vec::new(),
    }
}

/// One render_model node in the parent-relative form the tag stores.
/// Used by [`AssFile::from_render_model`] to emit one bone INSTANCE
/// per node, parented through the node hierarchy. Same shape as
/// [`crate::JmsNode`] but kept private here so the ass module
/// doesn't have to depend on the jms module.
#[derive(Debug, Clone)]
struct RmNode {
    name: String,
    parent: i32,
    rotation: RealQuaternion,
    translation: RealPoint3d,
}

/// The pivot of a rigid mesh's INSTANCE parented to a bone at `bone_world`.
/// Tool places a mesh at `R × parent world × local × pivot`, `R` being the
/// inverse world of the first `!`-named instance or identity when there is
/// none (H3 MCC tool.exe `sub_140112240` / `sub_1400F0050` /
/// `sub_1400F7200`). The export writes no `!` instance and Scene Root at
/// identity, so `R` is identity, the local is identity, and `bone world ×
/// pivot` is identity: tool leaves the model-space vertices where they are.
fn rigid_mesh_pivot(bone_world: &RealOrientation) -> RealOrientation {
    bone_world.inverse()
}

/// A render_model node's bone INSTANCE name: `b_<name>`, as the source
/// scenes name them. Tool's ASS importer takes the skeleton's root (its
/// "actor") from the first instance named `b`, `bone` or `frame` followed by
/// a space or `_` (H3 MCC tool.exe `sub_1400F6EE0` / `sub_1400F7130`) and
/// strips that prefix from the node name, so a bare node name gave tool no
/// skeleton to find, and the prefixed one reads back as the tag's name.
fn bone_instance_name(node: &str) -> String {
    format!("b_{node}")
}

/// The local of an instance placement's INSTANCE under the bone at
/// `bone_world`, so that tool's `parent world × local × pivot` (pivot at
/// identity, the model root at identity) is `placed`, the model-space
/// placement the tag stores. Writing `placed` as the local applied the
/// bone's bind twice.
fn placement_local(bone_world: &RealOrientation, placed: RealOrientation) -> RealOrientation {
    bone_world.inverse().multiply(placed)
}

fn read_rm_nodes_local(root: &TagStruct<'_>) -> Result<Vec<RmNode>, AssError> {
    let block = root.field_path("nodes").and_then(|f| f.as_block())
        .ok_or(AssError::MissingField("nodes"))?;
    let mut out = Vec::with_capacity(block.len());
    for i in 0..block.len() {
        let n = block.element(i).unwrap();
        let name = n.read_string_id("name").unwrap_or_default();
        let parent = n.read_block_index("parent node") as i32;
        // The node's own `default rotation` / `default translation`, in world
        // units: the caller scales the translation when it writes it.
        let rotation = n.read_quat("default rotation");
        let translation = n.read_point3d("default translation");
        out.push(RmNode { name, parent, rotation, translation });
    }
    Ok(out)
}

/// Build one MESH OBJECT for a render_model mesh, walking
/// `parts × subparts` and converting strips → lists. Mirrors
/// [`crate::JmsFile::from_render_model`]'s `build_geometry` but
/// emits ASS vertices/triangles into a single object instead of a
/// global pool.
///
/// `cell_label` is stored as each material's `material_name`, beside
/// the shader basename in its `name`: `"<perm> <region>"` for a
/// region/permutation cell, [`crate::geometry::INSTANCE_MESH_CELL`] for the
/// instance mesh.
///
/// `only_subpart` narrows the object to one subpart of the mesh. The
/// instance mesh needs it: the game draws `subparts[i]` at
/// `instance placements[i]` and nothing else there, so each placement's
/// object holds only its own piece.
fn build_render_model_object(
    mesh: &TagStruct<'_>,
    mesh_pmt: &TagStruct<'_>,
    mats_block: &crate::tag_files::tag_groups::TagBlock<'_>,
    bounds: &CompressionBounds,
    materials: &mut Vec<AssMaterial>,
    cell_label: &str,
    only_subpart: Option<usize>,
) -> Result<AssObject, AssError> {
    let raw_v = mesh_pmt.field("raw vertices").and_then(|f| f.as_block());
    let parts = mesh.field("parts").and_then(|f| f.as_block());
    let (raw_v, parts) = match (raw_v, parts) {
        (Some(v), Some(p)) => (v, p),
        _ => return Ok(empty_mesh()),
    };

    // render_model meshes are TRIANGLE STRIPS (default for H3 MCC),
    // unlike sbsp which is always lists. The schema enum is
    // `index buffer type` — value 5 = strip.
    let is_strip = mesh_is_triangle_strip(mesh, mesh_pmt);
    // u16 `raw indices` first; fall back to u32 `raw indices32` for
    // meshes with >65k unique vertices (mirror JMS path). A strip is read
    // so its 16-bit restarts split it rather than name vertex 65,535.
    let Some(indices) = read_mesh_indices_for(mesh_pmt, is_strip) else { return Ok(empty_mesh()) };

    let mut vertex_remap: HashMap<u32, u32> = HashMap::new();
    let mut vertices: Vec<AssVertex> = Vec::new();
    let mut triangles: Vec<AssTriangle> = Vec::new();

    for pi in 0..parts.len() {
        let part = parts.element(pi).unwrap();
        // A single subpart belongs to exactly one part; every other part
        // contributes nothing and must not add a material slot either.
        let sub_start = index_count(part.read_int_any("subpart start").unwrap_or(0));
        let sub_count = index_count(part.read_int_any("subpart count").unwrap_or(0));
        if let Some(only) = only_subpart
            && !(sub_start..sub_start.saturating_add(sub_count)).contains(&only)
        {
            continue;
        }
        let shader_idx = part.read_int_any("render method index").unwrap_or(0);
        let shader_name = if shader_idx >= 0 && (shader_idx as usize) < mats_block.len() {
            let m = mats_block.element(shader_idx as usize).unwrap();
            let path = m.read_tag_ref_path("render method").unwrap_or_default();
            crate::geometry::shader_basename(&path)
        } else {
            "default".to_owned()
        };

        // Material lookup / append: same dedup rule as the JMS path —
        // `(shader_name, cell_label)` cells share a material slot.
        let material_index = match materials.iter().position(|m|
            m.name == shader_name && m.material_name == cell_label
        ) {
            Some(idx) => idx as i32,
            None => {
                materials.push(AssMaterial {
                    name: shader_name,
                    material_name: cell_label.to_owned(),
                    bm_strings: Vec::new(),
                });
                (materials.len() - 1) as i32
            }
        };

        // Subparts → index ranges (LOD-grouped). Falls back to the
        // part's own (start, count) when subparts is missing or the
        // part has no subpart range.
        let part_start_i = part.read_int_any("index start").unwrap_or(0);
        let part_count_i = part.read_int_any("index count").unwrap_or(0);
        let subparts = mesh.field("subparts").and_then(|f| f.as_block());

        let emit_range = |start_i: i128, count_i: i128,
                           vertices: &mut Vec<AssVertex>,
                           triangles: &mut Vec<AssTriangle>,
                           vertex_remap: &mut HashMap<u32, u32>| {
            // H3: short_integer (i16, wraps negative); H4: long_integer.
            // The count wraps the same way, so negative is not empty.
            let Some(slice) = index_range(&indices, start_i, count_i) else { return };
            let tris: Vec<(u32, u32, u32)> = if is_strip {
                strip_to_list_u32(slice)
            } else {
                slice.as_chunks::<3>().0.iter().map(|c| (c[0], c[1], c[2])).collect()
            };
            for (a, b, c) in tris {
                if let Some(v) = remap_triangle(vertex_remap, vertices, &raw_v, [a, b, c], bounds) {
                    triangles.push(AssTriangle { material: material_index, v });
                }
            }
        };

        if let Some(sps) = subparts.as_ref()
            && sub_count > 0 {
                for si in sub_start..sub_start.saturating_add(sub_count) {
                    if only_subpart.is_some_and(|only| only != si) {
                        continue;
                    }
                    let Some(sp) = sps.element(si) else { break };
                    let s = sp.read_int_any("index start").unwrap_or(0);
                    let c = sp.read_int_any("index count").unwrap_or(0);
                    emit_range(s, c, &mut vertices, &mut triangles, &mut vertex_remap);
                }
                continue;
            }
        emit_range(part_start_i, part_count_i, &mut vertices, &mut triangles, &mut vertex_remap);
    }

    Ok(AssObject {
        xref_filepath: String::new(),
        xref_objectname: String::new(),
        payload: AssObjectPayload::Mesh { vertices, triangles },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_triangle(uv_u: f32) -> AssObject {
        let vertex = |x: f32| AssVertex {
            position: RealPoint3d { x, y: 0.0, z: 0.0 },
            normal: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            color: RealRgbColor::default(),
            node_set: Vec::new(),
            uvs: vec![RealPoint3d { x: uv_u, y: 0.0, z: 0.0 }],
        };
        AssObject {
            xref_filepath: String::new(),
            xref_objectname: String::new(),
            payload: AssObjectPayload::Mesh {
                vertices: vec![vertex(0.0), vertex(1.0), vertex(2.0)],
                triangles: vec![AssTriangle { material: 0, v: [0, 1, 2] }],
            },
        }
    }

    /// A unit cube from (1, 2, 3) to (2, 3, 4) written as the engine writes a
    /// weather polyhedron: outward normals, `n·p = d`, inside `n·p − d <= 0`.
    /// It rebuilds as the cube itself, eight corners and twelve outward-wound
    /// triangles. Under the old `n·p + d` reading every corner landed at its
    /// mirror through the origin and failed the inside test, so the
    /// polyhedron came out empty.
    #[test]
    fn a_weather_polyhedron_in_the_engines_plane_convention_rebuilds() {
        let plane = |i: f32, j: f32, k: f32, d: f32| RealPlane3d { i, j, k, d };
        let planes = [
            plane(1.0, 0.0, 0.0, 2.0),
            plane(-1.0, 0.0, 0.0, -1.0),
            plane(0.0, 1.0, 0.0, 3.0),
            plane(0.0, -1.0, 0.0, -2.0),
            plane(0.0, 0.0, 1.0, 4.0),
            plane(0.0, 0.0, -1.0, -3.0),
        ];
        let (vertices, triangles) = polyhedron_from_planes(&planes, 7);
        assert_eq!(vertices.len(), 8);
        assert_eq!(triangles.len(), 12);
        for v in &vertices {
            let w = v.position * (1.0 / SCALE);
            for (c, (lo, hi)) in [w.x, w.y, w.z].into_iter().zip([(1.0, 2.0), (2.0, 3.0), (3.0, 4.0)]) {
                assert!((c - lo).abs() < 1e-4 || (c - hi).abs() < 1e-4, "corner {w:?} is not the cube's");
            }
        }
        let centre = RealPoint3d { x: 1.5, y: 2.5, z: 3.5 } * SCALE;
        for t in &triangles {
            assert_eq!(t.material, 7);
            let [a, b, c] = t.v.map(|i| vertices[i as usize].position);
            let outward = (b - a).cross(c - a).dot(a - centre);
            assert!(outward > 0.0, "triangle {t:?} winds inward");
        }
    }

    /// Two definitions with the same positions and triangles but different
    /// texture mapping are two objects, not one.
    #[test]
    fn meshes_that_differ_only_in_uvs_do_not_share_a_content_key() {
        assert_eq!(object_content_key(&one_triangle(0.25)), object_content_key(&one_triangle(0.25)));
        assert_ne!(object_content_key(&one_triangle(0.25)), object_content_key(&one_triangle(0.75)));
    }

    /// A Halo 2 structure section writes each raw vertex once, shared by
    /// every triangle that uses it.
    #[test]
    fn a_halo2_section_shares_a_vertex_between_the_triangles_that_use_it() {
        use crate::tag_files::tag_fields::TagFieldData;
        let mut tag = crate::tag_files::single_tag_file::TagFile::new(crate::test_kits::definition("halo2_mcc/scenario_structure_bsp.json")).unwrap();
        {
            let mut root = tag.root_mut();
            let mut clusters = root.field_mut("clusters").unwrap();
            let mut clusters = clusters.as_block_mut().unwrap();
            let c = clusters.add_element();
            let mut cluster = clusters.element_mut(c).unwrap();
            let mut data = cluster.field_mut("cluster data").unwrap();
            let mut data = data.as_block_mut().unwrap();
            let d = data.add_element();
            let mut element = data.element_mut(d).unwrap();
            let mut section = element.field_mut("section").unwrap();
            let mut section = section.as_struct_mut().unwrap();
            {
                let mut raw = section.field_mut("raw vertices").unwrap();
                let mut raw = raw.as_block_mut().unwrap();
                for x in [0.0f32, 1.0, 2.0, 3.0] {
                    let v = raw.add_element();
                    let position = TagFieldData::RealPoint3d(RealPoint3d { x, y: 0.0, z: 0.0 });
                    raw.element_mut(v).unwrap().field_mut("position").unwrap().set(position).unwrap();
                }
            }
            {
                let mut strip = section.field_mut("strip indices").unwrap();
                let mut strip = strip.as_block_mut().unwrap();
                for index in [0i16, 1, 2, 0, 2, 3] {
                    let k = strip.add_element();
                    strip.element_mut(k).unwrap().field_mut("index").unwrap().set(TagFieldData::ShortInteger(index)).unwrap();
                }
            }
            let mut parts = section.field_mut("parts").unwrap();
            let mut parts = parts.as_block_mut().unwrap();
            let p = parts.add_element();
            let mut part = parts.element_mut(p).unwrap();
            part.field_mut("strip start index").unwrap().set(TagFieldData::ShortInteger(0)).unwrap();
            part.field_mut("strip length").unwrap().set(TagFieldData::ShortInteger(6)).unwrap();
        }
        let root = tag.root();
        let section = root
            .field_path("clusters[0]/cluster data[0]/section")
            .and_then(|f| f.as_struct())
            .unwrap();
        let AssObjectPayload::Mesh { vertices, triangles } = build_h2_section_object(&section, 1).payload else {
            panic!("a section builds a mesh");
        };
        assert_eq!(vertices.len(), 4);
        let corners: Vec<[u32; 3]> = triangles.iter().map(|t| t.v).collect();
        assert_eq!(corners, vec![[0, 1, 2], [0, 2, 3]]);
    }

    /// A Reach structure marker has no name field; its parameter names it
    /// rather than the marker coming out as `marker_<index>`.
    #[test]
    fn a_reach_structure_marker_is_named_by_its_parameter() {
        use crate::tag_files::tag_fields::TagFieldData;
        let mut tag = crate::tag_files::single_tag_file::TagFile::new(crate::test_kits::definition("haloreach_mcc/scenario_structure_bsp.json")).unwrap();
        {
            let mut root = tag.root_mut();
            let mut markers = root.field_mut("markers").unwrap();
            let mut markers = markers.as_block_mut().unwrap();
            for parameter in ["leaf_spawner", ""] {
                let m = markers.add_element();
                markers.element_mut(m).unwrap().field_mut("marker parameter").unwrap().set(TagFieldData::String(parameter.into())).unwrap();
            }
        }
        let (mut objects, mut instances) = (Vec::new(), Vec::new());
        push_markers(&tag.root(), &mut objects, &mut instances);
        let names: Vec<&str> = instances.iter().map(|i| i.name.as_str()).collect();
        assert_eq!(names, vec!["leaf_spawner", "marker_1"]);
    }

    /// A two-bone render model whose one rigid mesh hangs off the second
    /// bone, which sits 1 unit along X and turned 90 degrees about Z.
    fn rigid_on_a_turned_bone() -> TagFile {
        use crate::jms::{JmsFile, JmsMaterial, JmsNode, JmsTriangle, JmsVertex};
        use crate::math::RealPoint2d;
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let turned = RealQuaternion { i: 0.0, j: 0.0, k: half, w: half };
        let vertex = |x: f32, y: f32| JmsVertex {
            position: RealPoint3d { x, y, z: 0.0 },
            normal: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            tangent: None,
            binormal: None,
            node_sets: vec![(1, 1.0)],
            uvs: vec![RealPoint2d { x: x / 100.0, y: y / 100.0 }],
            color: None,
        };
        let jms = JmsFile {
            nodes: vec![
                JmsNode { name: "root".into(), parent: -1, rotation: RealQuaternion::IDENTITY, translation: RealPoint3d::ZERO },
                JmsNode { name: "arm".into(), parent: 0, rotation: turned, translation: RealPoint3d { x: 100.0, y: 0.0, z: 0.0 } },
            ],
            materials: vec![JmsMaterial { name: "metal".into(), material_name: "(1) base body".into() }],
            vertices: vec![vertex(100.0, 0.0), vertex(110.0, 0.0), vertex(100.0, 10.0)],
            triangles: vec![JmsTriangle { material: 0, v: [0, 1, 2], region: 0 }],
            ..Default::default()
        };
        let opts = crate::render_import::RenderOptions { prt_samples: None, ..Default::default() };
        let schema = crate::test_kits::definition("halo3_mcc/render_model.json");
        crate::render_import::render_model_from_jms(&jms, &schema, &opts).expect("imports").0
    }

    /// E04a-54: a bone INSTANCE carries the node's `default rotation` /
    /// `default translation` (in ASS units), not identity.
    #[test]
    fn bone_instances_carry_the_nodes_bind_transform() {
        let ass = AssFile::from_render_model(&rigid_on_a_turned_bone()).expect("ass");
        let arm = ass.instances.iter().find(|i| i.name == "b_arm").expect("the arm bone");
        assert!((arm.local_translation.x - 100.0).abs() < 1e-3, "{:?}", arm.local_translation);
        assert!((arm.local_rotation.k.abs() - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-4, "{:?}", arm.local_rotation);
    }

    /// E04a-S1-06: a rigid mesh's INSTANCE stays on its bone, and its bone's
    /// world times its pivot is identity, so tool leaves the model-space
    /// vertices where they are. E04a-14: its material name is the two-token
    /// cell.
    #[test]
    fn a_rigid_mesh_instance_cancels_its_bone() {
        let ass = AssFile::from_render_model(&rigid_on_a_turned_bone()).expect("ass");
        let arm = ass.instances.iter().position(|i| i.name == "b_arm").expect("the arm bone") as i32;
        let mesh = ass.instances.iter().find(|i| i.object_index >= 0).expect("the mesh instance");
        assert_eq!(mesh.parent_id, arm, "unweighted vertices bind to the rigid node");
        let world = |index: i32| {
            let mut chain = Vec::new();
            let mut at = index;
            while at >= 0 {
                let inst = &ass.instances[at as usize];
                chain.push(RealOrientation { rotation: inst.local_rotation, translation: inst.local_translation, scale: inst.local_scale });
                at = inst.parent_id;
            }
            chain.into_iter().rev().fold(RealOrientation::IDENTITY, RealOrientation::multiply)
        };
        let pivot = RealOrientation { rotation: mesh.pivot_rotation, translation: mesh.pivot_translation, scale: mesh.pivot_scale };
        let placed = world(mesh.parent_id).multiply(pivot);
        assert!(!placed.moves(1e-3), "the bone is not cancelled: {placed:?}");
        assert!(world(mesh.parent_id).moves(1e-3), "the fixture's bone must move");
        assert_eq!(ass.materials[0].material_name, "base body");
    }

    /// Bone instances are named `b_<node>`, and the first instance tool's
    /// skeleton search takes (a `b`/`bone`/`frame` prefix followed by `_` or
    /// a space) is the root bone.
    #[test]
    fn bone_instances_carry_the_prefix_tool_looks_for() {
        let ass = AssFile::from_render_model(&rigid_on_a_turned_bone()).expect("ass");
        let actor = ass.instances.iter().find(|i| {
            let lower = i.name.to_ascii_lowercase();
            ["b", "bone", "frame"].iter().any(|p| {
                lower.strip_prefix(p).is_some_and(|rest| rest.starts_with('_') || rest.starts_with(' '))
            })
        });
        assert_eq!(actor.map(|i| i.name.as_str()), Some("b_root"));
        assert!(ass.instances.iter().any(|i| i.name == "b_arm"));
    }

    /// E04a-14: a placement's model-space transform comes back from tool's
    /// `parent world × local × pivot` under a turned bone, not with the
    /// bone's bind applied a second time.
    #[test]
    fn a_placement_local_undoes_its_bone() {
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let bone = RealOrientation {
            rotation: RealQuaternion { i: 0.0, j: 0.0, k: half, w: half },
            translation: RealPoint3d { x: 100.0, y: 0.0, z: 0.0 },
            scale: 1.0,
        };
        let placed = RealOrientation {
            rotation: RealQuaternion { i: half, j: 0.0, k: 0.0, w: half },
            translation: RealPoint3d { x: 5.0, y: 50.0, z: -3.0 },
            scale: -2.0,
        };
        let back = bone.multiply(placement_local(&bone, placed));
        let d = back.translation - placed.translation;
        assert!(d.i.abs() + d.j.abs() + d.k.abs() < 1e-3, "{back:?} vs {placed:?}");
        assert!((back.scale - placed.scale).abs() < 1e-5);
        let dot = back.rotation.i * placed.rotation.i + back.rotation.j * placed.rotation.j
            + back.rotation.k * placed.rotation.k + back.rotation.w * placed.rotation.w;
        assert!(dot.abs() > 1.0 - 1e-5, "{back:?} vs {placed:?}");
    }

    /// A mirrored basis comes out as a proper rotation with the mirror in a
    /// negative scale.
    #[test]
    fn a_mirrored_basis_keeps_its_mirror_in_the_scale() {
        let f = RealVector3d { i: -1.0, j: 0.0, k: 0.0 };
        let l = RealVector3d { i: 0.0, j: -1.0, k: 0.0 };
        let u = RealVector3d { i: 0.0, j: 0.0, k: -1.0 };
        let (_, scale) = rotation_and_signed_scale(f, l, u, 2.0);
        assert_eq!(scale, -2.0);
    }

    /// Each instance placement places only the subpart it is paired with:
    /// across all placements the instance mesh is drawn exactly once, not
    /// once per placement.
    #[test]
    fn each_instance_placement_places_only_its_own_subpart() {
        let Some(tags) = std::env::var_os("BLAM_TEST_HREK").map(std::path::PathBuf::from) else {
            eprintln!("skipping each_instance_placement_places_only_its_own_subpart: set BLAM_TEST_HREK");
            return;
        };
        let tags = if tags.join("tags").is_dir() { tags.join("tags") } else { tags };
        let path = tags.join("objects/cinematics/damaged_helmet/damaged_helmet.render_model");
        let tag = TagFile::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let ass = AssFile::from_render_model(&tag).expect("ass");

        let root = tag.root();
        let placement_names: Vec<String> = {
            let block = root.field("instance placements").and_then(|f| f.as_block()).expect("placements");
            (0..block.len())
                .map(|i| block.element(i).and_then(|p| p.read_string_id("name")).unwrap_or_default())
                .collect()
        };
        assert!(placement_names.len() > 1, "the helmet places more than one piece");

        // The whole instance mesh, every subpart once.
        let imi = root.read_int_any("instance mesh index").expect("instance mesh index") as usize;
        let meshes = root.field_path("render geometry/meshes").and_then(|f| f.as_block()).unwrap();
        let pmt = root.field_path("render geometry/per mesh temporary").and_then(|f| f.as_block()).unwrap();
        let mats = root.field_path("materials").and_then(|f| f.as_block()).unwrap();
        let mesh = meshes.element(imi).unwrap();
        let bounds = crate::geometry::read_compression_bounds(&root);
        let whole = build_render_model_object(
            &mesh, &pmt.element(imi).unwrap(), &mats, &bounds.for_mesh(&mesh), &mut Vec::new(), "x", None,
        )
        .unwrap()
        .triangles_len();

        let placed: usize = ass
            .instances
            .iter()
            .filter(|inst| inst.object_index >= 0 && placement_names.contains(&inst.name))
            .map(|inst| ass.objects[inst.object_index as usize].triangles_len())
            .sum();
        assert_eq!(placed, whole);
    }
}
