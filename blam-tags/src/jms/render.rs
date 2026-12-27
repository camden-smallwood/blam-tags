//! render_model, Halo 2 render_model, gbxmodel and Halo CE structure-BSP render geometry walkers.

use std::collections::HashMap;

use crate::tag_files::tag_groups::TagStruct;
use crate::tag_files::tag_fields::TagFieldData;
use crate::tag_files::single_tag_file::TagFile;
use crate::geometry::{
    h2_part_triangles, part_index_range, mesh_is_triangle_strip, read_compression_bounds,
    read_mesh_indices_for, strip_to_list, strip_to_list_u32, CompressionBounds, SCALE,
};
use crate::math::{RealPoint3d, RealQuaternion, RealVector3d};

use super::collision::CE_UNNAMED_REGION;
use super::markers::read_gbxmodel_permutation_markers;
use super::{speartest, 
    chain_local_to_world, read_markers, read_nodes, JmsError, JmsFile, JmsMarker, JmsMaterial,
    JmsNode, JmsTriangle, JmsVertex,
};

/// The JMS materials, each mesh part's material, and the meshes in emit order.
type BuiltMaterials = (MaterialTable, HashMap<(usize, usize), i32>, Vec<usize>);

/// Region × permutation walker that builds:
/// - the JMS material list (one per unique `(shader, perm-region)` cell);
///   a mesh several cells share takes the first cell's label, and the
///   later cells add no materials for it
/// - a `(mesh_index, part_index) → jms_material_index` lookup
/// - the mesh-emit order (only meshes referenced by some `(region, perm)`)
pub(super) fn build_materials(root: &TagStruct<'_>) -> Result<BuiltMaterials, JmsError> {
    let mats_block = root.field_path("materials").and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("materials"))?;
    let regions_block = root.field_path("regions").and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("regions"))?;
    let meshes = root.field_path("render geometry/meshes").and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("render geometry/meshes"))?;

    let mut materials = MaterialTable::default();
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
                        crate::geometry::shader_basename(&path)
                    } else {
                        "default".to_owned()
                    };
                    let cell_label = format!("{} {}", perm_name, region_name);
                    let jms_idx = materials.slot(shader_name, &cell_label);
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
        let is_strip = mesh_is_triangle_strip(&mesh, &pmt);
        let indices = read_mesh_indices_for(&pmt, is_strip)
            .ok_or(JmsError::MissingField("per mesh temporary[i]/raw indices"))?;

        let parts = mesh.field("parts").and_then(|f| f.as_block())
            .ok_or(JmsError::MissingField("meshes[i]/parts"))?;
        for pi in 0..parts.len() {
            let part = parts.element(pi).unwrap();
            let material_index = part_material_map.get(&(mi, pi)).copied().unwrap_or(0);
            let Some(part_indices) = part_index_range(&indices, &part) else { continue };
            let out = &mut TriangleSink { vertices: &mut vertices, triangles: &mut triangles };
            emit_part_triangles(part_indices, is_strip, &mut decoded, material_index, false, out, |jv| {
                if let Some(node) = rigid_node {
                    jv.node_sets = vec![(node, 1.0)];
                } else if !node_map.is_empty() {
                    for (node, _) in &mut jv.node_sets {
                        if let Some(&global) = usize::try_from(*node).ok().and_then(|l| node_map.get(l)) {
                            *node = global as i16;
                        }
                    }
                }
            });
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
/// Material naming: a baked copy goes in its placement's cell, `(slot)
/// <permutation> <region>` with the cell
/// [`crate::geometry::instance_placement_cells`] recovers (`(slot)` alone
/// for a region-less model), one material per (shader, cell) (the shader
/// inherited from the subpart's `parts[].render method index`). A
/// material line is `(slot) [lN] permutation region` to every reader, tool's
/// included (`sub_14010FE80`), so a `(slot) <placement name>` label read as
/// permutation = the placement name in region `default`: every placement
/// became its own permutation on re-import. Tool's JMS carries placements as
/// `INSTANCE XREF PATHS` + `INSTANCE MARKERS` records pointing at other
/// source files; the tag holds no such files, so no records are written and
/// the placements survive only as the baked geometry.
fn append_instance_geometry(
    root: &TagStruct<'_>,
    materials: &mut MaterialTable,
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
    let is_strip = mesh_is_triangle_strip(&mesh, &pmt);
    let indices = read_mesh_indices_for(&pmt, is_strip)
        .ok_or(JmsError::MissingField("per mesh temporary[i]/raw indices"))?;

    let parts = mesh.field("parts").and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("meshes[i]/parts"))?;
    let subparts = mesh.field("subparts").and_then(|f| f.as_block())
        .ok_or(JmsError::MissingField("meshes[i]/subparts"))?;

    let cells = crate::geometry::instance_placement_cells(root, placements.len());
    for (ii, cell) in cells.iter().enumerate() {
        let placement = placements.element(ii).unwrap();
        let cell = cell.as_str();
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
        let Some(part_indices) = part_index_range(&indices, &subpart) else { continue };

        // Resolve the shader name via parts[part_index].render method
        // index. Falls back to "default" so we never lose triangles
        // even on malformed tags.
        let shader_name = if part_index >= 0 && (part_index as usize) < parts.len() {
            let part = parts.element(part_index as usize).unwrap();
            let shader_idx = part.read_int_any("render method index").unwrap_or(0);
            if shader_idx >= 0 && (shader_idx as usize) < mats_block.len() {
                let m = mats_block.element(shader_idx as usize).unwrap();
                let path = m.read_tag_ref_path("render method").unwrap_or_default();
                crate::geometry::shader_basename(&path)
            } else { "default".to_owned() }
        } else { "default".to_owned() };

        let material_index = materials.slot(shader_name, cell);

        let out = &mut TriangleSink { vertices: &mut *vertices, triangles: &mut *triangles };
        emit_part_triangles(part_indices, is_strip, &mut decoded, material_index, mirrored, out, |jv| {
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
        });
    }
    Ok(())
}

/// Where [`emit_part_triangles`] appends: the JMS's unwelded vertex and
/// triangle lists.
struct TriangleSink<'o> {
    vertices: &'o mut Vec<JmsVertex>,
    triangles: &'o mut Vec<JmsTriangle>,
}

/// Append one part's triangles, every corner its own vertex copy passed
/// through `map_vertex` first. A strip is decoded to a list. A triangle with a
/// corner past the mesh's vertices is dropped whole, since its indices assume
/// three vertices were pushed for it. `mirrored` reverses the winding.
fn emit_part_triangles(
    part_indices: &[u32],
    is_strip: bool,
    decoded: &mut DecodedVertices<'_, '_>,
    material: i32,
    mirrored: bool,
    out: &mut TriangleSink<'_>,
    mut map_vertex: impl FnMut(&mut JmsVertex),
) {
    let tris: Vec<(u32, u32, u32)> = if is_strip {
        strip_to_list_u32(part_indices)
    } else {
        part_indices.as_chunks::<3>().0.iter().map(|c| (c[0], c[1], c[2])).collect()
    };
    for (a, b, c) in tris {
        let corners = [a, b, c];
        if !corners.iter().all(|&vi| decoded.contains(vi)) { continue; }
        let base = out.vertices.len() as u32;
        for vi in corners {
            let mut jv = decoded.get(vi).clone();
            map_vertex(&mut jv);
            out.vertices.push(jv);
        }
        out.triangles.push(JmsTriangle {
            material,
            v: if mirrored { [base, base + 2, base + 1] } else { [base, base + 1, base + 2] },
            region: 0,
        });
    }
}

/// A JMS material list being built, one material per (shader, cell): the
/// cell is the `"{permutation} {region}"` label a material is written
/// under.
#[derive(Debug, Default)]
pub(super) struct MaterialTable {
    list: Vec<JmsMaterial>,
    index: HashMap<(String, String), i32>,
}

impl MaterialTable {
    /// The JMS material slot for `shader_name` in the cell `cell`, added as
    /// `(slot) {cell}` (or `(slot)` for no cell) if it is new.
    ///
    /// The cell is compared exactly. Matching the stored name's *ending*
    /// made a `damaged base` cell reuse an `undamaged base` slot.
    pub(super) fn slot(&mut self, shader_name: String, cell: &str) -> i32 {
        let list = &mut self.list;
        *self.index.entry((shader_name.clone(), cell.to_owned())).or_insert_with(|| {
            let slot = list.len() + 1;
            let material_name = if cell.is_empty() { format!("({slot})") } else { format!("({slot}) {cell}") };
            list.push(JmsMaterial { name: shader_name, material_name });
            list.len() as i32 - 1
        })
    }

    /// The materials, in slot order.
    pub(super) fn into_vec(self) -> Vec<JmsMaterial> {
        self.list
    }
}

/// A mesh's raw vertices, each decoded on first use and kept. The JMS output
/// is unwelded — every triangle corner gets its own copy — and a strip mesh
/// shares a vertex between ~6 triangles, so decoding per corner decoded (and
/// looked up every field of) each vertex that many times.
struct DecodedVertices<'a, 'b> {
    block: crate::tag_files::tag_groups::TagBlock<'a>,
    bounds: &'b CompressionBounds,
    decoded: Vec<Option<JmsVertex>>,
}

impl<'a, 'b> DecodedVertices<'a, 'b> {
    fn new(block: crate::tag_files::tag_groups::TagBlock<'a>, bounds: &'b CompressionBounds) -> Self {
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

pub(super) fn read_vertex(v: &TagStruct<'_>, bounds: &CompressionBounds) -> JmsVertex {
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

/// A render model's `sky lights`, as JMS SKYLIGHT entries (none when the
/// game's render model has no such block).
fn read_skylights(root: &TagStruct<'_>) -> Vec<crate::jms::JmsSkylight> {
    let Some(block) = root.field("sky lights").and_then(|f| f.as_block()) else { return Vec::new() };
    (0..block.len())
        .filter_map(|i| block.element(i))
        .map(|light| crate::jms::JmsSkylight {
            direction: light.read_vec3("direction"),
            intensity: light.read_vec3("intensity"),
            solid_angle: light.read_real("solid angle").unwrap_or(0.0),
        })
        .collect()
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

impl JmsFile {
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
        let materials = materials.into_vec();
        // A sky's lights go back out as its SKYLIGHT section, which tool
        // imports into the same block (see `render_import`).
        let skylights = read_skylights(&root);
        Ok(Self { nodes: world_nodes, materials, markers, vertices, triangles, skylights, ..Default::default() })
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

        let mut materials = MaterialTable::default();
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
                        crate::geometry::shader_basename(&path)
                    } else {
                        "default".to_owned()
                    };
                    let cell_label = format!("{perm_name} {region_name}");
                    let jms_mat = materials.slot(shader_name, &cell_label);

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
        Ok(Self { nodes: world_nodes, materials: materials.into_vec(), markers, vertices, triangles, ..Default::default() })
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
    ///
    /// A Speartest `mode` tag reads here too: it is the same model, its
    /// vertices held as separate streams.
    pub fn from_gbxmodel_permutation(tag: &TagFile, permutation: Option<&str>) -> Result<Self, JmsError> {
        if tag.speartest_name().is_some() {
            return speartest::model_permutation(tag, permutation);
        }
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
            let name = crate::geometry::shader_basename(&path);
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
        let mut materials = MaterialTable::default();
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
                // Keyed by shader basename alone: its cell is its own name.
                let jms_idx = materials.slot(shader_name.clone(), &shader_name);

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
        Ok(Self { nodes, materials: materials.into_vec(), regions, vertices, triangles, ..Default::default() })
    }
}
