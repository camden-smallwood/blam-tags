//! collision_model, model_collision_geometry and Halo CE structure-BSP collision walkers.

use crate::file::TagFile;
use crate::geometry::{walk_surface_ring, SCALE};
use crate::math::{RealPoint3d, RealQuaternion, RealVector3d};

use super::render::material_slot;
use super::{
    overlay_skeleton, read_nodes, read_phmo_nodes, read_point_or_vec, JmsError, JmsFile,
    JmsMaterial, JmsNode, JmsTriangle, JmsVertex,
};

/// The region a Halo CE JMS names when the tag gives it none to name: a
/// structure BSP has no regions, and a collision model without any still
/// needs one for its triangles' region index to point at.
pub(super) const CE_UNNAMED_REGION: &str = "unnamed";

impl JmsFile {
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
                        node_sets: smallvec::smallvec![(node_idx, 1.0)],
                        uvs: smallvec::smallvec![crate::math::RealPoint2d::ZERO],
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
}
