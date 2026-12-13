//! Halo 2 level geometry: sections, and the lightmap tag's copy swapped in
//! where its checksum matches. No Ares counterpart. Owned by package E-B.
//!
//! A section is `raw vertices` (196 bytes each in the tag), `strip indices`
//! and `parts`. The game builds its vertex buffers from the raw vertices at
//! load (`geometry_section_build_vertex_buffers` M `0x5DA530`), so a loose
//! tag holds everything as blocks (1-h2 §2.3). Structure parts are always
//! triangle **lists**: the rasteriser picks strips only for a render-visible
//! record with flag `0x200`, which structure and instance records never carry
//! (`visibility_collection_get_section_flags` M `0x57C0A0`), and every kit
//! part sets `override triangle list` besides (5-h2 §C1).

use blam_tags::TagStruct;
use blam_tags::math::RealPlane3d;
use blam_tags::render_model::{GeometryPartType, MeshVertexType, RenderMeshSubpart, SortingPosition};

use crate::geometry::geometry_definitions::{LevelMesh, LevelPart, LevelVertex, MeshOwner, PartFlagsByName};

/// What a section's parts and lighting streams held, for the census.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SectionStats {
    pub parts: usize,
    /// Parts with `override triangle list` set.
    pub list_parts: usize,
    /// Parts whose triangles named a vertex past the section's.
    pub dropped_triangles: usize,
    /// `section lighting flags`: `has lm texcoords`, `has lm inc. rad.`,
    /// `has lm colors`.
    pub has_lightmap_texcoords: bool,
    pub has_incident_radiosity: bool,
    pub has_lightmap_colors: bool,
}

/// One section as a [`LevelMesh`]. `info` is the section's `section info`
/// (or the lightmap copy's `geometry info`), which holds its lighting flags.
/// A vertex's [`LevelVertex::color`] is its `primary lightmap incident
/// direction` (the attribute `incident radiosity`, whose length is the
/// accuracy; 1-h2 §3.5): the per-vertex stream the world's lightmap pass
/// draws with.
pub fn read_section(section: &TagStruct<'_>, info: Option<&TagStruct<'_>>, owner: MeshOwner) -> (LevelMesh, SectionStats) {
    let mut stats = SectionStats::default();
    if let Some(info) = info {
        let flags = info.read_flag_names("section lighting flags").unwrap_or_default();
        let has = |name: &str| flags.iter().any(|(_, n)| n.eq_ignore_ascii_case(name));
        stats.has_lightmap_texcoords = has("has lm texcoords");
        stats.has_incident_radiosity = has("has lm inc. rad.");
        stats.has_lightmap_colors = has("has lm colors");
    }
    let vertices: Vec<LevelVertex> = section
        .field("raw vertices")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .map(|v| LevelVertex {
                    position: v.read_point3d("position"),
                    texcoord: v.read_point2d("texcoord"),
                    normal: v.read_vec3("normal"),
                    tangent: v.read_vec3("tangent"),
                    binormal: v.read_vec3("binormal"),
                    lightmap_texcoord: v.read_point2d("primary lightmap texcoord"),
                    color: v.read_vec3("primary lightmap incident direction"),
                    texcoord1: blam_tags::math::RealPoint2d::ZERO,
                })
                .collect()
        })
        .unwrap_or_default();
    // `index` is a short: vertex 32,768 and up reads back negative and is
    // masked back to its sixteen bits.
    let strip: Vec<u32> = section
        .field("strip indices")
        .and_then(|f| f.as_block())
        .map(|b| b.iter().map(|e| e.read_int_any("index").unwrap_or(0) as u16 as u32).collect())
        .unwrap_or_default();

    let mut indices = Vec::with_capacity(strip.len());
    let mut parts = Vec::new();
    let mut subparts = Vec::new();
    let subpart_block = section.field("subparts").and_then(|f| f.as_block());
    if let Some(part_block) = section.field("parts").and_then(|f| f.as_block()) {
        for (pi, part) in part_block.iter().enumerate() {
            stats.parts += 1;
            let flags = part.read_flag_names("flags").unwrap_or_default();
            let override_list = flags.iter().any(|(_, n)| n.eq_ignore_ascii_case("override triangle list"));
            if override_list {
                stats.list_parts += 1;
            }
            let start = part.read_int_any("strip start index").unwrap_or(0) as u16 as usize;
            let length = part.read_int_any("strip length").unwrap_or(0) as u16 as usize;
            let index_start = indices.len() as u32;
            let end = start.saturating_add(length).min(strip.len());
            // The section's own index run, kept as triples; a triangle naming
            // a vertex the section lacks is dropped whole.
            let mut map_start = None;
            if start < end {
                for tri in strip[start..end].as_chunks::<3>().0 {
                    if tri.iter().any(|&v| v as usize >= vertices.len()) {
                        stats.dropped_triangles += 1;
                        continue;
                    }
                    indices.extend_from_slice(tri);
                }
                map_start = Some(start);
            }
            let index_count = indices.len() as u32 - index_start;
            // Subparts index the section's strip indices; carried as spans of
            // this mesh's list where the part kept every triangle.
            let first = part.read_int_any("first subpart index").unwrap_or(0).max(0) as usize;
            let count = part.read_int_any("subpart count").unwrap_or(0).max(0) as usize;
            if let (Some(sb), Some(map_start)) = (subpart_block.as_ref(), map_start)
                && index_count as usize == end - start
            {
                for k in first..first + count {
                    let Some(sp) = sb.element(k) else { break };
                    let s = sp.read_int_any("indices_start_index").unwrap_or(0) as u16 as usize;
                    let l = sp.read_int_any("indices_length").unwrap_or(0) as u16 as usize;
                    if s >= map_start && s + l <= end {
                        subparts.push(RenderMeshSubpart {
                            part_index: pi as u32,
                            index_start: index_start + (s - map_start) as u32,
                            index_count: l as u32,
                        });
                    }
                }
            }
            let position = part.read_point3d("position");
            parts.push(LevelPart {
                material: part.read_int_any("material").unwrap_or(0).max(0) as u16,
                index_start,
                index_count,
                part_type: GeometryPartType::from_raw(part.read_int_any("type").unwrap_or(0) as i8),
                part_flags: PartFlagsByName { override_triangle_list: override_list, ..PartFlagsByName::default() },
                sort: Some(SortingPosition {
                    plane: RealPlane3d::default(),
                    position,
                    radius: 0.0,
                    node_indices: [0; 4],
                    node_weights: [0.0; 3],
                }),
            });
        }
    }
    let vertex_type = match owner {
        MeshOwner::Cluster(_) => MeshVertexType::World,
        MeshOwner::InstanceDefinition(_) => MeshVertexType::Rigid,
    };
    let mesh = LevelMesh {
        vertices,
        indices,
        parts,
        subparts,
        vertex_type,
        prt: None,
        owner,
        per_vertex_lighting_offset: None,
    };
    (mesh, stats)
}

/// A bucket raw vertex's colour and incident direction as six `f32`s.
pub fn bucket_vertex(v: &TagStruct<'_>) -> [f32; 6] {
    let c = v.read_rgb("primary lightmap color");
    let d = v.read_vec3("primary lightmap incident direction");
    [c.red, c.green, c.blue, d.i, d.j, d.k]
}

