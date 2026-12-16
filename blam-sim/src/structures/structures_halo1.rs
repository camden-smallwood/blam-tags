//! Halo CE structure BSPs read natively: metadata, geometry from the
//! uncompressed vertex blob (56 + 20 bytes a vertex) and the lightmap pages.
//! No Ares counterpart. Owned by package E-B.
//!
//! Rules (MCC `halo1.dll`, 1-ce §2–§3):
//! - Geometry is `lightmaps[i]/materials[j]`: each material's vertex blob and
//!   its run `[surfaces, surfaces + surface count)` of the root `surfaces`
//!   (three vertex indices local to the material). Materials partition the
//!   surfaces in tag order.
//! - The game draws visible surfaces only: each visible cluster's
//!   subclusters name them (`structure_render_build_dynamic_triangles`
//!   `0x8938B0`), then for each lightmap in tag order, each material in tag
//!   order, one draw of the material's visible triangles
//!   (`structure_render_pass` `0x893EA0`). So the meshes here are one per
//!   cluster, a part per material with triangles in it, the parts in
//!   lightmap → material order. The visible surfaces are one bit vector
//!   (`environment_surface_flags`), so a surface several clusters name
//!   draws once: it sits in the lowest such cluster's mesh only, after that
//!   cluster's own parts, in a run its [`SharedParts`] lists with every
//!   cluster naming it. A material's index is its place in that
//!   flattened order, which [`StructureBspModel::materials`] follows.
//! - The lightmap page is `bitmap_group_try_and_get_bitmap(sbsp.lightmap
//!   bitmaps, lightmaps[i].bitmap)`: none when the group is unset, the index
//!   is −1 or past the group's bitmaps.
//! - Opaque passes see only materials whose shader type is not transparent
//!   (`shader_type_is_transparent`): `shader_environment` is the opaque one.

use blam_tags::game::GameId;
use blam_tags::render_model::{GeometryPartType, MeshPartFlags, MeshVertexType, RenderMesh, RenderMeshPart, RenderVertex};
use blam_tags::{TagFile, TagStruct};
use blam_tags_definitions::structures::structure_bsp_definitions::{StructureCluster, StructureMarker as MarkerRecord};

use crate::geometry::geometry_definitions::{GeometrySource, LevelGeometry, LevelMesh, MeshOwner};
use crate::geometry::geometry_definitions_halo1::{BlobLayout, blob_layout, blob_vertex};
use crate::scenario::scenario_lightmap::{LightmapBsp, LightmapKind, LightmapRecord, LightmapRecordKind};
use crate::structures::structures::{
    MeshInfo, SharedParts, StructureBspModel, StructureClusterInfo, StructureError, StructureMarker, read_leaves, tag_ref_field,
};
use crate::structures::structures_halo2::portal_indices;
use crate::tag_files::decode_block;
use blam_tags_definitions::runtime::TagReference;

const GAME: GameId = GameId::HaloCe;

/// What reading a Halo CE BSP found, for the census.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Halo1ReadStats {
    pub materials: usize,
    /// Materials whose lightmap has a page.
    pub lit_materials: usize,
    /// Lit materials whose blob carries the lightmap stream.
    pub lit_with_lightmap_stream: usize,
    /// Materials whose blob size the game's postprocess refuses.
    pub refused_blobs: usize,
    pub surfaces: usize,
    /// Surfaces no cluster's subclusters name: never drawn.
    pub unowned_surfaces: usize,
    /// Extra cluster memberships: a surface two clusters name counts once
    /// here; it sits in the lower cluster's mesh only, in a
    /// [`SharedParts`] run.
    pub shared_surfaces: usize,
    /// Triangles naming a vertex past their material's.
    pub dropped_triangles: usize,
    /// Surfaces past the last material's run ("there are more surfaces than
    /// materials that reference them").
    pub surfaces_past_materials: usize,
}

/// A Halo CE structure BSP with its geometry and lightmap.
pub fn structure_bsp_read_halo1(sbsp: &TagFile) -> Result<(StructureBspModel, LevelGeometry, LightmapBsp), StructureError> {
    structure_bsp_read_halo1_with_stats(sbsp).map(|(m, g, l, _)| (m, g, l))
}

struct CeMaterial<'a> {
    shader: TagReference,
    bitmap: i16,
    first_surface: usize,
    surface_count: usize,
    count: usize,
    layout: BlobLayout,
    blob: &'a [u8],
}

fn read_surfaces(root: &TagStruct<'_>) -> Vec<[u16; 3]> {
    let Some(block) = root.field_path("surfaces").and_then(|f| f.as_block()) else { return Vec::new() };
    block
        .iter()
        .map(|s| {
            let mut tri = [u16::MAX; 3];
            if let Some(corners) = s.field("vertices").and_then(|f| f.as_array()) {
                for (slot, c) in tri.iter_mut().zip(corners.iter()) {
                    *slot = c.read_int_any("a").map_or(u16::MAX, |v| v as u16);
                }
            }
            tri
        })
        .collect()
}

/// [`structure_bsp_read_halo1`] with what it found along the way.
pub fn structure_bsp_read_halo1_with_stats(sbsp: &TagFile) -> Result<(StructureBspModel, LevelGeometry, LightmapBsp, Halo1ReadStats), StructureError> {
    let root = sbsp.root();
    let mut stats = Halo1ReadStats::default();
    let lightmap_group = tag_ref_field(&root, "lightmap bitmaps");
    let lightmaps = root.field_path("lightmaps").and_then(|f| f.as_block()).ok_or_else(|| StructureError::Missing("lightmaps".into()))?;

    let mut materials: Vec<CeMaterial<'_>> = Vec::new();
    for lm in lightmaps.iter() {
        let bitmap = lm.read_int_any("bitmap").unwrap_or(-1) as i16;
        let Some(block) = lm.field("materials").and_then(|f| f.as_block()) else { continue };
        for m in block.iter() {
            let count = m
                .field("vertex buffers")
                .and_then(|f| f.as_array())
                .and_then(|a| a.element(0))
                .and_then(|b| b.read_int_any("count"))
                .unwrap_or(0)
                .max(0) as usize;
            let blob = m.field("uncompressed vertices").and_then(|f| f.as_data()).unwrap_or(&[]);
            let layout = blob_layout(count, blob.len());
            materials.push(CeMaterial {
                shader: tag_ref_field(&m, "shader").unwrap_or_default(),
                bitmap: if lightmap_group.is_some() { bitmap } else { -1 },
                first_surface: m.read_int_any("surfaces").unwrap_or(0).max(0) as usize,
                surface_count: m.read_int_any("surface count").unwrap_or(0).max(0) as usize,
                count,
                layout,
                blob,
            });
        }
    }
    stats.materials = materials.len();
    for m in &materials {
        stats.refused_blobs += usize::from(m.layout == BlobLayout::Refused);
        if m.bitmap >= 0 {
            stats.lit_materials += 1;
            stats.lit_with_lightmap_stream += usize::from(m.layout == BlobLayout::WithLightmap);
        }
    }

    let surfaces = read_surfaces(&root);
    stats.surfaces = surfaces.len();

    let (cluster_records, _) = decode_block::<StructureCluster>(root, "clusters", GAME);
    let cluster_block = root.field_path("clusters").and_then(|f| f.as_block());
    // Surface → the clusters whose subclusters name it. A surface on a
    // cluster boundary is named by both, and either cluster being visible
    // puts it in the frame's surface list, so it goes into both meshes.
    let mut owners: Vec<Vec<u16>> = vec![Vec::new(); surfaces.len()];
    for (ci, c) in cluster_records.iter().enumerate() {
        for sub in c.subclusters.iter().flatten() {
            for s in &sub.surface_indices {
                let Some(list) = usize::try_from(s.index).ok().and_then(|i| owners.get_mut(i)) else { continue };
                if !list.contains(&(ci as u16)) {
                    list.push(ci as u16);
                }
            }
        }
    }
    stats.unowned_surfaces = owners.iter().filter(|o| o.is_empty()).count();
    stats.shared_surfaces = owners.iter().map(|o| o.len().saturating_sub(1)).sum();
    let covered: usize = materials.iter().map(|m| m.first_surface + m.surface_count).max().unwrap_or(0);
    stats.surfaces_past_materials = surfaces.len().saturating_sub(covered);

    // Per cluster, per material: the triangles only it names, in surface
    // order; and per set of clusters naming the same surfaces, per
    // material, the shared ones, kept in the lowest cluster's mesh only.
    // The game draws a visible surface once however many visible clusters
    // name it (one bit per surface, `structure_render_preprocess`); a copy
    // per cluster drew a shared surface twice, its multiplying passes
    // darkening it (a30's zigzag streak).
    let cluster_count = cluster_records.len();
    let mut tris: Vec<Vec<Vec<[u16; 3]>>> = vec![vec![Vec::new(); materials.len()]; cluster_count];
    let mut shared: std::collections::BTreeMap<Vec<u16>, Vec<Vec<[u16; 3]>>> = std::collections::BTreeMap::new();
    for (mi, m) in materials.iter().enumerate() {
        for si in m.first_surface..m.first_surface + m.surface_count {
            let (Some(tri), Some(clusters)) = (surfaces.get(si), owners.get(si)) else { continue };
            if clusters.is_empty() {
                continue;
            }
            if tri.iter().any(|&v| v as usize >= m.count) {
                stats.dropped_triangles += 1;
                continue;
            }
            match clusters.as_slice() {
                [c] => tris[*c as usize][mi].push(*tri),
                _ => {
                    let mut set = clusters.clone();
                    set.sort_unstable();
                    shared.entry(set).or_insert_with(|| vec![Vec::new(); materials.len()])[mi].push(*tri);
                }
            }
        }
    }
    #[allow(clippy::type_complexity, reason = "one local table, read only here")]
    let mut shared_by_cluster: Vec<Vec<(Vec<u16>, Vec<Vec<[u16; 3]>>)>> = vec![Vec::new(); cluster_count];
    for (set, per_material) in shared {
        shared_by_cluster[usize::from(set[0])].push((set, per_material));
    }

    let mut meshes = Vec::with_capacity(cluster_count);
    let mut mesh_infos = Vec::with_capacity(cluster_count);
    let mut shared_parts: Vec<Vec<SharedParts>> = vec![Vec::new(); cluster_count];
    for (ci, (per_material, shared_sets)) in tris.into_iter().zip(shared_by_cluster).enumerate() {
        let mut vertices: Vec<RenderVertex> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut parts = Vec::new();
        let mut remaps: Vec<Option<Vec<u32>>> = vec![None; materials.len()];
        let mut add = |per_material: Vec<Vec<[u16; 3]>>, vertices: &mut Vec<RenderVertex>, indices: &mut Vec<u32>, parts: &mut Vec<RenderMeshPart>| {
            for (mi, list) in per_material.into_iter().enumerate() {
                if list.is_empty() {
                    continue;
                }
                let m = &materials[mi];
                let remap = remaps[mi].get_or_insert_with(|| vec![u32::MAX; m.count]);
                let index_start = indices.len() as u32;
                for tri in list {
                    for v in tri {
                        let slot = &mut remap[v as usize];
                        if *slot == u32::MAX {
                            *slot = vertices.len() as u32;
                            vertices.push(blob_vertex(m.blob, m.count, m.layout, v as usize));
                        }
                        indices.push(*slot);
                    }
                }
                let transparent = m.shader.group != Some(u32::from_be_bytes(*b"senv"));
                parts.push(RenderMeshPart {
                    material_index: mi as u16,
                    index_start,
                    index_count: indices.len() as u32 - index_start,
                    part_type: if transparent { GeometryPartType::Transparent } else { GeometryPartType::OpaqueShadowCasting },
                    sort_position: None,
                    flags: MeshPartFlags { transparent, ..MeshPartFlags::default() },
                });
            }
        };
        add(per_material, &mut vertices, &mut indices, &mut parts);
        for (set, per_material) in shared_sets {
            let first = parts.len() as u16;
            add(per_material, &mut vertices, &mut indices, &mut parts);
            shared_parts[ci].push(SharedParts { parts: first..parts.len() as u16, clusters: set });
        }
        mesh_infos.push(MeshInfo { vertex_type: MeshVertexType::World, part_count: parts.len() as u32, ..MeshInfo::default() });
        meshes.push(LevelMesh {
            mesh: RenderMesh::new(vertices, indices, parts, None),
            prt: None,
            owner: MeshOwner::Cluster(ci as u16),
            per_vertex_lighting_offset: None,
        });
    }

    let clusters = cluster_records
        .iter()
        .enumerate()
        .map(|(ci, c)| StructureClusterInfo {
            mesh: Some(ci as u16),
            portals: cluster_block.as_ref().and_then(|b| b.element(ci)).map(|e| portal_indices(&e)).unwrap_or_default(),
            sky: c.sky.filter(|&s| s >= 0),
            weather: c.weather.and_then(|w| w.index).map(|w| w as i16),
            shared_parts: std::mem::take(&mut shared_parts[ci]),
            ..StructureClusterInfo::default()
        })
        .collect();
    let (marker_records, _) = decode_block::<MarkerRecord>(root, "markers", GAME);
    let markers = marker_records
        .into_iter()
        .map(|m| StructureMarker { name: m.name.unwrap_or_default(), rotation: m.rotation, position: m.position, marker_type: None, parameter: String::new() })
        .collect();

    let model = StructureBspModel {
        game: GAME,
        import_checksum: 0,
        clusters,
        instances: Vec::new(),
        definitions: Vec::new(),
        materials: materials.iter().map(|m| m.shader.clone()).collect(),
        leaves: read_leaves(&root),
        markers,
        environment_objects: Vec::new(),
        water: Vec::new(),
        meshes: mesh_infos,
        compression_info_count: 0,
        instance_geometry_tag_instance_count: None,
        external_reference_count: 0,
        bsp_index: None,
        water_definitions: Vec::new(),
    };
    let lit = lightmap_group.is_some();
    let lightmap = LightmapBsp {
        kind: LightmapKind::Halo1Pages { bitmap: lightmap_group.unwrap_or_default() },
        clusters: (0..cluster_count)
            .map(|_| LightmapRecord {
                kind: if lit { LightmapRecordKind::PerPixel } else { LightmapRecordKind::DefaultSky },
                ..LightmapRecord::default()
            })
            .collect(),
        instances: Vec::new(),
        per_vertex: Vec::new(),
        probes: Vec::new(),
        airprobes: Vec::new(),
        scenery_probes: Vec::new(),
        machine_probes: Vec::new(),
        per_instance_uvs: Vec::new(),
        bsp_reference_index: -1,
        import_checksum: 0,
        mesh_count: cluster_count as u32,
        stored_probes: Vec::new(),
        flags: Vec::new(),
        compression_scalars: Vec::new(),
        floating_shadow: None,
        halo4_counts: None,
        compression_info_count: 0,
        material_bitmaps: materials.iter().map(|m| m.bitmap).collect(),
        triangle_mapping: Vec::new(),
    };
    let geometry = LevelGeometry { source: GeometrySource::Structure, meshes };
    Ok((model, geometry, lightmap, stats))
}

/// Whether a triangle's bounds meet the sphere at `center` of `radius`.
pub fn meets_sphere(corners: &[[f32; 3]; 3], center: [f32; 3], radius: f32) -> bool {
    let mut d2 = 0.0;
    for k in 0..3 {
        let lo = corners.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
        let hi = corners.iter().map(|p| p[k]).fold(f32::NEG_INFINITY, f32::max);
        let d = if center[k] < lo { lo - center[k] } else if center[k] > hi { center[k] - hi } else { 0.0 };
        d2 += d * d;
    }
    d2 <= radius * radius
}

/// Whether a triangle's bounds, in the frame of `axes` round `origin`, meet
/// the box `lower..=upper` along each axis.
pub fn meets_box(corners: &[[f32; 3]; 3], origin: [f32; 3], axes: &[[f32; 3]; 3], lower: [f32; 3], upper: [f32; 3]) -> bool {
    (0..3).all(|k| {
        let along = corners.map(|p| (p[0] - origin[0]) * axes[k][0] + (p[1] - origin[1]) * axes[k][1] + (p[2] - origin[2]) * axes[k][2]);
        let lo = along.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = along.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        hi >= lower[k] && lo <= upper[k]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A triangle beside the sphere meets it; one past its reach does not.
    #[test]
    fn triangles_meet_a_sphere_by_their_bounds() {
        let near = [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]];
        assert!(meets_sphere(&near, [0.0; 3], 1.5));
        assert!(!meets_sphere(&near, [0.0; 3], 0.5), "the control: out of reach");
    }

    /// The box test reads the triangle in the box's own frame.
    #[test]
    fn triangles_meet_a_box_in_its_frame() {
        let axes = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]];
        let floor = [[0.0, 0.0, -1.0], [0.2, 0.0, -1.0], [0.0, 0.2, -1.0]];
        // One unit below: along the third axis (down) it is +1.
        assert!(meets_box(&floor, [0.0; 3], &axes, [-0.5, -0.5, -0.25], [0.5, 0.5, 2.0]));
        assert!(!meets_box(&floor, [0.0; 3], &axes, [-0.5, -0.5, -0.25], [0.5, 0.5, 0.5]), "the control: past the box's end");
    }
}
