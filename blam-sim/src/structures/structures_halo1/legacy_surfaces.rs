//! CE MCC `structure_visibility_traverse_surface_lists` (0x896B60).

use blam_tags::TagStruct;

use super::{Halo1LegacySurface, Halo1Subcluster, SurfaceIndexFields};
use crate::structures::structures::int_rows;

const COMPRESSED_VERTEX_SIZE: usize = 32;

pub(super) fn read(
    root: &TagStruct<'_>,
    surfaces: &[[u16; 3]],
    subclusters: &[Vec<Halo1Subcluster>],
) -> Option<Vec<Vec<Halo1LegacySurface>>> {
    // The switch is BSP-wide, independent of any other cluster's data (0x895BA0).
    if !subclusters.first()?.is_empty() {
        return None;
    }
    // The compressed vertices of every material, by lightmap and material.
    let vertices: Vec<Vec<&[u8]>> = root
        .elements("lightmaps")
        .iter()
        .map(|lightmap| {
            lightmap
                .elements("materials")
                .iter()
                .map(|material| material.field("compressed vertices").and_then(|field| field.as_data()).unwrap_or_default())
                .collect()
        })
        .collect();
    let named = |lightmap: i64, material: i64| -> Option<&[u8]> {
        vertices.get(usize::try_from(lightmap).ok()?)?.get(usize::try_from(material).ok()?).copied()
    };
    let lists = root.elements("clusters").into_iter().map(|cluster| {
        // Every word keeps its place in the run: the headers are three long integers.
        let words = int_rows::<SurfaceIndexFields>(&cluster, "surface indices");
        let mut remaining = words.as_slice();
        let mut references = Vec::new();
        while let [lightmap, material, count, tail @ ..] = remaining {
            // A bad header length leaves no next run boundary.
            let Ok(count) = usize::try_from(*count) else { break };
            let Some((ids, rest)) = tail.split_at_checked(count) else { break };
            remaining = rest;
            let Some(vertices) = named(*lightmap, *material) else { continue };
            references.extend(ids.iter().filter_map(|&id| {
                let surface_id = u32::try_from(id).ok()?;
                let [a, b, c] = *surfaces.get(surface_id as usize)?;
                let corners = [position(vertices, a)?, position(vertices, b)?, position(vertices, c)?];
                Some(Halo1LegacySurface { surface_id, corners })
            }));
        }
        references
    });
    Some(lists.collect())
}

fn position(vertices: &[u8], vertex: u16) -> Option<[f32; 3]> {
    let offset = usize::from(vertex) * COMPRESSED_VERTEX_SIZE;
    let vertex = vertices.get(offset..offset + COMPRESSED_VERTEX_SIZE)?;
    let (xyz, _) = vertex.as_chunks::<4>();
    Some([f32::from_le_bytes(xyz[0]), f32::from_le_bytes(xyz[1]), f32::from_le_bytes(xyz[2])])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structures::structures::{StructureBspModel, StructureOwn};
    use crate::structures::structures_halo1::{Halo1MeshTriangle, Halo1Walk};
    use blam_tags::game::GameId;
    use blam_tags::tag_files::tag_files_dx9::ClassicEngine;
    use blam_tags::tag_files::tag_group_editing::{add_block_element, set_field_value};
    use blam_tags::{TagFieldData, TagFile};

    fn append_indices(tag: &mut TagFile, block: &str, words: &[i32]) {
        for &word in words {
            let index = add_block_element(tag, block).unwrap();
            set_field_value(tag, &format!("{block}[{index}]/index"), TagFieldData::LongInteger(word)).unwrap();
        }
    }

    #[test]
    fn ce_legacy_runs_feed_mesh_provenance_until_cluster_zero_has_subclusters() {
        let schema = blam_tags::test_kits::definitions_root().join("haloce_mcc/scenario_structure_bsp.json");
        let mut tag = TagFile::new_classic(schema, ClassicEngine::HaloCe).unwrap();
        for _ in 0..2 {
            add_block_element(&mut tag, "clusters").unwrap();
            add_block_element(&mut tag, "lightmaps").unwrap();
            add_block_element(&mut tag, "surfaces").unwrap();
        }
        add_block_element(&mut tag, "lightmaps[0]/materials").unwrap();
        add_block_element(&mut tag, "lightmaps[1]/materials").unwrap(); // Empty material before the named one.
        add_block_element(&mut tag, "lightmaps[1]/materials").unwrap();

        let materials = ["lightmaps[0]/materials[0]", "lightmaps[1]/materials[1]"];
        for (id, material) in materials.iter().enumerate() {
            let set = |tag: &mut TagFile, field: &str, value| {
                set_field_value(tag, &format!("{material}/{field}"), value).unwrap();
            };
            set(&mut tag, "surfaces", TagFieldData::LongBlockIndex(id as i32));
            set(&mut tag, "surface count", TagFieldData::LongInteger(1));
            set(&mut tag, "vertex buffers[0]/count", TagFieldData::LongInteger(3));
            set(&mut tag, "uncompressed vertices", TagFieldData::Data(vec![0; 3 * 56]));
            let mut compressed = vec![0; 3 * COMPRESSED_VERTEX_SIZE];
            for vertex in 0..3 {
                let offset = vertex * COMPRESSED_VERTEX_SIZE;
                let x = (id * 10 + vertex) as f32 + 0.5;
                compressed[offset..offset + 4].copy_from_slice(&x.to_le_bytes());
                set_field_value(&mut tag, &format!("surfaces[{id}]/vertices[{vertex}]/a"), TagFieldData::ShortInteger(vertex as i16)).unwrap();
            }
            set(&mut tag, "compressed vertices", TagFieldData::Data(compressed));
        }
        append_indices(&mut tag, "clusters[0]/surface indices", &[1, 1, 2, 1, 1, 0, 0, 1, 0]);
        // Bad material, then a valid run with one bad ID, then a truncated run.
        append_indices(&mut tag, "clusters[1]/surface indices", &[0, 9, 1, 0, 1, 1, 2, -1, 1, 0, 0, 2, 0]);
        add_block_element(&mut tag, "clusters[1]/subclusters").unwrap();
        append_indices(&mut tag, "clusters[1]/subclusters[0]/surface indices", &[0]);

        let read = |tag: &TagFile| {
            let model = StructureBspModel::read(tag, GameId::HaloCe).unwrap();
            let StructureOwn::Halo1(own) = &model.own else { panic!("a Halo CE structure") };
            let data = own.visibility.clone();
            let root = tag.root();
            let walk = Halo1Walk::read(&root).unwrap();
            let meshes = [walk.cluster_mesh(0), walk.cluster_mesh(1)];
            for (mesh, triangles) in meshes.iter().zip(&data.mesh_triangles) {
                assert_eq!(mesh.indices.len() / 3, triangles.len());
            }
            (data, model, meshes, walk.stats)
        };
        let (legacy, model, meshes, stats) = read(&tag);
        let lists = legacy.legacy_surfaces.as_ref().unwrap();
        assert_eq!(lists[0].iter().map(|surface| surface.surface_id).collect::<Vec<_>>(), [1, 1, 0]);
        assert_eq!(lists[1], [Halo1LegacySurface { surface_id: 1, corners: [[10.5, 0.0, 0.0], [11.5, 0.0, 0.0], [12.5, 0.0, 0.0]] }]);
        let triangle = |surface_id| Halo1MeshTriangle { surface_id, material_triangle_ordinal: 0 };
        assert_eq!(legacy.mesh_triangles[0], [triangle(0), triangle(1)]);
        assert!(legacy.mesh_triangles[1].is_empty());
        assert_eq!(meshes[0].parts.iter().map(|part| part.material_index).collect::<Vec<_>>(), [0, 2]);
        assert_eq!(model.clusters[0].shared_parts[0].clusters, [0, 1]);
        assert_eq!(stats.shared_surfaces, 1);
        assert_eq!(stats.unowned_surfaces, 0);

        // Kit mode is determined by cluster zero alone, and ignores the legacy lists.
        add_block_element(&mut tag, "clusters[0]/subclusters").unwrap();
        append_indices(&mut tag, "clusters[0]/subclusters[0]/surface indices", &[0]);
        let (modern, model, meshes, stats) = read(&tag);
        assert!(modern.legacy_surfaces.is_none());
        assert_eq!(modern.mesh_triangles[0], [triangle(0)]);
        assert!(modern.mesh_triangles[1].is_empty());
        assert_eq!(meshes[0].parts[0].material_index, 0);
        assert_eq!(model.clusters[0].shared_parts[0].clusters, [0, 1]);
        assert_eq!(stats.shared_surfaces, 1);
        assert_eq!(stats.unowned_surfaces, 1);
    }
}
