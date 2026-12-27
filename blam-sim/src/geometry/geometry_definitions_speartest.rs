//! The drawn meshes of a 1999 Halo CE ("Speartest") `mode` tag as a
//! [`MeshReader`]. The form of its parts is
//! [`blam_tags::render_model_speartest`]'s.

use blam_tags::TagStruct;
use blam_tags::render_geometry::{
    GeometryMeshFlags, LevelVertexLayout, MeshFault, MeshLighting, MeshPlan, MeshReader, MeshWriter, TexcoordRounding, VertexIn,
};
use blam_tags::render_model::{MeshVertexType, speartest_mesh_part};
use blam_tags::render_model_speartest::{SpeartestPart, SpeartestPartError};

/// The meshes of a model, one for each of its `geometries`, by the parts.
struct ModelMeshes(Vec<Vec<SpeartestPart>>);

/// The meshes of the `mode` tag at `root`, by geometry.
pub(crate) fn model_mesh_reader_speartest(root: &TagStruct<'_>) -> Result<Box<dyn MeshReader>, SpeartestPartError> {
    let parts = |geometry: &TagStruct<'_>| geometry.elements("parts").iter().map(SpeartestPart::read).collect();
    Ok(Box::new(ModelMeshes(root.elements("geometries").iter().map(parts).collect::<Result<_, _>>()?)))
}

impl MeshReader for ModelMeshes {
    fn mesh_count(&self) -> usize {
        self.0.len()
    }

    fn plan(&self, mesh: usize) -> Option<MeshPlan> {
        let parts = self.0.get(mesh)?;
        let mut first = 0;
        let drawn = parts.iter().map(|part| {
            let count = part.triangles.len() as u32 * 3;
            first += count;
            speartest_mesh_part(part, first - count, count)
        });
        let drawn: Vec<_> = drawn.collect();
        (first > 0).then(|| MeshPlan {
            vertex_type: MeshVertexType::Skinned,
            layout: LevelVertexLayout::Skinned,
            texcoord: TexcoordRounding::None,
            lighting: MeshLighting::Probe,
            flags: GeometryMeshFlags::default(),
            rigid_node: None,
            vertices: parts.iter().map(|part| part.vertices.len() as u32).sum(),
            streams: Vec::new(),
            node_maps: vec![Default::default(); drawn.len()],
            parts: drawn,
            subparts: Vec::new(),
            subpart_lights: Vec::new(),
        })
    }

    fn write(&self, mesh: usize, out: &mut MeshWriter<'_>) -> Result<(), MeshFault> {
        let Some(parts) = self.0.get(mesh) else { return Ok(()) };
        let mut indices = Vec::new();
        let mut first = 0;
        for part in parts {
            indices.extend(part.triangles.iter().flatten().map(|&vertex| first + u32::from(vertex)));
            for (vertex, place) in part.vertices.iter().zip(first..) {
                let mut written = VertexIn {
                    position: vertex.position.to_array(),
                    normal: [vertex.normal.i, vertex.normal.j, vertex.normal.k],
                    texcoord: vertex.texcoord,
                    ..VertexIn::default()
                };
                for (slot, node) in vertex.nodes.iter().enumerate() {
                    if let Some((node, weight)) = node
                        && let Ok(node) = u8::try_from(*node)
                    {
                        written.nodes[slot] = node;
                        written.weights[slot] = *weight;
                    }
                }
                out.vertex(place, &written);
            }
            first += part.vertices.len() as u32;
        }
        out.indices(indices);
        Ok(())
    }
}
