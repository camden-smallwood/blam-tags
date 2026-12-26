//! A Halo 4 face that an animation moves. What the game's compute shader
//! `blendshape_generate` works out for each vertex is worked out here, for one
//! object and mesh at a time: two objects can share a mesh and differ in it.
//!
//! The game's own passes read it as a second vertex stream ([`stream`]). Our
//! shaders have no such vertex stage, and draw vertices that are already moved
//! ([`vertices`]).

use blam_sim::animations::facial_animation::{FacialMorph, FacialSample};
use blam_tags::render_geometry::VertexStream;
use blam_tags::render_geometry::render_geometry::SourceVertices;

use super::render_mesh::MeshDesc;
use super::render_world::WorldRef;

pub(super) fn sample<'a>(world: WorldRef<'a>, mesh: &MeshDesc, slot: u32) -> Option<&'a FacialSample> {
    let geometry = mesh.facial.as_ref()?;
    let object = world.instance(slot).object?;
    let sample = world.objects.facial_sample(object, geometry.mesh_index)?;
    (sample.shapes.vertices_per_shape() == geometry.source.count as usize).then_some(sample)
}

/// The elements of [`VertexStream::Blendshape`] for the mesh's vertices. The
/// game adds them before it decompresses the position, which here is
/// decompressed already.
pub(super) fn stream(mesh: &MeshDesc, sample: &FacialSample) -> Option<Vec<u8>> {
    let source = &mesh.facial.as_ref()?.source;
    let count = mapped_count(mesh.vertices.bytes(), mesh.layout.stride as usize, source)?;
    shapes(count, source, sample.position_scale, |original| sample.morph(original))
}

fn shapes(
    count: usize,
    source: &SourceVertices,
    position_scale: [f32; 3],
    mut morph: impl FnMut(usize) -> Option<FacialMorph>,
) -> Option<Vec<u8>> {
    let mut bytes = Vec::with_capacity(count * VertexStream::Blendshape.table().stride as usize);
    for vertex in 0..count {
        let morph = morph(source.original(vertex)?)?;
        let [x, y, z]: [f32; 3] = std::array::from_fn(|axis| morph.position[axis] * position_scale[axis]);
        let [i, j, k] = morph.normal;
        for value in [x, y, z, morph.tension, i, j, k, morph.stretch] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    Some(bytes)
}

/// The vertices in `base`, if `source` says of each which one it was.
fn mapped_count(base: &[u8], stride: usize, source: &SourceVertices) -> Option<usize> {
    if stride == 0 || !base.len().is_multiple_of(stride) {
        return None;
    }
    let count = base.len() / stride;
    let mapped = if source.indices.is_empty() { source.count as usize } else { source.indices.len() };
    (count == mapped).then_some(count)
}

/// The mesh's vertices with the face as `sample` has it.
pub(super) fn vertices(mesh: &MeshDesc, sample: &FacialSample) -> Option<Vec<u8>> {
    let source = &mesh.facial.as_ref()?.source;
    deform(mesh.vertices.bytes(), mesh.layout.stride as usize, source, sample.position_scale, |original| sample.morph(original))
}

fn deform(
    base: &[u8],
    stride: usize,
    source: &SourceVertices,
    position_scale: [f32; 3],
    mut morph: impl FnMut(usize) -> Option<FacialMorph>,
) -> Option<Vec<u8>> {
    // Halo4World and Halo4Skinned share this prefix. Everything else stays as
    // it is packed: the UVs, the vertex alpha, the tangent's handedness and
    // the bones.
    const POSITION: usize = 0;
    const NORMAL: usize = 16;
    const TANGENT: usize = 48;
    if stride < TANGENT + 16 {
        return None;
    }
    mapped_count(base, stride, source)?;

    let mut deformed = base.to_vec();
    for (index, vertex) in deformed.chunks_exact_mut(stride).enumerate() {
        let morph = morph(source.original(index)?)?;
        let mut position = xyz(vertex, POSITION);
        let mut normal = xyz(vertex, NORMAL);
        let mut tangent = xyz(vertex, TANGENT);
        morph.apply(&mut position, &mut normal, &mut tangent, position_scale);
        for (offset, xyz) in [(POSITION, position), (NORMAL, normal), (TANGENT, tangent)] {
            for (axis, value) in xyz.into_iter().enumerate() {
                write(vertex, offset + 4 * axis, value);
            }
        }
    }
    Some(deformed)
}

fn xyz(bytes: &[u8], offset: usize) -> [f32; 3] {
    std::array::from_fn(|axis| {
        let at = offset + 4 * axis;
        f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
    })
}

fn write(bytes: &mut [u8], offset: usize, value: f32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_draw_instances_use_different_samples_of_the_same_mesh() {
        use std::path::Path;
        use std::sync::Arc;

        use blam_sim::animations::facial_animation::{FacialShapes, FacialWeight};
        use blam_tags::math::RealVector3d;
        use blam_tags::render_geometry::LevelVertexLayout;
        use blam_tags::{TagFieldData, TagFile};

        use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
        use crate::render::render_mesh::FacialGeometry;

        let definition = Path::new(env!("CARGO_MANIFEST_DIR")).join("../definitions/halo4_mcc/pca_animation.json");
        let mut tag = TagFile::new(definition).unwrap();
        {
            let mut root = tag.root_mut();
            let mut field = root.field_mut("mesh data").unwrap();
            let mut meshes = field.as_block_mut().unwrap();
            let index = meshes.add_element();
            let mut mesh = meshes.element_mut(index).unwrap();
            mesh.field_mut("vertices per shape").unwrap().set(TagFieldData::LongInteger(2)).unwrap();
            mesh.field_mut("position scale").unwrap()
                .set(TagFieldData::RealVector3d(RealVector3d { i: 1.0, j: 0.0, k: 0.0 })).unwrap();
        }
        let row = tag.root().elements("mesh data").remove(0);
        let mut shape = [0u8; 32];
        shape[16..18].copy_from_slice(&u16::MAX.to_le_bytes());
        let shapes = Arc::new(FacialShapes::from_packed(&row, &shape).unwrap());

        let layout = VertexLayout::of(LevelVertexLayout::Halo4Skinned);
        let stride = layout.stride as usize;
        let mut mesh = MeshDesc::new(layout, vec![0u8; stride * 2], Vec::<u32>::new(), Vec::new(), Default::default());
        mesh.facial = Some(FacialGeometry { mesh_index: 3, source: SourceVertices { count: 2, indices: [1, 0].into() } });
        let sample = |weight| FacialSample {
            mesh_index: 3,
            shapes: Arc::clone(&shapes),
            weights: vec![FacialWeight { shape: 0, weight }],
            position_scale: [2.0, 3.0, 4.0],
        };
        let first = vertices(&mesh, &sample(1.0)).unwrap();
        let second = vertices(&mesh, &sample(-0.5)).unwrap();
        assert_eq!(xyz(&first, 0), [2.0, 0.0, 0.0]);
        assert_eq!(xyz(&second, 0), [-1.0, 0.0, 0.0]);
        assert_eq!(xyz(&first, stride), [0.0; 3]);
        assert_eq!(xyz(&second, stride), [0.0; 3]);
        assert_eq!(xyz(mesh.vertices.bytes(), 0), [0.0; 3]);

        // The stream holds what is added, so on this mesh of zeros the same.
        let [first, second] = [1.0, -0.5].map(|weight| stream(&mesh, &sample(weight)).unwrap());
        assert_eq!((first.len(), second.len()), (64, 64));
        assert_eq!((xyz(&first, 0), xyz(&second, 0)), ([2.0, 0.0, 0.0], [-1.0, 0.0, 0.0]));
        assert_eq!(xyz(&first, 32), [0.0; 3]);
        mesh.facial = Some(FacialGeometry { mesh_index: 3, source: SourceVertices { count: 3, indices: Vec::new().into() } });
        assert!(stream(&mesh, &sample(1.0)).is_none(), "another number of vertices");
    }

    /// In the order of the mesh's vertices, with tension and stretch behind
    /// the position and the normal.
    #[test]
    fn the_stream_lies_as_its_table_says() {
        let source = SourceVertices { count: 5, indices: [4, 1].into() };
        let face = |original| Some(FacialMorph {
            position: [original as f32, 1.0, -1.0], normal: [0.0, 0.5, 1.0], tension: -0.5, stretch: 0.25,
        });
        let bytes = shapes(2, &source, [2.0, 3.0, 4.0], face).unwrap();
        let floats: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|value| f32::from_le_bytes(*value)).collect();
        assert_eq!(floats, [8.0, 3.0, -4.0, -0.5, 0.0, 0.5, 1.0, 0.25, 2.0, 3.0, -4.0, -0.5, 0.0, 0.5, 1.0, 0.25]);
        let table = VertexStream::Blendshape.table();
        assert_eq!(bytes.len(), 2 * table.stride as usize);
        assert_eq!(table.elements.iter().find(|element| element.semantic == "NORMAL1").map(|element| element.offset), Some(16));
        assert!(shapes(2, &source, [1.0; 3], |_| None).is_none());
    }

    #[test]
    fn model_piece_morphs_in_source_order_before_the_skinning_fields() {
        let stride = 88;
        let mut base = vec![0x39; 3 * stride];
        for vertex in base.chunks_exact_mut(stride) {
            for (offset, values) in [(0, [1.0, 2.0, 3.0]), (16, [0.0, 0.0, 1.0]), (48, [1.0, 0.0, 1.0])] {
                for (axis, value) in values.into_iter().enumerate() {
                    write(vertex, offset + 4 * axis, value);
                }
            }
        }
        let source = SourceVertices { count: 5, indices: [4, 1, 4].into() };
        let scale = [2.0, 3.0, 4.0];
        let face = |original| Some(FacialMorph {
            position: [original as f32, 1.0, -1.0], normal: [0.0, 0.0, 1.0], tension: -0.5, stretch: 0.25,
        });
        let deformed = deform(&base, stride, &source, scale, face).unwrap();
        let at = |vertex: usize, offset| xyz(&deformed[vertex * stride..], offset);
        assert_eq!(at(0, 0), [9.0, 5.0, -1.0]);
        assert_eq!(at(1, 0), [3.0, 5.0, -1.0]);
        assert_eq!(at(2, 0), at(0, 0));
        assert_eq!(at(0, 16), [0.0, 0.0, 2.0]);
        assert_eq!(at(0, 48), [1.0, 0.0, 0.0]);
        assert_eq!(&deformed[12..16], &base[12..16]);
        assert_eq!(&deformed[28..32], &base[28..32]);
        assert_eq!(&deformed[32..48], &base[32..48]);
        assert_eq!(&deformed[60..88], &base[60..88]);
        assert_eq!(xyz(&base, 0), [1.0, 2.0, 3.0]);
        assert!(deform(&base, stride, &source, scale, |_| None).is_none());
    }
}
