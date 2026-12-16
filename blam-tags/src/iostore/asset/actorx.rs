//! Minimal ActorX PSK/PSKX writer for decoded Unreal render meshes.
//!
//! The layout follows the public ActorX chunk format used by Unreal tooling.
//! PSK uses `FACE0000` (16-bit wedge indices); PSKX uses `FACE3200` so large
//! cooked meshes are never truncated.

use std::io::Write;

use anyhow::{Result, bail};

use super::skeletal_mesh::{SkelBone, SkelVertex, SkeletalMesh};
use super::static_mesh::{StaticMesh, StaticVertex};
use crate::iostore::bake::{UE_CM_TO_JMS, is_degenerate_triangle, ue_normal_to_jms, ue_point_to_jms};
use crate::jms::{JmsFile, JmsMaterial, JmsNode, JmsTriangle, JmsVertex, ue_bind_world};
use crate::math::matrix_math::Matrix4;
use crate::math::{RealPoint2d, RealPoint3d, RealQuaternion};

const PSK_VERSION: i32 = 20_220_723;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActorXFormat {
    Psk,
    Pskx,
}

#[derive(Clone, Copy)]
struct Section {
    material: u8,
    first_index: usize,
    index_count: usize,
}

pub fn write_skeletal_mesh<W: Write>(
    mesh: &SkeletalMesh,
    material_names: &[String],
    format: ActorXFormat,
    writer: &mut W,
) -> Result<()> {
    let sections = mesh
        .sections
        .iter()
        .enumerate()
        .map(|(index, section)| Section {
            material: u8::try_from(index).unwrap_or(u8::MAX),
            first_index: section.base_index as usize,
            index_count: section.num_triangles as usize * 3,
        })
        .collect::<Vec<_>>();
    let materials = mesh
        .sections
        .iter()
        .map(|section| {
            material_names
                .get(section.material_index as usize)
                .cloned()
                .unwrap_or_else(|| format!("material_{}", section.material_index))
        })
        .collect::<Vec<_>>();
    // SkelVertex retains the raw Unreal UV convention, which is what ActorX
    // stores (its importers flip V themselves) — same as `write_static_mesh`.
    let streams = VertexStreams { vertices: &mesh.vertices, indices: &mesh.indices };
    write_common(writer, streams, &sections, &materials, Some(mesh), format)
}

pub fn write_static_mesh<W: Write>(
    mesh: &StaticMesh,
    material_names: &[String],
    format: ActorXFormat,
    writer: &mut W,
) -> Result<()> {
    let sections = [Section {
        material: 0,
        first_index: 0,
        index_count: mesh.indices.len(),
    }];
    let materials = vec![
        material_names
            .first()
            .cloned()
            .unwrap_or_else(|| "material_0".to_owned()),
    ];
    // StaticVertex retains the raw Unreal UV convention.
    let streams = VertexStreams { vertices: &mesh.vertices, indices: &mesh.indices };
    write_common(writer, streams, &sections, &materials, None, format)
}

/// Convert a cooked Unreal skeletal mesh to a standalone modern JMS scene,
/// using the mesh's own reference skeleton and bind pose.
pub fn skeletal_mesh_to_jms(mesh: &SkeletalMesh, material_names: &[String]) -> JmsFile {
    let mirror = Matrix4 {
        m: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };
    let nodes = ue_bind_world(&mesh.bones)
        .iter()
        .zip(&mesh.bones)
        .map(|(world, bone)| {
            let (mut translation, rotation, _) = (mirror * *world * mirror).decompose();
            translation.x *= UE_CM_TO_JMS;
            translation.y *= UE_CM_TO_JMS;
            translation.z *= UE_CM_TO_JMS;
            JmsNode {
                name: bone.name.clone(),
                parent: bone.parent.clamp(-1, i16::MAX as i32) as i16,
                rotation,
                translation,
            }
        })
        .collect();
    let mut material_indices = mesh
        .sections
        .iter()
        .map(|section| section.material_index)
        .collect::<Vec<_>>();
    material_indices.sort_unstable();
    material_indices.dedup();
    let materials = material_indices
        .iter()
        .enumerate()
        .map(|(slot, &index)| JmsMaterial {
            name: material_names
                .get(index as usize)
                .cloned()
                .unwrap_or_else(|| format!("material_{index}")),
            material_name: format!("({}) default mesh", slot + 1),
        })
        .collect::<Vec<_>>();
    let slots = material_indices
        .iter()
        .enumerate()
        .map(|(slot, &index)| (index, slot as i32))
        .collect::<std::collections::HashMap<_, _>>();
    let vertices = mesh
        .vertices
        .iter()
        .map(|vertex| JmsVertex {
            position: ue_point_to_jms(vertex.position),
            normal: ue_normal_to_jms(vertex.normal),
            tangent: None,
            binormal: None,
            node_sets: vertex
                .influences
                .iter()
                .map(|influence| {
                    (
                        influence.bone.min(i16::MAX as u16) as i16,
                        influence.weight,
                    )
                })
                .collect(),
            // Unreal and the Halo engines both store V downward from a top-left
            // origin; JMS is the odd one out, so every JMS writer here flips it
            // (see `static_mesh_to_jms` and the classic `read_*_vertex` paths).
            uvs: vec![RealPoint2d {
                x: vertex.uv[0],
                y: 1.0 - vertex.uv[1],
            }],
            color: None,
        })
        .collect();
    let mut triangles = Vec::new();
    for section in &mesh.sections {
        let material = slots.get(&section.material_index).copied().unwrap_or(0);
        let start = section.base_index as usize;
        let end = start
            .saturating_add(section.num_triangles as usize * 3)
            .min(mesh.indices.len());
        let indices = mesh.indices.get(start.min(mesh.indices.len())..end).unwrap_or_default();
        for triangle in indices.as_chunks::<3>().0.iter() {
            if is_writable_face(triangle, mesh.vertices.len()) {
                triangles.push(JmsTriangle {
                    material,
                    v: [triangle[0], triangle[1], triangle[2]],
                    region: 0,
                });
            }
        }
    }
    JmsFile {
        nodes,
        materials,
        vertices,
        triangles,
        ..Default::default()
    }
}

/// Convert a cooked Unreal static mesh to a rigid standalone modern JMS scene.
pub fn static_mesh_to_jms(mesh: &StaticMesh, material_names: &[String]) -> JmsFile {
    let nodes = vec![JmsNode {
        name: "root".to_owned(),
        parent: -1,
        rotation: RealQuaternion {
            i: 0.0,
            j: 0.0,
            k: 0.0,
            w: 1.0,
        },
        translation: RealPoint3d {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        },
    }];
    let materials = vec![JmsMaterial {
        name: material_names
            .first()
            .cloned()
            .unwrap_or_else(|| "material_0".to_owned()),
        material_name: "(1) default mesh".to_owned(),
    }];
    let vertices = mesh
        .vertices
        .iter()
        .map(|vertex| JmsVertex {
            position: ue_point_to_jms(vertex.position),
            normal: ue_normal_to_jms(vertex.normal),
            tangent: None,
            binormal: None,
            node_sets: vec![(0, 1.0)],
            uvs: vec![RealPoint2d {
                x: vertex.uv[0],
                y: 1.0 - vertex.uv[1],
            }],
            color: None,
        })
        .collect();
    let triangles = mesh
        .indices
        .as_chunks::<3>().0.iter()
        .filter(|triangle| is_writable_face(triangle, mesh.vertices.len()))
        .map(|triangle| JmsTriangle {
            material: 0,
            v: [triangle[0], triangle[1], triangle[2]],
            region: 0,
        })
        .collect();
    JmsFile {
        nodes,
        materials,
        vertices,
        triangles,
        ..Default::default()
    }
}

/// A wedge as ActorX writes it: a position, a normal and one UV in Unreal's
/// own convention, read straight off the decoded mesh's vertex.
trait Wedge {
    fn position(&self) -> [f32; 3];
    fn normal(&self) -> [f32; 3];
    fn uv(&self) -> [f32; 2];
}

impl Wedge for SkelVertex {
    fn position(&self) -> [f32; 3] {
        self.position
    }
    fn normal(&self) -> [f32; 3] {
        self.normal
    }
    fn uv(&self) -> [f32; 2] {
        self.uv
    }
}

impl Wedge for StaticVertex {
    fn position(&self) -> [f32; 3] {
        self.position
    }
    fn normal(&self) -> [f32; 3] {
        self.normal
    }
    fn uv(&self) -> [f32; 2] {
        self.uv
    }
}

/// A mesh's wedges (one vertex each) and its triangle-list indices, as
/// [`write_common`] takes them.
struct VertexStreams<'a, V> {
    vertices: &'a [V],
    indices: &'a [u32],
}

// By hand: a derive would ask `V: Copy`, and the streams only borrow `V`.
impl<V> Clone for VertexStreams<'_, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V> Copy for VertexStreams<'_, V> {}

/// Write an ActorX file. A skeletal mesh brings its bones and influences;
/// without one the skeleton and weights chunks are empty.
fn write_common<W: Write, V: Wedge>(
    writer: &mut W,
    streams: VertexStreams<'_, V>,
    sections: &[Section],
    material_names: &[String],
    skeletal: Option<&SkeletalMesh>,
    format: ActorXFormat,
) -> Result<()> {
    let VertexStreams { vertices, indices } = streams;
    let bones: &[SkelBone] = skeletal.map_or(&[], |mesh| &mesh.bones);
    if format == ActorXFormat::Psk && vertices.len() > u16::MAX as usize + 1 {
        bail!(
            "mesh has {} wedges; PSK supports at most 65536, choose PSKX",
            vertices.len()
        );
    }
    if sections.len() > u8::MAX as usize + 1 {
        bail!(
            "mesh has too many material sections for ActorX ({})",
            sections.len()
        );
    }

    chunk(writer, "ACTRHEAD", PSK_VERSION, 0, 0)?;
    chunk(writer, "PNTS0000", 0, 12, vertices.len())?;
    for vertex in vertices {
        let [x, y, z] = vertex.position();
        floats(writer, &[x, -y, z])?;
    }

    let mut wedge_material = vec![0u8; vertices.len()];
    for section in sections {
        let end = section
            .first_index
            .saturating_add(section.index_count)
            .min(indices.len());
        for &index in indices.get(section.first_index.min(indices.len())..end).unwrap_or_default() {
            if let Some(material) = wedge_material.get_mut(index as usize) {
                *material = section.material;
            }
        }
    }
    chunk(writer, "VTXW0000", 0, 16, vertices.len())?;
    for (index, vertex) in vertices.iter().enumerate() {
        writer.write_all(&(index as i32).to_le_bytes())?;
        floats(writer, &vertex.uv())?;
        writer.write_all(&[wedge_material.get(index).copied().unwrap_or(0), 0])?;
        writer.write_all(&0i16.to_le_bytes())?;
    }

    let faces = sections
        .iter()
        .flat_map(|section| {
            let end = section
                .first_index
                .saturating_add(section.index_count)
                .min(indices.len());
            indices
                .get(section.first_index.min(indices.len())..end)
                .unwrap_or_default()
                .as_chunks::<3>().0.iter()
                .filter(move |face| is_writable_face(face, vertices.len()))
                .map(move |face| ([face[1], face[0], face[2]], section.material))
        })
        .collect::<Vec<_>>();
    match format {
        ActorXFormat::Psk => {
            chunk(writer, "FACE0000", 0, 12, faces.len())?;
            for (face, material) in &faces {
                for index in face {
                    writer.write_all(&(*index as u16).to_le_bytes())?;
                }
                writer.write_all(&[*material, 0])?;
                writer.write_all(&1u32.to_le_bytes())?;
            }
        }
        ActorXFormat::Pskx => {
            chunk(writer, "FACE3200", 0, 18, faces.len())?;
            for (face, material) in &faces {
                for index in face {
                    writer.write_all(&index.to_le_bytes())?;
                }
                writer.write_all(&[*material, 0])?;
                writer.write_all(&1u32.to_le_bytes())?;
            }
        }
    }

    chunk(writer, "MATT0000", 0, 88, material_names.len())?;
    for (index, name) in material_names.iter().enumerate() {
        fixed_string(writer, name, 64)?;
        writer.write_all(&(index as i32).to_le_bytes())?;
        writer.write_all(&0u32.to_le_bytes())?;
        writer.write_all(&0i32.to_le_bytes())?;
        writer.write_all(&0u32.to_le_bytes())?;
        writer.write_all(&0i32.to_le_bytes())?;
        writer.write_all(&0i32.to_le_bytes())?;
    }

    chunk(writer, "VTXNORMS", 0, 12, vertices.len())?;
    for normal in vertices.iter().map(Wedge::normal) {
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
            .sqrt()
            .max(1.0e-8);
        floats(
            writer,
            &[normal[0] / length, -normal[1] / length, normal[2] / length],
        )?;
    }

    chunk(writer, "REFSKELT", 0, 120, bones.len())?;
    for (index, bone) in bones.iter().enumerate() {
        fixed_string(writer, &bone.name, 64)?;
        writer.write_all(&0u32.to_le_bytes())?;
        let children = bones
            .iter()
            .filter(|candidate| candidate.parent == index as i32)
            .count();
        writer.write_all(&(children as i32).to_le_bytes())?;
        writer.write_all(&bone.parent.to_le_bytes())?;
        let mut rotation = bone.rest_rotation;
        rotation[1] = -rotation[1];
        if index == 0 {
            rotation[3] = -rotation[3];
        }
        floats(writer, &rotation)?;
        floats(
            writer,
            &[
                bone.rest_translation[0],
                -bone.rest_translation[1],
                bone.rest_translation[2],
            ],
        )?;
        floats(writer, &[1.0, 1.0, 1.0, 1.0])?;
    }

    let influence_count = skeletal
        .map(|mesh| {
            mesh.vertices
                .iter()
                .map(|vertex| vertex.influences.len())
                .sum()
        })
        .unwrap_or(0);
    chunk(writer, "RAWWEIGHTS", 0, 12, influence_count)?;
    if let Some(mesh) = skeletal {
        for (point, vertex) in mesh.vertices.iter().enumerate() {
            for influence in &vertex.influences {
                writer.write_all(&influence.weight.to_le_bytes())?;
                writer.write_all(&(point as i32).to_le_bytes())?;
                writer.write_all(&(influence.bone as i32).to_le_bytes())?;
            }
        }
    }
    Ok(())
}

/// Whether a face can be written: every corner names a vertex that exists,
/// and no two corners are the same (a degenerate face draws nothing).
fn is_writable_face(face: &[u32; 3], vertex_count: usize) -> bool {
    face.iter().all(|&index| (index as usize) < vertex_count) && !is_degenerate_triangle(face)
}

fn chunk<W: Write>(
    writer: &mut W,
    id: &str,
    type_flag: i32,
    size: usize,
    count: usize,
) -> Result<()> {
    fixed_string(writer, id, 20)?;
    writer.write_all(&type_flag.to_le_bytes())?;
    writer.write_all(&(size as i32).to_le_bytes())?;
    writer.write_all(&(count as i32).to_le_bytes())?;
    Ok(())
}

fn fixed_string<W: Write>(writer: &mut W, value: &str, length: usize) -> Result<()> {
    let mut bytes = vec![0u8; length];
    let source = value.as_bytes();
    let count = source.len().min(length.saturating_sub(1));
    for (to, from) in bytes.iter_mut().zip(source).take(count) {
        *to = *from;
    }
    writer.write_all(&bytes)?;
    Ok(())
}

fn floats<W: Write>(writer: &mut W, values: &[f32]) -> Result<()> {
    for value in values {
        writer.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iostore::asset::skeletal_mesh::{Influence, SkelSection};

    /// A face is written when every corner exists and no corner repeats.
    #[test]
    fn a_face_is_writable_only_when_in_range_and_not_degenerate() {
        assert!(is_writable_face(&[0, 1, 2], 3));
        assert!(!is_writable_face(&[0, 1, 3], 3));
        for degenerate in [[0, 0, 1], [0, 1, 1], [1, 0, 1]] {
            assert!(is_degenerate_triangle(&degenerate));
            assert!(!is_writable_face(&degenerate, 3));
        }
    }

    fn sample() -> SkeletalMesh {
        SkeletalMesh {
            bones: vec![SkelBone {
                name: "root".to_owned(),
                parent: -1,
                rest_rotation: [0.0, 0.0, 0.0, 1.0],
                rest_translation: [0.0; 3],
            }],
            sections: vec![SkelSection {
                material_index: 0,
                base_index: 0,
                num_triangles: 1,
                base_vertex: 0,
                num_vertices: 3,
                bone_map: vec![0],
            }],
            indices: vec![0, 1, 2],
            vertices: (0..3)
                .map(|index| SkelVertex {
                    position: [index as f32, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0; 2],
                    influences: vec![Influence {
                        bone: 0,
                        weight: 1.0,
                    }],
                })
                .collect(),
        }
    }

    #[test]
    fn psk_and_pskx_choose_the_expected_face_chunk() {
        for (format, expected) in [
            (ActorXFormat::Psk, b"FACE0000"),
            (ActorXFormat::Pskx, b"FACE3200"),
        ] {
            let mut bytes = Vec::new();
            write_skeletal_mesh(&sample(), &[], format, &mut bytes).unwrap();
            assert!(
                bytes
                    .windows(expected.len())
                    .any(|window| window == expected)
            );
            assert!(bytes.windows(10).any(|window| window == b"RAWWEIGHTS"));
        }
    }

    /// A character extracted from Campaign Evolved is one JMS built from both
    /// converters — skeletal body plus bone-attached static armour — so the two
    /// have to agree on which way V runs. They didn't: the skeletal side passed
    /// Unreal's V through and the static side flipped it, leaving one JMS whose
    /// islands sat in `[-1, 1]` for the body and `[0, 2]` for the armour.
    #[test]
    fn both_jms_converters_flip_v_the_same_way() {
        let mut skeletal = sample();
        skeletal.vertices[0].uv = [0.25, 0.75];
        let from_skeletal = skeletal_mesh_to_jms(&skeletal, &[]);

        let static_mesh = StaticMesh {
            indices: vec![0, 1, 2],
            vertices: (0..3)
                .map(|index| crate::iostore::asset::static_mesh::StaticVertex {
                    position: [index as f32, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.25, 0.75],
                })
                .collect(),
        };
        let from_static = static_mesh_to_jms(&static_mesh, &[]);

        // JMS runs V upward, so Unreal's 0.75 lands at 0.25.
        assert_eq!(from_skeletal.vertices[0].uvs[0].y, 0.25);
        assert_eq!(from_static.vertices[0].uvs[0].y, 0.25);
        assert_eq!(from_skeletal.vertices[0].uvs[0].x, 0.25);
        assert_eq!(from_static.vertices[0].uvs[0].x, 0.25);
    }

    /// ActorX is the mirror case: it keeps Unreal's convention, and there too
    /// the two converters have to agree.
    #[test]
    fn both_actorx_writers_keep_unreal_v() {
        let mut skeletal = sample();
        skeletal.vertices[0].uv = [0.25, 0.75];
        let mut bytes = Vec::new();
        write_skeletal_mesh(&skeletal, &[], ActorXFormat::Pskx, &mut bytes).unwrap();
        // VTXW0000 wedges are [i32 point index, f32 u, f32 v, ...]; the first
        // wedge's V follows the 32-byte chunk header and its 4-byte index.
        let at = bytes
            .windows(8)
            .position(|window| window == b"VTXW0000")
            .expect("wedge chunk")
            + 32
            + 4;
        let u = f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let v = f32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap());
        assert_eq!((u, v), (0.25, 0.75));
    }


    #[test]
    fn a_triangle_naming_a_missing_vertex_is_left_out_of_the_jms() {
        let mut skeletal = sample();
        skeletal.indices = vec![0, 1, 7];
        assert!(skeletal_mesh_to_jms(&skeletal, &[]).triangles.is_empty());

        let static_mesh = StaticMesh {
            indices: vec![0, 1, 7],
            vertices: (0..3)
                .map(|index| crate::iostore::asset::static_mesh::StaticVertex {
                    position: [index as f32, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0; 2],
                })
                .collect(),
        };
        assert!(static_mesh_to_jms(&static_mesh, &[]).triangles.is_empty());
    }
}
