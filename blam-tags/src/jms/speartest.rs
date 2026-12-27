//! The render JMS of a 1999 Halo CE ("Speartest") `mode` tag.
//!
//! Nodes, regions, permutations and markers are a gbxmodel's, in its
//! conventions; the geometry's own form is
//! [`render_model_speartest`](crate::render_model_speartest)'s.

use crate::math::RealPoint2d;
use crate::geometry::SCALE;
use crate::render_model_speartest::{SpeartestPart, SpeartestPartError, SpeartestVertex};
use crate::tag_files::tag_groups::TagStruct;
use crate::TagFile;

use super::markers::read_gbxmodel_permutation_markers;
use super::nodes::{chain_local_to_world, read_nodes};
use super::{JmsError, JmsFile, JmsMaterial, JmsTriangle, JmsVertex};

/// The levels of detail a permutation can name a geometry for, best first.
const LEVELS: [&str; 5] = ["super high", "high", "medium", "low", "super low"];

/// The permutations named `permutation` (one per region at most), or every
/// one when `None`, at the best level of detail each has.
pub(super) fn model_permutation(tag: &TagFile, permutation: Option<&str>) -> Result<JmsFile, JmsError> {
    let root = tag.root();
    let block = |name: &'static str| {
        root.field(name).and_then(|field| field.as_block()).ok_or(JmsError::MissingField(name))
    };
    let (materials, regions, geometries) = (block("materials")?, block("regions")?, block("geometries")?);

    // As in a gbxmodel, `default rotation` is the inverse of the bind rotation.
    let mut nodes = read_nodes(&root)?;
    for node in &mut nodes {
        node.rotation = node.rotation.conjugate();
    }

    let mut jms = JmsFile {
        nodes: chain_local_to_world(&nodes),
        materials: materials
            .iter()
            .map(|material| JmsMaterial {
                name: material.read_string("name").unwrap_or_default(),
                material_name: "<none>".to_owned(),
            })
            .collect(),
        regions: regions.iter().map(|region| region.read_string("name").unwrap_or_default()).collect(),
        ..Default::default()
    };

    for (region_index, region) in regions.iter().enumerate() {
        let Some(permutations) = region.field("permutations").and_then(|field| field.as_block()) else { continue };
        for perm in permutations.iter() {
            if permutation.is_some_and(|want| perm.read_string("name").unwrap_or_default() != want) {
                continue;
            }
            read_gbxmodel_permutation_markers(&perm, &mut jms.markers);
            let geometry = LEVELS.iter().find_map(|level| {
                let index = usize::try_from(perm.read_int_any(level)?).ok()?;
                geometries.element(index)
            });
            let parts = geometry.as_ref().and_then(|geometry| geometry.field("parts")).and_then(|field| field.as_block());
            for part in parts.iter().flat_map(|parts| parts.iter()) {
                read_part(&part, region_index as i32, &mut jms)?;
            }
        }
    }
    Ok(jms)
}

/// Append a part's triangles, each with three vertices of its own.
fn read_part(part: &TagStruct<'_>, region: i32, jms: &mut JmsFile) -> Result<(), JmsError> {
    let part = SpeartestPart::read(part)?;
    for triangle in &part.triangles {
        let base = jms.vertices.len() as u32;
        jms.vertices.extend(triangle.map(|index| jms_vertex(&part.vertices[usize::from(index)])));
        jms.triangles.push(JmsTriangle { material: i32::from(part.material), v: [base, base + 1, base + 2], region });
    }
    Ok(())
}

fn jms_vertex(vertex: &SpeartestVertex) -> JmsVertex {
    let [u, v] = vertex.texcoord;
    JmsVertex {
        position: vertex.position * SCALE,
        normal: vertex.normal,
        tangent: None,
        binormal: None,
        node_sets: vertex.nodes.into_iter().flatten().collect(),
        uvs: vec![RealPoint2d { x: u, y: 1.0 - v }],
        color: None,
    }
}

impl From<SpeartestPartError> for JmsError {
    fn from(error: SpeartestPartError) -> Self {
        match error {
            SpeartestPartError::MissingField(field) => Self::MissingField(field),
            SpeartestPartError::Malformed(why) => Self::Unsupported(why),
        }
    }
}
