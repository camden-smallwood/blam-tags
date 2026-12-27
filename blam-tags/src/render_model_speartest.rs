//! The geometry of a 1999 Halo CE ("Speartest") `mode` tag.
//!
//! Its nodes, regions, permutations and markers are a gbxmodel's, in its
//! conventions. A geometry part differs: instead of whole vertices it holds a
//! block per component, and its indices are strips that each open with their
//! length. Read off the tool's own builder (`toolbeta.exe` 0x40A8C0).

use crate::geometry::strip_to_list;
use crate::math::{RealPoint3d, RealVector3d};
use crate::tag_files::tag_groups::{TagBlock, TagStruct};

/// A vertex of a part, put together from its streams.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeartestVertex {
    /// In world units.
    pub position: RealPoint3d,
    pub normal: RealVector3d,
    /// As stored: V down, as the game samples it.
    pub texcoord: [f32; 2],
    /// One or two nodes of the model and their shares, which sum to 1; a slot
    /// without a node is `None`.
    pub nodes: [Option<(i16, f32)>; 2],
}

/// A part of one of the `geometries`: what one material draws.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpeartestPart {
    /// Into the model's `materials`; -1 for none.
    pub material: i16,
    pub vertices: Vec<SpeartestVertex>,
    /// Wound with the vertices' normals, which the stored strips are not (the
    /// tool turns each triangle round as it reads it). Every index is that of
    /// a vertex.
    pub triangles: Vec<[u16; 3]>,
}

/// Why a part cannot be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpeartestPartError {
    /// The part has no such block.
    MissingField(&'static str),
    /// Its streams do not agree with each other.
    Malformed(String),
}

impl std::fmt::Display for SpeartestPartError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingField(field) => write!(f, "a geometry part is missing required field: {field}"),
            Self::Malformed(why) => write!(f, "{why}"),
        }
    }
}

impl std::error::Error for SpeartestPartError {}

impl SpeartestPart {
    /// An element of a geometry's `parts`.
    pub fn read(part: &TagStruct<'_>) -> Result<Self, SpeartestPartError> {
        let vertices = read_vertices(part)?;
        let mut triangles = Vec::new();
        for (a, b, c) in read_strips(part)? {
            if let Some(index) = [a, b, c].into_iter().find(|&index| usize::from(index) >= vertices.len()) {
                return Err(malformed(format!("a strip names vertex {index} of a part's {}", vertices.len())));
            }
            triangles.push([a, c, b]);
        }
        Ok(Self { material: part.read_int_any("material").unwrap_or(-1) as i16, vertices, triangles })
    }

    /// The mean of its vertices' positions; the origin when it has none.
    pub fn center(&self) -> RealPoint3d {
        let count = self.vertices.len().max(1) as f32;
        let sum = self.vertices.iter().fold([0.0f32; 3], |sum, vertex| {
            let RealPoint3d { x, y, z } = vertex.position;
            [sum[0] + x, sum[1] + y, sum[2] + z]
        });
        let [x, y, z] = sum.map(|axis| axis / count);
        RealPoint3d { x, y, z }
    }

    /// The node most of its vertices' weight is on, lowest first among equals.
    pub fn main_node(&self) -> i16 {
        let mut totals = std::collections::BTreeMap::<i16, f32>::new();
        for (node, weight) in self.vertices.iter().flat_map(|vertex| vertex.nodes.into_iter().flatten()) {
            *totals.entry(node).or_default() += weight;
        }
        let first = (0, 0.0);
        totals.into_iter().fold(first, |most, node| if node.1 > most.1 { node } else { most }).0
    }
}

fn malformed(why: String) -> SpeartestPartError {
    SpeartestPartError::Malformed(why)
}

fn stream<'a>(part: &TagStruct<'a>, name: &'static str) -> Result<TagBlock<'a>, SpeartestPartError> {
    part.field(name).and_then(|field| field.as_block()).ok_or(SpeartestPartError::MissingField(name))
}

/// `vertex groups` runs through the vertices in order, giving each run its one
/// or two nodes; `weights` has an entry for every vertex with a second node,
/// and it is that node's share.
fn read_vertices(part: &TagStruct<'_>) -> Result<Vec<SpeartestVertex>, SpeartestPartError> {
    let points = stream(part, "points")?;
    let normals = stream(part, "normals")?;
    let uvs = stream(part, "texture uvs")?;
    let weights = stream(part, "weights")?;
    let mut weights = weights.iter().map(|weight| weight.read_real("weight").unwrap_or(0.0));

    let mut out = Vec::with_capacity(points.len());
    for group in stream(part, "vertex groups")?.iter() {
        let node = group.read_int_any("node index").unwrap_or(-1) as i16;
        let secondary = group.read_int_any("secondary node index").unwrap_or(-1) as i16;
        for _ in 0..group.read_int_any("vertex count").unwrap_or(0) {
            let at = out.len();
            let (Some(point), Some(normal), Some(uv)) = (points.element(at), normals.element(at), uvs.element(at)) else {
                return Err(malformed(format!("a part's vertex groups name more vertices than its {} points", points.len())));
            };
            let nodes = if secondary < 0 {
                [Some((node, 1.0)), None]
            } else {
                let weight = weights
                    .next()
                    .ok_or_else(|| malformed("a part has fewer weights than vertices on two nodes".to_owned()))?;
                [Some((node, 1.0 - weight)), Some((secondary, weight))]
            };
            out.push(SpeartestVertex {
                position: point.read_point3d("point"),
                normal: normal.read_vec3("vector"),
                texcoord: [uv.read_real("u").unwrap_or(0.0), uv.read_real("v").unwrap_or(0.0)],
                nodes,
            });
        }
    }
    Ok(out)
}

/// A part's strips as triangles in stored order: each strip is its length,
/// then its indices.
fn read_strips(part: &TagStruct<'_>) -> Result<Vec<(u16, u16, u16)>, SpeartestPartError> {
    let indices: Vec<u16> = stream(part, "triangle strip vertex indices")?
        .iter()
        .map(|index| index.read_int_any("index").map_or(u16::MAX, |index| index as u16))
        .collect();
    let mut out = Vec::new();
    let mut rest = indices.as_slice();
    while let Some((&length, tail)) = rest.split_first() {
        let Some((strip, after)) = tail.split_at_checked(usize::from(length)).filter(|_| length > 2) else {
            return Err(malformed(format!("a strip of {length} indices with {} left", tail.len())));
        };
        out.extend(strip_to_list(strip));
        rest = after;
    }
    Ok(out)
}
