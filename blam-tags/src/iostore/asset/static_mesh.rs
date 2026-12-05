//! Reader for cooked UE5 `UStaticMesh` render geometry inside IoStore packages
//! — positions, normals, UVs, and triangle indices — for the highest LOD.
//! Campaign Evolved (UE 5.5.4) layout.
//!
//! Like [`super::skeletal_mesh`], we ANCHOR on a recognizable structure rather
//! than decode the unversioned property block: an `FStaticMeshLODResources`
//! begins its vertex data with an `FPositionVertexBuffer`, whose header is a
//! distinctive `[Stride=12][NumVertices][ElementSize=12][Num=NumVertices]` run
//! followed by `NumVertices` finite XYZ floats. From that anchor the cooked
//! buffer order is deterministic:
//! `Position → StaticMeshVertexBuffer(tangents+UVs) → Color → IndexBuffer`.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::{bail, Result};

use super::vertex_buffers::{read_position_buffer, MeshReader, TangentUvBuffer};
use crate::io::slice;
use crate::io::Endian;

/// One vertex of a static render mesh.
#[derive(Debug, Clone)]
pub struct StaticVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// First UV set (V flipped to the classic-tools convention is left to the
    /// caller; this is the raw UE UV).
    pub uv: [f32; 2],
}

/// The parsed highest-LOD static render mesh.
#[derive(Debug)]
pub struct StaticMesh {
    /// Triangle indices into `vertices`.
    pub indices: Vec<u32>,
    pub vertices: Vec<StaticVertex>,
}

fn i32_at(b: &[u8], o: usize) -> Option<i32> {
    slice::i32_at(b, o, Endian::Le).ok()
}

/// Find an `FPositionVertexBuffer` header: `[12][N][12][N]` with `N` a plausible
/// vertex count and the first few XYZ floats finite and in a sane range. Returns
/// the offset of the `Stride` field (buffer start). Scans from `from`.
fn find_position_buffer(b: &[u8], from: usize) -> Option<usize> {
    let mut o = from;
    while o.saturating_add(16) < b.len() {
        if i32_at(b, o) == Some(12) && i32_at(b, o + 8) == Some(12)
            && let (Some(n1), Some(n2)) = (i32_at(b, o + 4), i32_at(b, o + 12))
                && n1 == n2 && (1..=4_000_000).contains(&n1) {
                    let n = n1 as usize;
                    // Need N*12 bytes of data after the 16-byte header.
                    if slice::table_end(o + 16, n, 12, b.len()).is_ok() {
                        // Sanity: first up-to-8 floats finite and within ±1e6.
                        let sane = (0..(n.min(8) * 3)).all(|i| {
                            slice::f32_at(b, o + 16 + i * 4, Endian::Le)
                                .is_ok_and(|f| f.is_finite() && f.abs() < 1.0e6)
                        });
                        if sane {
                            return Some(o);
                        }
                    }
                }
        o += 1;
    }
    None
}

impl StaticMesh {
    /// Parse the highest LOD from a `UStaticMesh` export body. `header_size` is
    /// `FZenPackageSummary::header_size` (export data start).
    pub fn from_package(package_bytes: &[u8], header_size: usize) -> Result<Self> {
        let body = package_bytes
            .get(header_size..)
            .ok_or_else(|| anyhow::anyhow!("header_size past end"))?;

        // Try successive position-buffer anchors until one yields a mesh whose
        // buffers cross-check (guards against a stray 12/N/12/N in properties).
        let mut from = 0usize;
        let mut last_err = anyhow::anyhow!("no FPositionVertexBuffer anchor");
        while let Some(anchor) = find_position_buffer(body, from) {
            match Self::read_from(body, anchor) {
                Ok(m) => return Ok(m),
                Err(e) => {
                    last_err = e;
                    from = anchor + 1;
                }
            }
        }
        Err(last_err)
    }

    /// Prefer the full-resolution **Nanite** geometry when the package has it
    /// and its `.ubulk` bulk data is available; otherwise fall back to the
    /// coarse `FStaticMeshLODResources` reader ([`Self::from_package`]).
    ///
    /// CE static meshes are Nanite: the classic LOD holds only a ~1% decimated
    /// fallback, so faithful extraction needs this path. Decoding is heavy
    /// (~1s and hundreds of thousands of triangles for large meshes), so
    /// callers that only need a light preview should use [`Self::from_package`].
    pub fn from_package_preferring_nanite(
        package_bytes: &[u8],
        header_size: usize,
        ubulk: Option<&[u8]>,
    ) -> Result<Self> {
        if let Some(ubulk) = ubulk
            && let Some(res) = super::nanite::NaniteResources::parse(package_bytes, header_size) {
                let mesh = super::nanite::decode_nanite(package_bytes, ubulk, &res);
                if !mesh.triangles.is_empty() && mesh.unresolved_vertices == 0 && mesh.missing_pages == 0 {
                    return Ok(Self::from_nanite(&mesh));
                }
            }
        Self::from_package(package_bytes, header_size)
    }

    /// Convert a decoded [`super::nanite::NaniteMesh`] into a `StaticMesh`.
    pub fn from_nanite(mesh: &super::nanite::NaniteMesh) -> Self {
        let mut vertices: Vec<StaticVertex> = mesh.positions.iter().enumerate()
            .map(|(i, &position)| StaticVertex {
                position,
                normal: *mesh.normals.get(i).unwrap_or(&[0.0; 3]),
                uv: *mesh.uvs.get(i).unwrap_or(&[0.0; 2]),
            })
            .collect();
        // Only triangles whose corners are vertices of this mesh: the indices
        // come from a byte-scanned Nanite page, and the repairs below index
        // the vertex list by them.
        let mut indices = mesh
            .triangles
            .iter()
            .filter(|triangle| triangle.iter().all(|&i| (i as usize) < vertices.len()))
            .flatten()
            .copied()
            .collect();
        repair_nanite_triangular_holes(&vertices, &mut indices);
        split_nanite_negative_uv_wraps(&mut vertices, &mut indices);
        for triangle in indices.as_chunks_mut::<3>().0.iter_mut() {
            let oriented = orient_nanite_triangle(
                &vertices,
                [triangle[0], triangle[1], triangle[2]],
            );
            triangle.copy_from_slice(&oriented);
        }
        Self { indices, vertices }
    }

    fn read_from(body: &[u8], anchor: usize) -> Result<Self> {
        let mut r = MeshReader::new(body, anchor, "static mesh");

        // FPositionVertexBuffer, then FStaticMeshVertexBuffer (tangents + UVs).
        let positions = read_position_buffer(&mut r)?;
        let pos_count = positions.len();
        let tangents_uvs = TangentUvBuffer::read(&mut r)?;
        // The decoders read exactly these shapes: two FPackedNormals (8) or
        // two FPackedRGBA16Ns (16), and half or full float UVs. Anything else
        // is a false anchor, refused here so the caller tries the next one,
        // rather than decoded past the end of the buffer.
        let TangentUvBuffer { num_uv, high_tangent, tan_elem, tan_count, uv_elem, uv_count, .. } = tangents_uvs;
        let want_tan_elem = if high_tangent { 16 } else { 8 };
        if tan_count != pos_count || tan_elem != want_tan_elem {
            bail!("tangent buffer mismatch (count {tan_count} vs {pos_count}, elem {tan_elem})");
        }
        if Some(uv_count) != pos_count.checked_mul(num_uv.max(1)) || !matches!(uv_elem, 4 | 8) {
            bail!("uv buffer mismatch (count {uv_count}, verts {pos_count}, numUV {num_uv})");
        }

        // FColorVertexBuffer: strip(2) + Stride + NumVertices; bulk only if non-empty.
        r.skip(2)?;
        let _col_stride = r.i32()?;
        let col_num = r.i32()?;
        if col_num > 0 {
            let ce = r.count("color element size")?;
            let cc = r.count("color count")?;
            r.take_n(cc, ce)?;
        }

        // FRawStaticIndexBuffer IndexBuffer: bool b32Bit + bulk [elem, count, data].
        let indices = read_index_buffer(&mut r, pos_count)?;

        // Assemble vertices.
        let mut vertices = Vec::with_capacity(pos_count);
        for (v, &position) in positions.iter().enumerate() {
            let normal = tangents_uvs
                .normal(v)
                .ok_or_else(|| anyhow::anyhow!("vertex {v} past the tangent buffer"))?;
            let uv = v
                .checked_mul(num_uv.max(1))
                .and_then(|item| tangents_uvs.uv(item))
                .ok_or_else(|| anyhow::anyhow!("vertex {v} past the UV buffer"))?;
            vertices.push(StaticVertex { position, normal, uv });
        }
        Ok(StaticMesh { indices, vertices })
    }
}

/// Nanite's strip decoder can yield a small number of triangles with the
/// opposite winding from the rest of a cluster. Conventional mesh viewers and
/// exporters then cull those isolated faces as holes. Restore Unreal's
/// clockwise front-face convention by comparing each geometric face normal
/// with its decoded vertex normals.
fn orient_nanite_triangle(
    vertices: &[StaticVertex],
    triangle: [u32; 3],
) -> [u32; 3] {
    let (Some(a), Some(b), Some(c)) = (
        vertices.get(triangle[0] as usize),
        vertices.get(triangle[1] as usize),
        vertices.get(triangle[2] as usize),
    ) else {
        return triangle;
    };
    let ab = [
        b.position[0] - a.position[0],
        b.position[1] - a.position[1],
        b.position[2] - a.position[2],
    ];
    let ac = [
        c.position[0] - a.position[0],
        c.position[1] - a.position[1],
        c.position[2] - a.position[2],
    ];
    let face = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    let normal = triangle.iter().fold([0.0; 3], |mut total, index| {
        if let Some(vertex) = vertices.get(*index as usize) {
            total[0] += vertex.normal[0];
            total[1] += vertex.normal[1];
            total[2] += vertex.normal[2];
        }
        total
    });
    let alignment = face[0] * normal[0] + face[1] * normal[1] + face[2] * normal[2];
    if alignment.is_finite() && alignment > 0.0 {
        [triangle[0], triangle[2], triangle[1]]
    } else {
        triangle
    }
}

#[derive(Clone, Copy)]
struct BoundaryEdge {
    key: u64,
    vertices: [u32; 2],
}

#[inline]
fn nanite_edge_key(a: u32, b: u32) -> u64 {
    let [lo, hi] = if a < b { [a, b] } else { [b, a] };
    (u64::from(lo) << 32) | u64::from(hi)
}

#[inline]
fn nanite_triangle_area_squared(vertices: &[StaticVertex], triangle: &[u32; 3]) -> f32 {
    // A corner outside the vertex list (from_nanite filters those out) reads
    // as a zero-area face, which every caller leaves alone.
    let [Some(a), Some(b), Some(c)] = triangle.map(|index| vertices.get(index as usize).map(|vertex| vertex.position))
    else {
        return 0.0;
    };
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cross = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]
}

#[inline]
fn nanite_uv_distance_squared(vertices: &[StaticVertex], a: u32, b: u32) -> f32 {
    let (Some(a), Some(b)) = (vertices.get(a as usize), vertices.get(b as usize)) else {
        return f32::INFINITY;
    };
    let (a, b) = (a.uv, b.uv);
    let du = a[0] - b[0];
    let dv = a[1] - b[1];
    du * du + dv * dv
}

fn interpolate_nanite_vertex(a: &StaticVertex, b: &StaticVertex, t: f32) -> StaticVertex {
    let lerp = |from: &mut f32, to: f32| *from += (to - *from) * t;
    let mut position = a.position;
    position.iter_mut().zip(b.position).for_each(|(from, to)| lerp(from, to));
    let mut normal = a.normal;
    normal.iter_mut().zip(b.normal).for_each(|(from, to)| lerp(from, to));
    let normal_length = normal
        .iter()
        .map(|component| component * component)
        .sum::<f32>()
        .sqrt();
    if normal_length > 0.0 {
        for component in &mut normal {
            *component /= normal_length;
        }
    }
    let mut uv = a.uv;
    uv.iter_mut().zip(b.uv).for_each(|(from, to)| lerp(from, to));
    StaticVertex {
        position,
        normal,
        uv,
    }
}

fn clip_nanite_uv_polygon(
    polygon: &[StaticVertex],
    axis: usize,
    boundary: f32,
    keep_greater: bool,
) -> Vec<StaticVertex> {
    // `axis` is 0 (U) or 1 (V); anything else reads as V.
    let coord = |vertex: &StaticVertex| if axis == 0 { vertex.uv[0] } else { vertex.uv[1] };
    let Some(mut previous) = polygon.last() else {
        return Vec::new();
    };
    let mut previous_inside = if keep_greater {
        coord(previous) >= boundary
    } else {
        coord(previous) <= boundary
    };
    let mut clipped = Vec::with_capacity(polygon.len() + 1);
    for current in polygon {
        let current_inside = if keep_greater {
            coord(current) >= boundary
        } else {
            coord(current) <= boundary
        };
        if current_inside != previous_inside {
            let denominator = coord(current) - coord(previous);
            if denominator != 0.0 {
                let t = (boundary - coord(previous)) / denominator;
                clipped.push(interpolate_nanite_vertex(previous, current, t));
            }
        }
        if current_inside {
            clipped.push(current.clone());
        }
        previous = current;
        previous_inside = current_inside;
    }
    clipped
}

/// The most whole negative UV tiles one face may span and still be split.
const MAX_NEGATIVE_UV_BANDS: f32 = 64.0;

/// The `(min, max)` of a face's UVs on `axis` when they span more than one
/// whole negative tile, and so need splitting.
///
/// Negative coordinates cannot name a standard UDIM tile. When a face spans
/// more than one whole negative tile, UE's wrap sampler renders it correctly
/// but DCC UV editors draw a long spoke. Splitting at each integer boundary and
/// moving every piece into 0..1 is sampling-equivalent for the repeated
/// negative range, while real non-negative UDIM coordinates remain completely
/// untouched. A span wider than [`MAX_NEGATIVE_UV_BANDS`] comes from corrupt
/// or misanchored UV ranges, not authored wrapping, and splitting it would loop
/// over up to billions of bands, so that face is left as it is.
fn negative_wrap_span(vertices: &[StaticVertex], triangle: &[u32; 3], axis: usize) -> Option<(f32, f32)> {
    let (minimum, maximum) = triangle
        .iter()
        .filter_map(|&index| vertices.get(index as usize)?.uv.get(axis).copied())
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), uv| (low.min(uv), high.max(uv)));
    let wraps = minimum.is_finite()
        && maximum.is_finite()
        && minimum < -1.0
        && maximum < 0.0
        && maximum - minimum > 1.0
        && maximum - minimum <= MAX_NEGATIVE_UV_BANDS;
    wraps.then_some((minimum, maximum))
}

fn split_nanite_negative_uv_wraps(
    vertices: &mut Vec<StaticVertex>,
    indices: &mut Vec<u32>,
) -> usize {
    let original_indices = std::mem::take(indices);
    indices.reserve(original_indices.len());
    let mut split_triangles = 0usize;

    for triangle in original_indices.as_chunks::<3>().0.iter() {
        if nanite_triangle_area_squared(vertices, triangle) <= 1.0e-12 {
            indices.extend_from_slice(triangle);
            continue;
        }
        // Decided from the indices before anything is cloned or allocated:
        // almost every face needs no split, and there are hundreds of
        // thousands of them in one Nanite mesh.
        let spans = [0, 1].map(|axis| negative_wrap_span(vertices, triangle, axis));
        if spans.iter().all(Option::is_none) {
            indices.extend_from_slice(triangle);
            continue;
        }
        let [Some(a), Some(b), Some(c)] = triangle.map(|index| vertices.get(index as usize).cloned()) else {
            indices.extend_from_slice(triangle);
            continue;
        };
        let mut polygons = vec![vec![a, b, c]];
        let mut split = false;

        for (axis, span) in spans.into_iter().enumerate() {
            let Some((minimum, maximum)) = span else {
                continue;
            };

            let first_band = minimum.floor() as i32;
            let last_band = maximum.floor() as i32;
            let mut banded = Vec::new();
            for polygon in polygons {
                for band in first_band..=last_band {
                    let lower = band as f32;
                    let upper = lower + 1.0;
                    let clipped = clip_nanite_uv_polygon(&polygon, axis, lower, true);
                    let mut clipped = clip_nanite_uv_polygon(&clipped, axis, upper, false);
                    if clipped.len() < 3 {
                        continue;
                    }
                    for vertex in &mut clipped {
                        if let Some(uv) = vertex.uv.get_mut(axis) {
                            *uv -= lower;
                        }
                    }
                    banded.push(clipped);
                }
            }
            polygons = banded;
            split = true;
        }

        if !split {
            indices.extend_from_slice(triangle);
            continue;
        }

        split_triangles += 1;
        for polygon in polygons {
            let base = vertices.len() as u32;
            let polygon_len = polygon.len();
            vertices.extend(polygon);
            for corner in 1..polygon_len - 1 {
                indices.extend_from_slice(&[base, base + corner as u32, base + corner as u32 + 1]);
            }
        }
    }
    split_triangles
}

/// The vertices to fill `hole` with: for each canonical corner, the vertex
/// among the boundary edges' (and `placeholder`'s) that best matches the UVs
/// along the hole's edges. `None` when a hole edge or corner is missing from
/// the tables built from the same triangles, which their construction rules
/// out; the caller then leaves the hole alone.
fn select_nanite_hole_vertices(
    vertices: &[StaticVertex],
    canonical_vertices: &[u32],
    hole: [u32; 3],
    boundary_edges: &HashMap<u64, [u32; 2]>,
    placeholder: Option<&[u32]>,
) -> Option<[u32; 3]> {
    let mut candidates = [Vec::<u32>::new(), Vec::new(), Vec::new()];
    let canonical_of = |vertex: u32| canonical_vertices.get(vertex as usize).copied();
    let mut add = |vertex: u32| -> Option<()> {
        let canonical = canonical_of(vertex)?;
        if let Some(index) = hole.iter().position(|&value| value == canonical)
            && let Some(slot) = candidates.get_mut(index)
        {
            slot.push(vertex);
        }
        Some(())
    };

    for [a, b] in [[hole[0], hole[1]], [hole[1], hole[2]], [hole[2], hole[0]]] {
        let edge = boundary_edges.get(&nanite_edge_key(a, b))?;
        for &vertex in edge {
            add(vertex)?;
        }
    }
    if let Some(placeholder) = placeholder {
        for &vertex in placeholder {
            add(vertex)?;
        }
    }
    for candidates in &mut candidates {
        candidates.sort_unstable();
        candidates.dedup();
    }

    let [first_a, first_b, first_c] = &candidates;
    let mut best = [*first_a.first()?, *first_b.first()?, *first_c.first()?];
    // Each hole edge's boundary vertices, oriented to the hole's corners.
    let mut expected = Vec::with_capacity(3);
    for (left, right) in [(hole[0], hole[1]), (hole[1], hole[2]), (hole[2], hole[0])] {
        let edge = *boundary_edges.get(&nanite_edge_key(left, right))?;
        let first_is = |corner: u32| canonical_of(edge[0]).map(|canonical| canonical == corner);
        let expected_left = if first_is(left)? { edge[0] } else { edge[1] };
        let expected_right = if first_is(right)? { edge[0] } else { edge[1] };
        expected.push((expected_left, expected_right));
    }
    let mut best_score = (f32::INFINITY, usize::MAX);
    for &a in first_a {
        for &b in first_b {
            for &c in first_c {
                let selected = [a, b, c];
                let mut uv_mismatch = 0.0;
                for ((left, right), &(expected_left, expected_right)) in [(a, b), (b, c), (c, a)].into_iter().zip(&expected) {
                    uv_mismatch += nanite_uv_distance_squared(vertices, left, expected_left);
                    uv_mismatch += nanite_uv_distance_squared(vertices, right, expected_right);
                }
                let placeholder_changes = placeholder.map_or(0, |placeholder| {
                    selected
                        .iter()
                        .filter(|&&vertex| !placeholder.contains(&vertex))
                        .count()
                });
                let score = (uv_mismatch, placeholder_changes);
                if score.0 < best_score.0 || (score.0 == best_score.0 && score.1 < best_score.1) {
                    best = selected;
                    best_score = score;
                }
            }
        }
    }
    Some(best)
}

/// Repair the isolated one-triangle boundary loops produced when the Nanite
/// strip decoder emits a zero-area placeholder instead of the cluster's real
/// face. Only closed three-edge loops are considered: larger authored openings
/// remain untouched. A matching zero-area triangle is replaced where possible.
/// Unmatched loops are filled only when a large mesh overwhelmingly exhibits
/// the same decoder failure, which avoids closing an isolated authored opening.
fn repair_nanite_triangular_holes(vertices: &[StaticVertex], indices: &mut Vec<u32>) -> usize {
    if vertices.len() < 3 || indices.len() < 9 {
        return 0;
    }

    let mut position_ids = HashMap::<[u32; 3], u32>::new();
    let mut canonical_vertices = Vec::with_capacity(vertices.len());
    for vertex in vertices {
        let key = vertex
            .position
            .map(|value| if value == 0.0 { 0 } else { value.to_bits() });
        let canonical = match position_ids.get(&key) {
            Some(&canonical) => canonical,
            None => {
                let canonical = position_ids.len() as u32;
                position_ids.insert(key, canonical);
                canonical
            }
        };
        canonical_vertices.push(canonical);
    }

    // Every corner is one from_nanite kept inside the vertex list, so each
    // has a canonical id; a corner without one leaves its face alone.
    let canonical_ids = |triangle: &[u32; 3]| -> Option<[u32; 3]> {
        let [Some(a), Some(b), Some(c)] = triangle.map(|vertex| canonical_vertices.get(vertex as usize).copied())
        else {
            return None;
        };
        Some([a, b, c])
    };
    let mut edges = Vec::<BoundaryEdge>::with_capacity(indices.len());
    for triangle in indices.as_chunks::<3>().0.iter() {
        let Some(ids) = canonical_ids(triangle) else { continue };
        if ids[0] == ids[1]
            || ids[1] == ids[2]
            || ids[0] == ids[2]
            || nanite_triangle_area_squared(vertices, triangle) <= 1.0e-12
        {
            continue;
        }
        for [a, b, va, vb] in [
            [ids[0], ids[1], triangle[0], triangle[1]],
            [ids[1], ids[2], triangle[1], triangle[2]],
            [ids[2], ids[0], triangle[2], triangle[0]],
        ] {
            edges.push(BoundaryEdge {
                key: nanite_edge_key(a, b),
                vertices: [va, vb],
            });
        }
    }
    edges.sort_unstable_by_key(|edge| edge.key);

    // Ordered so the holes, and the triangles appended for them, come out in
    // the same order every run and extracted files stay byte-reproducible.
    let mut boundary_adjacency = BTreeMap::<u32, Vec<u32>>::new();
    let mut boundary_edge_vertices = HashMap::<u64, [u32; 2]>::new();
    for run in edges.chunk_by(|left, right| left.key == right.key) {
        // An edge only one face has is on the boundary.
        if let [only] = run {
            let edge = only.key;
            let a = (edge >> 32) as u32;
            let b = edge as u32;
            boundary_adjacency.entry(a).or_default().push(b);
            boundary_adjacency.entry(b).or_default().push(a);
            boundary_edge_vertices.insert(edge, only.vertices);
        }
    }

    let mut visited = HashSet::<u32>::new();
    let mut holes = Vec::<[u32; 3]>::new();
    for &start in boundary_adjacency.keys() {
        if !visited.insert(start) {
            continue;
        }
        let mut stack = vec![start];
        let mut component = Vec::new();
        let mut degree_sum = 0usize;
        while let Some(vertex) = stack.pop() {
            component.push(vertex);
            let Some(neighbours) = boundary_adjacency.get(&vertex) else { continue };
            degree_sum += neighbours.len();
            for &neighbour in neighbours {
                if visited.insert(neighbour) {
                    stack.push(neighbour);
                }
            }
        }
        component.sort_unstable();
        if let &[a, b, c] = component.as_slice()
            && degree_sum == 6
        {
            holes.push([a, b, c]);
        }
    }
    if holes.is_empty() {
        return 0;
    }

    let mut hole_by_edge = HashMap::<u64, usize>::new();
    for (hole_index, [a, b, c]) in holes.iter().copied().enumerate() {
        hole_by_edge.insert(nanite_edge_key(a, b), hole_index);
        hole_by_edge.insert(nanite_edge_key(b, c), hole_index);
        hole_by_edge.insert(nanite_edge_key(c, a), hole_index);
    }
    let mut repaired = vec![false; holes.len()];
    for triangle in indices.as_chunks_mut::<3>().0.iter_mut() {
        if nanite_triangle_area_squared(vertices, triangle) > 1.0e-12 {
            continue;
        }
        let Some(ids) = canonical_ids(triangle) else { continue };
        let candidate = [[ids[0], ids[1]], [ids[1], ids[2]], [ids[2], ids[0]]]
            .into_iter()
            .filter(|[a, b]| a != b)
            .find_map(|[a, b]| hole_by_edge.get(&nanite_edge_key(a, b)).copied())
            .filter(|&hole_index| repaired.get(hole_index) == Some(&false));
        let Some(hole_index) = candidate else {
            continue;
        };
        let (Some(&hole), Some(done)) = (holes.get(hole_index), repaired.get_mut(hole_index)) else {
            continue;
        };
        let Some(replacement) = select_nanite_hole_vertices(
            vertices,
            &canonical_vertices,
            hole,
            &boundary_edge_vertices,
            Some(triangle),
        ) else {
            continue;
        };
        *triangle = replacement;
        *done = true;
    }

    let directly_repaired = repaired.iter().filter(|&&repaired| repaired).count();
    let recover_unmatched = holes.len() >= 16 && directly_repaired * 10 >= holes.len() * 9;
    if recover_unmatched {
        for (hole, done) in holes.iter().zip(repaired.iter_mut()) {
            if *done {
                continue;
            }
            let Some(fill) =
                select_nanite_hole_vertices(vertices, &canonical_vertices, *hole, &boundary_edge_vertices, None)
            else {
                continue;
            };
            indices.extend(fill);
            *done = true;
        }
    }
    repaired.iter().filter(|&&repaired| repaired).count()
}

/// `FRawStaticIndexBuffer`: `bool b32Bit` (as `int32`) then the index storage
/// as a raw byte bulk array `[ElementSize=1][Num=byteCount][bytes]`. Index width
/// (2 or 4) comes from `b32Bit`; validated against the vertex count.
fn read_index_buffer(r: &mut MeshReader, num_verts: usize) -> Result<Vec<u32>> {
    let b32 = r.boolean()?;
    let elem = r.count("index element size")?;
    let count = r.count("index count")?;
    let total_bytes = elem
        .checked_mul(count)
        .ok_or_else(|| anyhow::anyhow!("index byte count overflow"))?;
    let width = if b32 { 4 } else { 2 };
    if total_bytes == 0 || total_bytes % (width * 3) != 0 || total_bytes > 240_000_000 {
        bail!("implausible index buffer (b32 {b32}, elem {elem}, count {count})");
    }
    let data = r.take(total_bytes)?;
    // `total_bytes` is a whole number of triangles of `width`-byte indices,
    // so the chunks cover the data exactly.
    let indices: Vec<u32> = if width == 2 {
        data.as_chunks::<2>().0.iter().map(|&b| u32::from(u16::from_le_bytes(b))).collect()
    } else {
        data.as_chunks::<4>().0.iter().map(|&b| u32::from_le_bytes(b)).collect()
    };
    if let Some(idx) = indices.iter().find(|&&idx| idx as usize >= num_verts) {
        bail!("index {idx} out of range (verts {num_verts})");
    }
    Ok(indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A misanchored buffer whose counts are negative is refused before
    /// anything is reserved or multiplied.
    #[test]
    fn a_negative_count_is_refused_by_the_reader() {
        let mut body = Vec::new();
        for word in [12i32, 1, 12, -1] {
            body.extend(word.to_le_bytes());
        }
        let error = StaticMesh::read_from(&body, 0).unwrap_err();
        assert!(error.to_string().contains("negative"), "{error}");
    }

    /// One triangle's `FStaticMeshLODResources` vertex and index buffers, in
    /// the order `read_from` reads them from its anchor.
    fn one_triangle_buffers() -> Vec<u8> {
        let mut b = Vec::new();
        let i32s = |b: &mut Vec<u8>, words: &[i32]| words.iter().for_each(|w| b.extend(w.to_le_bytes()));
        i32s(&mut b, &[12, 3, 12, 3]);
        for p in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            b.extend(p.to_le_bytes());
        }
        b.extend([0, 0]);
        i32s(&mut b, &[1, 3, 0, 0, 8, 3]);
        b.extend([0, 0, 0, 0, 0, 0, 0x7f, 0].repeat(3));
        i32s(&mut b, &[4, 3]);
        b.extend([0u8; 12]);
        // An empty colour buffer, then 16-bit indices as a byte bulk array.
        b.extend([0, 0]);
        i32s(&mut b, &[0, 0, 0, 1, 6]);
        [0u16, 1, 2].iter().for_each(|i| b.extend(i.to_le_bytes()));
        b
    }

    #[test]
    fn a_static_lod_cut_short_at_any_length_is_an_error_not_a_panic() {
        let data = one_triangle_buffers();
        let mesh = StaticMesh::from_package(&data, 0).expect("the whole LOD reads");
        assert_eq!(mesh.indices, [0, 1, 2]);
        assert_eq!(mesh.vertices[2].position, [0.0, 1.0, 0.0]);
        assert!(mesh.vertices[0].normal[2] > 0.999, "{:?}", mesh.vertices[0].normal);
        for len in 0..data.len() {
            assert!(StaticMesh::read_from(&data[..len], 0).is_err(), "cut at {len}");
            assert!(StaticMesh::from_package(&data[..len], 0).is_err(), "cut at {len}");
        }
    }

    #[test]
    fn a_nanite_triangle_past_the_vertex_list_is_skipped_not_indexed() {
        let mesh = super::super::nanite::NaniteMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uvs: vec![[0.0; 2]; 3],
            triangles: vec![[0, 2, 1], [0, 1, 7]],
            unresolved_vertices: 0,
            missing_pages: 0,
        };
        let converted = StaticMesh::from_nanite(&mesh);
        assert_eq!(converted.indices.len(), 3);
        assert!(converted.indices.iter().all(|&i| (i as usize) < converted.vertices.len()));
    }

    #[test]
    fn nanite_triangles_are_oriented_to_unreal_clockwise_winding() {
        let mesh = super::super::nanite::NaniteMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uvs: vec![[0.0; 2]; 3],
            triangles: vec![[0, 1, 2]],
            unresolved_vertices: 0,
            missing_pages: 0,
        };
        let converted = StaticMesh::from_nanite(&mesh);
        assert_eq!(converted.indices, [0, 2, 1]);

        let already_clockwise = super::super::nanite::NaniteMesh {
            triangles: vec![[0, 2, 1]],
            ..mesh
        };
        let converted = StaticMesh::from_nanite(&already_clockwise);
        assert_eq!(converted.indices, [0, 2, 1]);
    }

    #[test]
    fn nanite_zero_area_placeholder_is_replaced_by_its_triangular_hole() {
        let mesh = super::super::nanite::NaniteMesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            uvs: vec![[0.0; 2]; 4],
            triangles: vec![[0, 1, 3], [1, 2, 3], [2, 0, 3], [0, 1, 1]],
            unresolved_vertices: 0,
            missing_pages: 0,
        };
        let converted = StaticMesh::from_nanite(&mesh);
        assert_eq!(converted.indices.len(), 12);
        let repaired = &converted.indices[9..12];
        assert!(repaired.contains(&0));
        assert!(repaired.contains(&1));
        assert!(repaired.contains(&2));
    }

    #[test]
    fn nanite_hole_repair_preserves_the_matching_uv_seam() {
        let mesh = super::super::nanite::NaniteMesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 5],
            uvs: vec![[-4.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.5]],
            triangles: vec![[1, 2, 4], [2, 3, 4], [3, 1, 4], [1, 2, 2]],
            unresolved_vertices: 0,
            missing_pages: 0,
        };
        let converted = StaticMesh::from_nanite(&mesh);
        let repaired = &converted.indices[9..12];
        assert!(repaired.contains(&1));
        assert!(!repaired.contains(&0));
        let repaired_uvs = [repaired[0], repaired[1], repaired[2]]
            .map(|index| converted.vertices[index as usize].uv);
        for [a, b] in [[0usize, 1usize], [1, 2], [2, 0]] {
            let du = repaired_uvs[a][0] - repaired_uvs[b][0];
            let dv = repaired_uvs[a][1] - repaired_uvs[b][1];
            assert!(du * du + dv * dv <= 2.0);
        }
    }

    #[test]
    fn nanite_negative_wrap_spans_are_split_into_local_uv_islands() {
        let mut vertices = vec![
            StaticVertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [-0.48, 0.82],
            },
            StaticVertex {
                position: [0.0, 46.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [-2.52, 0.82],
            },
            StaticVertex {
                position: [1.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [-0.55, 0.88],
            },
        ];
        let mut indices = vec![0, 1, 2];

        assert_eq!(
            split_nanite_negative_uv_wraps(&mut vertices, &mut indices),
            1
        );
        assert!(indices.len() > 3);
        for triangle in indices.as_chunks::<3>().0.iter() {
            let u =
                [triangle[0], triangle[1], triangle[2]].map(|index| vertices[index as usize].uv[0]);
            let minimum = u.iter().copied().fold(f32::INFINITY, f32::min);
            let maximum = u.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(minimum >= -1.0e-6);
            assert!(maximum <= 1.0 + 1.0e-6);
            assert!(maximum - minimum <= 1.0 + 1.0e-6);
            assert!(nanite_triangle_area_squared(&vertices, triangle) > 1.0e-12);
        }
    }

    #[test]
    fn nanite_nonnegative_udim_spans_are_not_changed() {
        let mut vertices = vec![
            StaticVertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.2, 0.2],
            },
            StaticVertex {
                position: [1.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [2.3, 0.2],
            },
            StaticVertex {
                position: [0.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.2, 0.8],
            },
        ];
        let mut indices = vec![0, 1, 2];

        assert_eq!(
            split_nanite_negative_uv_wraps(&mut vertices, &mut indices),
            0
        );
        assert_eq!(vertices.len(), 3);
        assert_eq!(indices, [0, 1, 2]);
    }

    #[test]
    fn nanite_repair_does_not_fill_a_larger_authored_opening() {
        let mesh = super::super::nanite::NaniteMesh {
            positions: vec![
                [-1.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
                [1.0, 1.0, 0.0],
                [-1.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 5],
            uvs: vec![[0.0; 2]; 5],
            triangles: vec![[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
            unresolved_vertices: 0,
            missing_pages: 0,
        };
        let converted = StaticMesh::from_nanite(&mesh);
        assert_eq!(converted.indices.len(), 12);
    }

    #[test]
    fn nanite_repair_does_not_fill_an_unmatched_triangular_opening() {
        let mesh = super::super::nanite::NaniteMesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            uvs: vec![[0.0; 2]; 4],
            triangles: vec![[0, 1, 3], [1, 2, 3], [2, 0, 3]],
            unresolved_vertices: 0,
            missing_pages: 0,
        };
        let converted = StaticMesh::from_nanite(&mesh);
        assert_eq!(converted.indices.len(), 9);
    }


    #[test]
    fn a_face_spanning_billions_of_negative_uv_tiles_is_kept_rather_than_split() {
        let vertex = |position: [f32; 3], u: f32| StaticVertex {
            position,
            normal: [0.0, 0.0, 1.0],
            uv: [u, 0.5],
        };
        let mut vertices = vec![
            vertex([0.0, 0.0, 0.0], -2.0e9),
            vertex([1.0, 0.0, 0.0], -0.5),
            vertex([0.0, 1.0, 0.0], -0.5),
        ];
        let mut indices = vec![0, 1, 2];
        assert_eq!(split_nanite_negative_uv_wraps(&mut vertices, &mut indices), 0);
        assert_eq!(indices, [0, 1, 2]);
        assert_eq!(vertices.len(), 3);
    }
}
