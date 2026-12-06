//! The Spirit dropship body's Nanite mesh decodes complete and repairs clean.
//!
//! `SM_SpiritDropShip_Body` is the fixture for the Nanite repair: its decoded
//! triangles include miswound ones, so a decode that stops repairing them, or
//! that leaves faces stretched across UV seams or the mass triangular-hole
//! pattern, fails here. Needs a Campaign Evolved install (`BLAM_TEST_CE_PAKS` names
//! its `Paks` folder), so it is ignored by default. Moved from Baboon's Chimp
//! extract tests, which keep only the checks on their own preview and PSKX
//! writer.

#![cfg(feature = "iostore")]

use std::collections::{HashMap, HashSet};
use std::io::Cursor;

use blam_tags::iostore::asset::actorx::static_mesh_to_jms;
use blam_tags::iostore::compat::{CE_CONTAINER_HEADER_VERSION, CE_TOC_VERSION};
use blam_tags::iostore::asset::nanite::{decode_nanite, NaniteResources};
use blam_tags::iostore::asset::static_mesh::StaticMesh;
use blam_tags::iostore::object::usmap::Usmap;
use blam_tags::iostore::world::World;
use blam_tags::iostore::package::zen::FZenPackageHeader;

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The triangle's face normal (unnormalized) from three positions.
fn face(positions: [[f32; 3]; 3]) -> [f32; 3] {
    cross(sub(positions[1], positions[0]), sub(positions[2], positions[0]))
}

fn sum(normals: impl IntoIterator<Item = [f32; 3]>) -> [f32; 3] {
    normals.into_iter().fold([0.0; 3], |t, n| [t[0] + n[0], t[1] + n[1], t[2] + n[2]])
}

/// A sorted edge between two canonical vertex ids, packed into one key.
fn edge_key(a: u32, b: u32) -> u64 {
    let [lo, hi] = if a < b { [a, b] } else { [b, a] };
    (u64::from(lo) << 32) | u64::from(hi)
}

#[test]
#[ignore = "requires a Campaign Evolved install; set BLAM_TEST_CE_PAKS"]
fn spiritdropship_nanite_decodes_complete_and_repairs_clean() {
    let root = std::env::var_os("BLAM_TEST_CE_PAKS").expect("set BLAM_TEST_CE_PAKS");
    let world = World::open(root, Usmap::meteorite().unwrap()).unwrap();
    let record = world
        .packages()
        .iter()
        .find(|package| package.name.to_ascii_lowercase().contains("sm_spiritdropship_body"))
        .expect("SM_SpiritDropShip_Body is mounted");
    let provider = record.active_provider().expect("the package has an active provider");
    let bytes = world.read_provider(provider).unwrap();
    let header = FZenPackageHeader::deserialize(
        &mut Cursor::new(&bytes),
        None,
        CE_TOC_VERSION,
        CE_CONTAINER_HEADER_VERSION,
        None,
    )
    .unwrap();

    let archive = &world.archives()[provider.container];
    let chunk = archive
        .chunk_index_for(&provider.entry_path)
        .expect("static mesh package has an IoStore chunk");
    let bulk = archive.read_bulk_for(chunk, 0).expect("Nanite static mesh has readable bulk data");
    let resources = NaniteResources::parse(&bytes, header.summary.header_size as usize)
        .expect("static mesh has Nanite resources");
    let nanite = decode_nanite(&bytes, &bulk, &resources);

    // The decoded triangles, before the repair StaticMesh::from_nanite does.
    let mut miswound_triangles = 0usize;
    let mut duplicate_index_triangles = 0usize;
    let mut zero_area_triangles = 0usize;
    for triangle in &nanite.triangles {
        if triangle[0] == triangle[1] || triangle[1] == triangle[2] || triangle[0] == triangle[2] {
            duplicate_index_triangles += 1;
        }
        let normal = face(triangle.map(|index| nanite.positions[index as usize]));
        if dot(normal, normal) <= 1.0e-12 {
            zero_area_triangles += 1;
        }
        let vertex_normals = sum(triangle.iter().map(|index| nanite.normals[*index as usize]));
        if dot(normal, vertex_normals) > 0.0 {
            miswound_triangles += 1;
        }
    }

    let converted = StaticMesh::from_nanite(&nanite);
    let vertex = |index: u32| &converted.vertices[index as usize];

    let mut converted_miswound_triangles = 0usize;
    let mut severe_uv_stretch_triangles = 0usize;
    let mut maximum_uv_per_cm = 0.0f32;
    let mut long_uv_edge_triangles = 0usize;
    let mut negative_wrap_span_triangles = 0usize;
    let mut maximum_uv_edge = 0.0f32;
    for triangle in converted.indices.as_chunks::<3>().0 {
        let normal = face([0, 1, 2].map(|corner| vertex(triangle[corner]).position));
        let vertex_normals = sum(triangle.iter().map(|index| vertex(*index).normal));
        if dot(normal, vertex_normals) > 0.0 {
            converted_miswound_triangles += 1;
        }
        let mut severe_uv_stretch = false;
        let mut long_uv_edge = false;
        for [left, right] in [[0usize, 1usize], [1, 2], [2, 0]] {
            let left = vertex(triangle[left]);
            let right = vertex(triangle[right]);
            let delta = sub(left.position, right.position);
            let position_distance_squared = dot(delta, delta);
            if position_distance_squared <= 1.0e-12 {
                continue;
            }
            let du = left.uv[0] - right.uv[0];
            let dv = left.uv[1] - right.uv[1];
            let uv_edge = (du * du + dv * dv).sqrt();
            maximum_uv_edge = maximum_uv_edge.max(uv_edge);
            long_uv_edge |= uv_edge > 2.0;
            let uv_per_cm = ((du * du + dv * dv) / position_distance_squared).sqrt();
            maximum_uv_per_cm = maximum_uv_per_cm.max(uv_per_cm);
            severe_uv_stretch |= uv_per_cm > 10.0;
        }
        severe_uv_stretch_triangles += usize::from(severe_uv_stretch);
        long_uv_edge_triangles += usize::from(long_uv_edge);
        for axis in 0..2 {
            let coordinates = [triangle[0], triangle[1], triangle[2]].map(|index| vertex(index).uv[axis]);
            let minimum = coordinates.iter().copied().fold(f32::INFINITY, f32::min);
            let maximum = coordinates.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if minimum < -1.0 && maximum < 0.0 && maximum - minimum > 1.0 {
                negative_wrap_span_triangles += 1;
                break;
            }
        }
    }
    eprintln!(
        "UV wrap diagnostics: long_edges={long_uv_edge_triangles}, negative_wrap_spans={negative_wrap_span_triangles}, maximum_edge={maximum_uv_edge}"
    );

    // Weld by position, then find the boundary: an edge one triangle uses.
    let mut position_ids = HashMap::<[u32; 3], u32>::new();
    let mut canonical_vertices = Vec::with_capacity(converted.vertices.len());
    for v in &converted.vertices {
        let key = v.position.map(|value| if value == 0.0 { 0 } else { value.to_bits() });
        let next = position_ids.len() as u32;
        canonical_vertices.push(*position_ids.entry(key).or_insert(next));
    }
    let ids_of = |triangle: &[u32]| {
        [
            canonical_vertices[triangle[0] as usize],
            canonical_vertices[triangle[1] as usize],
            canonical_vertices[triangle[2] as usize],
        ]
    };
    let mut edges = Vec::with_capacity(converted.indices.len());
    for triangle in converted.indices.as_chunks::<3>().0 {
        let ids = ids_of(triangle);
        if ids[0] == ids[1] || ids[1] == ids[2] || ids[0] == ids[2] {
            continue;
        }
        for [a, b] in [[ids[0], ids[1]], [ids[1], ids[2]], [ids[2], ids[0]]] {
            edges.push(edge_key(a, b));
        }
    }
    edges.sort_unstable();
    let mut boundary_edges = Vec::new();
    let mut cursor = 0usize;
    while cursor < edges.len() {
        let edge = edges[cursor];
        let mut end = cursor + 1;
        while end < edges.len() && edges[end] == edge {
            end += 1;
        }
        if end - cursor == 1 {
            boundary_edges.push(edge);
        }
        cursor = end;
    }
    let mut boundary_adjacency = HashMap::<u32, Vec<u32>>::new();
    for edge in &boundary_edges {
        let a = (edge >> 32) as u32;
        let b = *edge as u32;
        boundary_adjacency.entry(a).or_default().push(b);
        boundary_adjacency.entry(b).or_default().push(a);
    }

    // Boundary loops of three vertices: the triangular holes.
    let mut visited = HashSet::new();
    let mut triangular_boundary_loops = 0usize;
    let mut triangular_hole_edges = HashMap::<u64, u32>::new();
    for &start in boundary_adjacency.keys() {
        if !visited.insert(start) {
            continue;
        }
        let mut stack = vec![start];
        let mut degree_sum = 0usize;
        let mut component = Vec::new();
        while let Some(v) = stack.pop() {
            component.push(v);
            let neighbours = &boundary_adjacency[&v];
            degree_sum += neighbours.len();
            for &neighbour in neighbours {
                if visited.insert(neighbour) {
                    stack.push(neighbour);
                }
            }
        }
        if component.len() == 3 && degree_sum == 6 {
            triangular_boundary_loops += 1;
            for index in 0..3 {
                let third = component[(index + 2) % 3];
                triangular_hole_edges.insert(edge_key(component[index], component[(index + 1) % 3]), third);
            }
        }
    }

    // Degenerate and zero-area triangles that sit on a triangular hole.
    let mut paired_degenerate_triangles = 0usize;
    let mut paired_zero_area_holes = HashSet::<[u32; 3]>::new();
    for triangle in converted.indices.as_chunks::<3>().0 {
        let ids = ids_of(triangle);
        let mut distinct = ids;
        distinct.sort_unstable();
        let two_distinct = distinct[0] != distinct[2] && (distinct[0] == distinct[1] || distinct[1] == distinct[2]);
        if two_distinct {
            paired_degenerate_triangles +=
                usize::from(triangular_hole_edges.contains_key(&edge_key(distinct[0], distinct[2])));
        }
        let normal = face([0, 1, 2].map(|corner| vertex(triangle[corner]).position));
        if dot(normal, normal) > 1.0e-12 {
            continue;
        }
        for [x, y] in [[ids[0], ids[1]], [ids[1], ids[2]], [ids[2], ids[0]]] {
            if x == y {
                continue;
            }
            if let Some(&third) = triangular_hole_edges.get(&edge_key(x, y)) {
                let mut hole = [x.min(y), x.max(y), third];
                hole.sort_unstable();
                paired_zero_area_holes.insert(hole);
            }
        }
    }
    eprintln!(
        "{}: input_triangles={}, decoded_triangles={}, duplicate_index_triangles={}, zero_area_triangles={}, miswound_before={}, miswound_after={}, severe_uv_stretch_triangles={}, maximum_uv_per_cm={}, boundary_edges={}, triangular_boundary_loops={}, paired_degenerate_triangles={}, paired_zero_area_holes={}, unresolved_vertices={}",
        record.name,
        resources.num_input_triangles,
        nanite.triangles.len(),
        duplicate_index_triangles,
        zero_area_triangles,
        miswound_triangles,
        converted_miswound_triangles,
        severe_uv_stretch_triangles,
        maximum_uv_per_cm,
        boundary_edges.len(),
        triangular_boundary_loops,
        paired_degenerate_triangles,
        paired_zero_area_holes.len(),
        nanite.unresolved_vertices,
    );

    assert_eq!(nanite.unresolved_vertices, 0);
    assert_eq!(nanite.triangles.len(), resources.num_input_triangles as usize);
    assert!(miswound_triangles > 0, "fixture should exercise the regression");
    assert_eq!(converted_miswound_triangles, 0);
    assert_eq!(severe_uv_stretch_triangles, 0, "repaired Nanite faces must remain on their local UV seams");
    assert!(maximum_uv_per_cm < 5.0);
    assert_eq!(negative_wrap_span_triangles, 0, "negative repeating UV faces should be split at wrap boundaries");
    assert_eq!(long_uv_edge_triangles, 0);
    assert!(triangular_boundary_loops <= 1, "the Nanite repair should remove the mass triangular-hole pattern");

    // The JMS writer keeps every non-degenerate face.
    let expected_faces = converted
        .indices
        .as_chunks::<3>().0.iter()
        .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
        .count();
    let jms = static_mesh_to_jms(&converted, &[]);
    assert_eq!(jms.triangles.len(), expected_faces);
    let mut jms_bytes = Vec::new();
    jms.write(&mut jms_bytes, 8213).unwrap();
    assert!(jms_bytes.starts_with(b";### VERSION ###"));
}
