//! A collision or physics model's JMS as each game stores it: Halo CE's
//! `model_collision_geometry` keeps its BSPs per node, Halo 2's physics
//! models their shapes flat, and the rest go through the generic readers.

use crate::jms::JmsFile;
use crate::{TagBlock, TagFieldData, TagFile, TagStruct};

/// Halo 1 keeps collision geometry in `model_collision_geometry`, which stores
/// its BSPs per node with no region/permutation nesting; every later engine uses
/// `collision_model`. Reading a Halo 1 tag with the later walker found no `bsps`
/// under any permutation and wrote an empty file.
pub fn collision_jms_for_game(
    tag: &TagFile,
    skeleton: Option<&[crate::JmsNode]>,
) -> anyhow::Result<JmsFile> {
    Ok(match crate::game::Game::of(tag) {
        // CE stores each BSP under a node and indexes it by that node's
        // region/permutation. Keep that hierarchy instead of turning the node
        // name into a JMS material label, and compose the node-local points
        // against the same-path gbxmodel skeleton when one is available.
        crate::game::Game::Halo1 => halo1_collision_jms(tag, skeleton)?,
        _ => match skeleton {
            Some(skeleton) => JmsFile::from_collision_model_with_skeleton(tag, skeleton)?,
            None => JmsFile::from_collision_model(tag)?,
        },
    })
}

#[derive(Clone, Copy)]
struct CeCollisionEdge {
    start_vertex: i32,
    end_vertex: i32,
    forward_edge: i32,
    reverse_edge: i32,
    left_surface: i32,
    right_surface: i32,
}

/// Reconstruct a CE collision JMS while retaining the tag's actual
/// region/permutation cells. `blam-tags`' generic CE exporter labels cells by
/// node name, which is useful for a flat geometry export but is not enough for
/// the preview: Model Setup then mistakes `bip01 pelvis` for a permutation and
/// region, and multiple BSPs on one node lose their permutation identity.
pub fn halo1_collision_jms(
    tag: &TagFile,
    skeleton: Option<&[crate::JmsNode]>,
) -> anyhow::Result<JmsFile> {
    let root = tag.root();
    let regions = root
        .field_path("regions")
        .and_then(|field| field.as_block())
        .ok_or_else(|| anyhow::anyhow!("model_collision_geometry has no regions block"))?;
    let nodes = root
        .field_path("nodes")
        .and_then(|field| field.as_block())
        .ok_or_else(|| anyhow::anyhow!("model_collision_geometry has no nodes block"))?;
    let collision_materials = root
        .field_path("materials")
        .and_then(|field| field.as_block())
        .ok_or_else(|| anyhow::anyhow!("model_collision_geometry has no materials block"))?;

    // Reuse the shared reader for node names/parents. CE collision tags do not
    // carry bind transforms, so the returned identity transforms are exactly
    // what an unposed standalone export needs.
    let mut out = JmsFile::from_model_collision_geometry(tag)?;
    out.materials.clear();
    out.vertices.clear();
    out.triangles.clear();
    out.regions.clear();
    for region_index in 0..regions.len() {
        let name = regions
            .element(region_index)
            .and_then(|region| region.read_string("name"))
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| format!("region {region_index}"));
        out.regions.push(name);
    }

    let skeleton_map = skeleton.map(|target| {
        out.nodes
            .iter()
            .map(|source| target.iter().position(|node| node.name == source.name))
            .collect::<Vec<_>>()
    });
    if let (Some(skeleton), Some(map)) = (skeleton, skeleton_map.as_ref()) {
        for (node, target_index) in out.nodes.iter_mut().zip(map) {
            let Some(target) = target_index.and_then(|index| skeleton.get(index)) else {
                continue;
            };
            node.rotation = target.rotation;
            node.translation = target.translation;
        }
    }

    for node_index in 0..nodes.len() {
        let Some(node) = nodes.element(node_index) else {
            continue;
        };
        let region_index = node.read_int_any("region").unwrap_or(-1) as i32;
        let region = (region_index >= 0)
            .then(|| regions.element(region_index as usize))
            .flatten();
        let region_name = region
            .as_ref()
            .and_then(|region| region.read_string("name"))
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| "default".to_owned());
        let permutations = region
            .as_ref()
            .and_then(|region| region.field("permutations"))
            .and_then(|field| field.as_block());
        let Some(bsps) = node.field("bsps").and_then(|field| field.as_block()) else {
            continue;
        };

        for bsp_index in 0..bsps.len() {
            let permutation_name = permutations
                .as_ref()
                .and_then(|permutations| permutations.element(bsp_index))
                .and_then(|permutation| permutation.read_string("name"))
                .filter(|name| !name.is_empty())
                .unwrap_or_else(|| "default".to_owned());
            let Some(bsp) = bsps.element(bsp_index) else {
                continue;
            };
            append_halo1_collision_bsp(
                &bsp,
                BspPlacement {
                    node_index,
                    region_index,
                    region_name: &region_name,
                    permutation_name: &permutation_name,
                },
                &collision_materials,
                skeleton,
                skeleton_map.as_deref(),
                &mut out,
            );
        }
    }
    Ok(out)
}

/// Where a Halo 1 collision BSP sits in the model: the node it moves with,
/// and the region and permutation its surfaces belong to.
#[derive(Clone, Copy)]
struct BspPlacement<'a> {
    node_index: usize,
    region_index: i32,
    region_name: &'a str,
    permutation_name: &'a str,
}

fn append_halo1_collision_bsp(
    bsp: &TagStruct<'_>,
    placement: BspPlacement<'_>,
    collision_materials: &TagBlock<'_>,
    skeleton: Option<&[crate::JmsNode]>,
    skeleton_map: Option<&[Option<usize>]>,
    out: &mut JmsFile,
) {
    let BspPlacement { node_index, region_index, region_name, permutation_name } = placement;
    let Some(surfaces) = bsp.field("surfaces").and_then(|field| field.as_block()) else {
        return;
    };
    let Some(edges) = bsp.field("edges").and_then(|field| field.as_block()) else {
        return;
    };
    let Some(vertices) = bsp.field("vertices").and_then(|field| field.as_block()) else {
        return;
    };

    let edge_rows = (0..edges.len())
        .filter_map(|index| edges.element(index))
        .map(|edge| CeCollisionEdge {
            start_vertex: edge.read_int_any("start vertex").unwrap_or(-1) as i32,
            end_vertex: edge.read_int_any("end vertex").unwrap_or(-1) as i32,
            forward_edge: edge.read_int_any("forward edge").unwrap_or(-1) as i32,
            reverse_edge: edge.read_int_any("reverse edge").unwrap_or(-1) as i32,
            left_surface: edge.read_int_any("left surface").unwrap_or(-1) as i32,
            right_surface: edge.read_int_any("right surface").unwrap_or(-1) as i32,
        })
        .collect::<Vec<_>>();
    let points = (0..vertices.len())
        .filter_map(|index| vertices.element(index))
        .map(
            |vertex| match vertex.field("point").and_then(|field| field.value()) {
                Some(TagFieldData::RealPoint3d(point)) => point,
                Some(TagFieldData::RealVector3d(vector)) => crate::math::RealPoint3d {
                    x: vector.i,
                    y: vector.j,
                    z: vector.k,
                },
                _ => crate::math::RealPoint3d::ZERO,
            },
        )
        .map(|point| {
            let local = point * 100.0;
            let target = skeleton_map
                .and_then(|map| map.get(node_index))
                .copied()
                .flatten();
            match target.and_then(|index| skeleton.and_then(|nodes| nodes.get(index))) {
                Some(node) => node.translation + node.rotation.rotate(local.as_vector()),
                None => local,
            }
        })
        .collect::<Vec<_>>();
    // The weight names the node in `out.nodes`, which is the collision tag's
    // own node list (only its transforms were copied from the skeleton). The
    // skeleton index would point at the wrong node, or past the end, whenever
    // the gbxmodel orders its nodes differently.
    let weight_node = node_index as i16;

    for surface_index in 0..surfaces.len() {
        let Some(surface) = surfaces.element(surface_index) else {
            continue;
        };
        let first_edge = surface.read_int_any("first edge").unwrap_or(-1) as i32;
        let polygon = walk_halo1_collision_surface(surface_index as i32, first_edge, &edge_rows);
        if polygon.len() < 3 {
            continue;
        }
        let source_material = surface.read_int_any("material").unwrap_or(-1) as i32;
        let shader_name = (source_material >= 0)
            .then(|| collision_materials.element(source_material as usize))
            .flatten()
            .and_then(|material| material.read_string("name"))
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| "default".to_owned());
        let label = format!("{permutation_name} {region_name}");
        let material_index = out
            .materials
            .iter()
            .position(|material| material.name == shader_name && material.material_name == label)
            .unwrap_or_else(|| {
                out.materials.push(crate::JmsMaterial {
                    name: shader_name,
                    material_name: label,
                });
                out.materials.len() - 1
            }) as i32;

        for corner in 1..polygon.len() - 1 {
            let triangle = [polygon[0], polygon[corner], polygon[corner + 1]];
            let base = out.vertices.len() as u32;
            for point_index in triangle {
                let position = points
                    .get(point_index as usize)
                    .copied()
                    .unwrap_or(crate::math::RealPoint3d::ZERO);
                out.vertices.push(crate::JmsVertex {
                    position,
                    normal: crate::math::RealVector3d {
                        i: 0.0,
                        j: 0.0,
                        k: 1.0,
                    },
                    tangent: None,
                    binormal: None,
                    node_sets: vec![(weight_node, 1.0)],
                    uvs: vec![crate::math::RealPoint2d::ZERO],
                    color: None,
                });
            }
            out.triangles.push(crate::JmsTriangle {
                material: material_index,
                v: [base, base + 1, base + 2],
                region: region_index.max(0),
            });
        }
    }
}

fn walk_halo1_collision_surface(
    surface: i32,
    first_edge: i32,
    edges: &[CeCollisionEdge],
) -> Vec<i32> {
    if first_edge < 0 {
        return Vec::new();
    }
    let mut polygon = Vec::new();
    let mut edge_index = first_edge;
    for _ in 0..=edges.len() {
        let Some(edge) = edges.get(edge_index as usize) else {
            break;
        };
        let next = if edge.left_surface == surface {
            polygon.push(edge.start_vertex);
            edge.forward_edge
        } else if edge.right_surface == surface {
            polygon.push(edge.end_vertex);
            edge.reverse_edge
        } else {
            break;
        };
        if next == first_edge {
            break;
        }
        if next < 0 || next == edge_index {
            return Vec::new();
        }
        edge_index = next;
    }
    polygon
}

/// Halo 2 physics models store their shapes flat; Halo 3 and later nest them
/// behind rigid-body shape references.
pub fn physics_jms_for_game(
    tag: &TagFile,
    skeleton: Option<&[crate::JmsNode]>,
) -> anyhow::Result<JmsFile> {
    Ok(match (crate::game::Game::of(tag), skeleton) {
        (crate::game::Game::Halo2, Some(skeleton)) => {
            JmsFile::from_physics_model_h2_with_skeleton(tag, skeleton)?
        }
        (crate::game::Game::Halo2, None) => JmsFile::from_physics_model_h2(tag)?,
        (_, Some(skeleton)) => JmsFile::from_physics_model_with_skeleton(tag, skeleton)?,
        (_, None) => JmsFile::from_physics_model(tag)?,
    })
}

