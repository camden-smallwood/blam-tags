//! ASS scenes as display geometry: one region per layer, instances placed.

use std::collections::BTreeMap;

use blam_tags::math::matrix_math::frame;
use blam_tags::math::real_math::IDENTITY3;
use blam_tags::render_geometry::LevelVertexLayout;
use blam_tags::{AssFile, AssObjectPayload, AssTriangle};

use super::collision_models::collision_material_color;
use super::{
    COLLISION_REGION, DEFAULT_PERMUTATION, MeshBuilder, PORTAL_COLOR, PORTAL_REGION, RENDER_REGION, WEATHER_COLOR, WEATHER_REGION, place, point,
    region_layer, rotate, to_world,
};
use super::structure_bsp::keep_instanced_meshes;
use crate::models::models::{InstancedRenderMesh, LoadedRenderModel, RenderMeshPlacement, RenderModelBatch, RenderModelMaterial, RenderModelVertex};

/// Which region an ASS object belongs to, read off its materials. The ASS
/// builders name recompile-marker layers by convention: `+portal` for cluster
/// portals, `@` for the sealed collision BSP (each surface on `@` and its
/// collision material's shader, or `@collision_only`), `+weather` for weather
/// polyhedra.
fn ass_object_region(ass: &AssFile, triangles: &[AssTriangle]) -> &'static str {
    let mut region = None;
    for triangle in triangles {
        let name = ass.materials.get(triangle.material.max(0) as usize).map_or("", |material| material.name.as_str());
        let layer = if name.starts_with("+portal") {
            PORTAL_REGION
        } else if name.starts_with('@') {
            COLLISION_REGION
        } else if name.starts_with("+weather") {
            WEATHER_REGION
        } else {
            RENDER_REGION
        };
        match region {
            None => region = Some(layer),
            Some(existing) if existing != layer => return RENDER_REGION,
            Some(_) => {}
        }
    }
    region.unwrap_or(RENDER_REGION)
}

/// The collision material an ASS material names, for the Inspect box and
/// the faces' color: an `@` material's shader name (`@rock` is `rock`), and
/// nothing for the `@collision_only` marker, whose surfaces name no
/// collision material, or for any other material.
fn collision_surface(name: &str) -> &str {
    match name.strip_prefix('@') {
        Some("collision_only") | None => "",
        Some(shader) => shader,
    }
}

/// Convert an in-memory ASS scene (the structure BSP exporters' output) into
/// display geometry: every placed mesh instance transformed into world units,
/// batched per material, and grouped into `render` / `collision` / `portals` /
/// `weather` regions so each layer gets its own toggle.
pub fn ass_scene_geometry(ass: &AssFile, render_only: bool) -> LoadedRenderModel {
    let mut mesh = MeshBuilder::new();
    let materials = ass_materials(ass);
    for instance in &ass.instances {
        let object = usize::try_from(instance.object_index).ok().and_then(|index| ass.objects.get(index));
        let Some(AssObjectPayload::Mesh { vertices, triangles }) = object.map(|object| &object.payload) else {
            continue;
        };
        if vertices.is_empty() || triangles.is_empty() {
            continue;
        }
        let region = ass_object_region(ass, triangles);
        if render_only && region != RENDER_REGION {
            continue;
        }

        let translation = point(&instance.local_translation);
        let placed = vertices.iter().map(|vertex| {
            let scaled = point(&vertex.position).map(|value| value * instance.local_scale);
            RenderModelVertex {
                position: to_world(place(&instance.local_rotation, translation, scaled)),
                normal: rotate(&instance.local_rotation, [vertex.normal.i, vertex.normal.j, vertex.normal.k]),
                ..Default::default()
            }
        });
        let Some(first) = mesh.append(placed) else { break };
        append_ass_batches(&mut mesh, &materials, triangles, region, vertices.len(), first);
    }
    mesh.materials = materials;
    mesh.build()
}

/// The ASS fallback for a standalone BSP keeps every object once, including
/// the Halo 2 recompile-marker layers. The source uses centimeters; only the
/// translations and definition positions need the world-unit conversion.
pub(super) fn instanced_ass_scene(ass: &AssFile) -> LoadedRenderModel {
    let mut slots = BTreeMap::new();
    let mut definitions: Vec<(usize, Vec<RenderMeshPlacement>)> = Vec::new();
    for instance in &ass.instances {
        let Some(index) = usize::try_from(instance.object_index).ok().filter(|&index| index < ass.objects.len()) else { continue };
        let slot = *slots.entry(index).or_insert_with(|| {
            definitions.push((index, Vec::new()));
            definitions.len() - 1
        });
        let axes = IDENTITY3.map(|axis| rotate(&instance.local_rotation, axis));
        definitions[slot].1.push(RenderMeshPlacement {
            transform: frame(axes, to_world(point(&instance.local_translation)), instance.local_scale),
            normal_axes: axes,
        });
    }
    let materials = ass_materials(ass);
    let mut model = LoadedRenderModel::default();
    let mut meshes = Vec::new();
    for (index, placements) in definitions {
        let AssObjectPayload::Mesh { vertices, triangles } = &ass.objects[index].payload else { continue };
        if vertices.is_empty() || triangles.is_empty() || u32::try_from(vertices.len()).is_err() {
            continue;
        }
        let region = ass_object_region(ass, triangles);
        let mut mesh = MeshBuilder::new();
        append_ass_batches(&mut mesh, &materials, triangles, region, vertices.len(), 0);
        if mesh.batches.is_empty() {
            continue;
        }
        let mut bytes = Vec::with_capacity(vertices.len() * LevelVertexLayout::Plain.stride() as usize);
        for vertex in vertices {
            let position = to_world(point(&vertex.position));
            mesh.bounds = mesh.bounds.with_point(position);
            for value in position.into_iter().chain(vertex.normal.to_array()).chain([0.0; 2]) {
                bytes.extend(value.to_le_bytes());
            }
        }
        if !model.regions.iter().any(|existing| existing.name == region) {
            model.regions.append(&mut mesh.regions);
        }
        meshes.push(InstancedRenderMesh {
            layout: LevelVertexLayout::Plain,
            vertices: bytes.into(),
            indices: mesh.indices.into(),
            streams: Box::default(),
            batches: mesh.batches,
            bounds: mesh.bounds,
            placements: placements.into(),
            source_piece: None,
        });
    }
    model.materials = materials;
    keep_instanced_meshes(&mut model, meshes);
    model
}

fn ass_materials(ass: &AssFile) -> Vec<RenderModelMaterial> {
    // The ASS keeps shader basenames rather than resolvable tag paths.
    let mut materials: Vec<_> = ass.materials.iter()
        .map(|material| RenderModelMaterial { surface: collision_surface(&material.name).to_owned(), ..Default::default() })
        .collect();
    if materials.is_empty() {
        materials.push(RenderModelMaterial::default());
    }
    materials
}

fn append_ass_batches(
    mesh: &mut MeshBuilder,
    materials: &[RenderModelMaterial],
    triangles: &[AssTriangle],
    region: &str,
    vertex_count: usize,
    first: u32,
) {
    let last_material = (materials.len() - 1).min(usize::from(u16::MAX)) as i32;
    // One batch per material, in order of first use. Borrow the source
    // triangles until their rebased indices can go straight into the mesh.
    let mut by_material: Vec<(i32, Vec<&AssTriangle>)> = Vec::new();
    for triangle in triangles {
        if triangle.v.iter().any(|&v| v as usize >= vertex_count) {
            continue;
        }
        let slot = by_material.iter().position(|(material, _)| *material == triangle.material).unwrap_or_else(|| {
            by_material.push((triangle.material, Vec::new()));
            by_material.len() - 1
        });
        by_material[slot].1.push(triangle);
    }
    for (material, triangles) in by_material {
        let material_index = material.clamp(0, last_material) as u16;
        let flat_color = match region {
            COLLISION_REGION => Some(collision_material_color(&materials[usize::from(material_index)].surface)),
            PORTAL_REGION => Some(PORTAL_COLOR),
            WEATHER_REGION => Some(WEATHER_COLOR),
            _ => None,
        };
        let start = mesh.indices.len();
        mesh.indices.reserve(triangles.len() * 3);
        mesh.indices.extend(triangles.into_iter().flat_map(|triangle| triangle.v.map(|v| first + v)));
        mesh.batch(
            start,
            RenderModelBatch {
                region_name: region.to_owned(),
                permutation_name: DEFAULT_PERMUTATION.to_owned(),
                material_index,
                flat_color,
                layer: region_layer(region),
                ..Default::default()
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::derived_geometry::COLLISION_COLOR;
    use crate::models::models::RenderModelLayer;
    use blam_tags::math::{RealPoint3d, RealRgbColor, RealVector3d, matrix_math::transform_point};
    use blam_tags::{AssInstance, AssMaterial, AssObject, AssVertex};

    /// A scene of one right triangle, a legs' length of 100, per material.
    fn scene(materials: &[&str]) -> AssFile {
        let vertex = |x: f32, y: f32| AssVertex {
            position: RealPoint3d { x, y, z: 0.0 },
            normal: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            color: RealRgbColor { red: 0.0, green: 0.0, blue: 0.0 },
            node_set: Vec::new(),
            uvs: Vec::new(),
        };
        let numbers = 0..materials.len() as i32;
        AssFile {
            materials: materials
                .iter()
                .map(|name| AssMaterial { name: (*name).to_owned(), material_name: String::new(), bm_strings: Vec::new() })
                .collect(),
            objects: numbers
                .clone()
                .map(|material| AssObject {
                    xref_filepath: String::new(),
                    xref_objectname: String::new(),
                    payload: AssObjectPayload::Mesh {
                        vertices: vec![vertex(0.0, 0.0), vertex(100.0, 0.0), vertex(0.0, 100.0)],
                        triangles: vec![AssTriangle { material, v: [0, 1, 2] }],
                    },
                })
                .collect(),
            instances: numbers.map(|object_index| AssInstance { object_index, ..Default::default() }).collect(),
            ..Default::default()
        }
    }

    /// The special layers land in their own regions with their own colors;
    /// ordinary shaders land in `render`, scaled and placed by their instance.
    #[test]
    fn scenes_split_into_layer_regions_and_apply_instance_transforms() {
        let mut ass = scene(&["some_shader", "+portal"]);
        ass.instances[0].local_translation = RealPoint3d { x: 100.0, y: 0.0, z: 0.0 };
        let model = ass_scene_geometry(&ass, false);
        let regions: Vec<&str> = model.regions.iter().map(|region| region.name.as_str()).collect();
        assert_eq!(regions, ["render", "portals"]);
        assert_eq!(model.vertices[0].position, [1.0, 0.0, 0.0], "100 cm along X is one world unit");
        assert_eq!(model.batches[0].flat_color, None, "shaders use the palette");
        assert_eq!(model.batches[1].flat_color, Some(PORTAL_COLOR));

        let render_only = ass_scene_geometry(&ass, true);
        assert!(render_only.batches.iter().all(|batch| batch.region_name == "render"));
        assert_eq!(render_only.vertices.len(), 3);
    }

    #[test]
    fn a_repeated_definition_is_packed_once_with_both_transforms() {
        let mut ass = scene(&["stone", "+portal"]);
        ass.instances.push(AssInstance {
            object_index: 0,
            local_translation: RealPoint3d { x: 300.0, y: 0.0, z: 0.0 },
            local_scale: 2.0,
            ..Default::default()
        });
        let model = instanced_ass_scene(&ass);
        let flat = ass_scene_geometry(&ass, false);
        assert!(model.vertices.is_empty() && model.indices.is_empty());
        assert_eq!(model.regions, flat.regions);
        assert_eq!(model.instanced_meshes.len(), 2);
        let stone = &model.instanced_meshes[0];
        assert_eq!(stone.vertices.len, 3 * LevelVertexLayout::Plain.stride());
        assert_eq!(stone.indices.iter().collect::<Vec<_>>(), [0, 1, 2]);
        assert_eq!(stone.placements.len(), 2);
        assert_eq!(transform_point(&stone.placements[1].transform, [1.0, 0.0, 0.0]), [5.0, 0.0, 0.0]);
        assert_eq!((model.bounds_min, model.bounds_max), (flat.bounds_min, flat.bounds_max));
        assert_eq!(model.instanced_meshes[1].batches[0].flat_color, Some(PORTAL_COLOR));
    }

    #[test]
    fn ass_batches_keep_first_valid_material_use_and_triangle_order() {
        let materials = vec![RenderModelMaterial::default(); 3];
        let triangles = [
            AssTriangle { material: 1, v: [3, 0, 1] },
            AssTriangle { material: 2, v: [2, 0, 1] },
            AssTriangle { material: 1, v: [0, 1, 2] },
            AssTriangle { material: 2, v: [1, 2, 0] },
        ];
        let mut mesh = MeshBuilder::new();
        append_ass_batches(&mut mesh, &materials, &triangles, RENDER_REGION, 3, 10);
        assert_eq!(mesh.indices, [12, 10, 11, 11, 12, 10, 10, 11, 12]);
        let batches: Vec<_> = mesh.batches.iter().map(|batch| (batch.material_index, batch.index_start, batch.index_count)).collect();
        assert_eq!(batches, [(2, 0, 6), (1, 6, 3)]);
    }

    /// Each `@` material's faces name its shader and take its color, the
    /// `@collision_only` marker's name nothing and keep collision's pink, and
    /// all of them stay in the one collision region.
    #[test]
    fn collision_faces_are_colored_and_named_by_collision_material() {
        let model = ass_scene_geometry(&scene(&["@rock", "@metal", "@collision_only", "stone"]), false);
        let collision: Vec<_> = model
            .batches
            .iter()
            .filter(|batch| batch.layer == RenderModelLayer::Collision && batch.region_name == COLLISION_REGION)
            .map(|batch| (model.materials[usize::from(batch.material_index)].surface.as_str(), batch.flat_color))
            .collect();
        assert_eq!(
            collision,
            [("rock", Some(collision_material_color("rock"))), ("metal", Some(collision_material_color("metal"))), ("", Some(COLLISION_COLOR))]
        );
        assert_eq!(model.regions.len(), 2, "one toggle for the layer, one for the shaders");
    }
}
