//! ASS scenes as display geometry: one region per layer, instances placed.

use blam_tags::{AssFile, AssObjectPayload, AssTriangle};

use super::collision_models::collision_material_color;
use super::{
    COLLISION_REGION, DEFAULT_PERMUTATION, MeshBuilder, PORTAL_COLOR, PORTAL_REGION, RENDER_REGION, WEATHER_COLOR, WEATHER_REGION, place, point,
    region_layer, rotate, to_world,
};
use crate::models::models::{LoadedRenderModel, RenderModelBatch, RenderModelMaterial, RenderModelVertex};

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
    // One material per ASS material, so the flat palette still varies across a
    // BSP's shaders. Untextured on purpose: the ASS keeps shader basenames,
    // not resolvable tag paths.
    for material in &ass.materials {
        mesh.material(RenderModelMaterial { surface: collision_surface(&material.name).to_owned(), ..Default::default() });
    }
    if mesh.materials.is_empty() {
        mesh.material(RenderModelMaterial::default());
    }
    let last_material = i32::try_from(mesh.materials.len() - 1).unwrap_or(i32::MAX).min(i32::from(u16::MAX));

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

        // A batch per material, so per-shader palette colors survive.
        let mut by_material: Vec<(i32, Vec<u32>)> = Vec::new();
        for triangle in triangles {
            if triangle.v.iter().any(|&v| v as usize >= vertices.len()) {
                continue;
            }
            let slot = by_material.iter().position(|(material, _)| *material == triangle.material).unwrap_or_else(|| {
                by_material.push((triangle.material, Vec::new()));
                by_material.len() - 1
            });
            by_material[slot].1.extend(triangle.v.map(|v| first + v));
        }
        for (material, indices) in by_material {
            let material_index = material.clamp(0, last_material) as u16;
            let flat_color = match region {
                // By collision material, as a tag-built BSP's and a `coll`
                // tag's faces are; the marker's keep collision pink.
                COLLISION_REGION => Some(collision_material_color(&mesh.materials[usize::from(material_index)].surface)),
                PORTAL_REGION => Some(PORTAL_COLOR),
                WEATHER_REGION => Some(WEATHER_COLOR),
                _ => None,
            };
            let start = mesh.indices.len();
            mesh.indices.extend(indices);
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
    mesh.build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::derived_geometry::COLLISION_COLOR;
    use crate::models::models::RenderModelLayer;
    use blam_tags::math::{RealPoint3d, RealRgbColor, RealVector3d};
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
