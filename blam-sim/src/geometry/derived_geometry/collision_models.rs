//! Collision meshes and import-report points use the same bind pose.

use std::collections::HashMap;

use blam_tags::jms::collision_jms_for_game;
use blam_tags::jms_split::MaterialLabel;
use blam_tags::game::Game;
use blam_tags::{JmsFile, JmsNode, TagFile};

use super::{COLLISION_COLOR, DEFAULT_PERMUTATION, MeshBuilder, SKINNING_NODE_LIMIT, face_normal, place, point, rotate, to_world};
use crate::models::models::{
    LoadedRenderModel, ModelErrorPoint, ModelErrorPrimitive, ModelErrorShape, RenderModelBatch, RenderModelLayer, RenderModelMaterial,
    RenderModelVertex,
};

/// Preserve a collision JMS's actual region/permutation cells and bone
/// influences. The generic derived-mesh path intentionally flattens both,
/// which is right for BSP helper layers but would make model collision static
/// and immune to the variant controls.
fn append_collision_jms(mesh: &mut MeshBuilder, jms: &JmsFile, skeleton: Option<&[JmsNode]>) {
    let node_map = skeleton.map(|target| {
        jms.nodes
            .iter()
            .map(|source| target.iter().position(|node| node.name == source.name))
            .collect::<Vec<_>>()
    });
    // Each region and permutation's faces, by collision material: a batch
    // each, so every material takes its own color and Inspect names it.
    let mut cells: Vec<(String, String, String, Vec<RenderModelVertex>)> = Vec::new();
    // Each (material, region) pair's cell, found once: the names below are
    // parsed and compared only the first time a pair turns up.
    let mut cell_of: HashMap<(Option<usize>, i32), usize> = HashMap::new();

    for triangle in &jms.triangles {
        let corners = triangle.v.map(|index| jms.vertices.get(index as usize));
        let [Some(a), Some(b), Some(c)] = corners else {
            continue;
        };
        let source_vertices = [a, b, c];
        let positions = source_vertices.map(|vertex| to_world(point(&vertex.position)));
        let normal = face_normal(positions[0], positions[1], positions[2]);
        // A negative material is a face with none: it keeps the plain
        // collision color rather than taking material 0's name and color.
        let material_index = usize::try_from(triangle.material)
            .ok()
            .filter(|&index| index < jms.materials.len());
        let key = (material_index, triangle.region.max(0));
        let index = *cell_of.entry(key).or_insert_with(|| {
            let material = material_index.and_then(|index| jms.materials.get(index));
            // CE emits "{permutation} {region}" verbatim, with a separate
            // region table. Both names can contain spaces. Only use the
            // table if it matches the complete suffix; ordinary JMS labels
            // may carry a slot or LOD and override the triangle's region.
            let cell = material.and_then(|m| {
                let region = jms.regions.get(usize::try_from(triangle.region).ok()?)?;
                let permutation = m.material_name.strip_suffix(region)?.strip_suffix(' ')?;
                let parsed = MaterialLabel::parse(&m.material_name);
                (!region.is_empty() && !permutation.is_empty() && parsed.slot.is_none() && parsed.lod.is_none())
                    .then(|| (region.clone(), permutation.to_owned()))
            });
            let label = material.filter(|_| cell.is_none()).map(|material| MaterialLabel::parse(&material.material_name));
            let (region_name, permutation_name) = if let Some(cell) = cell {
                cell
            } else if let Some(label) = label
                .as_ref()
                .filter(|label| label.region != "default" || label.permutation != "default")
            {
                (label.region.clone(), label.permutation.clone())
            } else if !jms.regions.is_empty() {
                (
                    jms.regions
                        .get(triangle.region.max(0) as usize)
                        .cloned()
                        .unwrap_or_else(|| DEFAULT_PERMUTATION.to_owned()),
                    DEFAULT_PERMUTATION.to_owned(),
                )
            } else {
                let label = label.unwrap_or_else(|| MaterialLabel::parse("default default"));
                (label.region, label.permutation)
            };
            // Borrowed to find the face's cell; owned only by a new cell.
            let surface = material.map_or("", |material| material.name.as_str());
            cells
                .iter()
                .position(|(region, permutation, material, _)| {
                    region == &region_name && permutation == &permutation_name && material == surface
                })
                .unwrap_or_else(|| {
                    cells.push((region_name, permutation_name, surface.to_owned(), Vec::new()));
                    cells.len() - 1
                })
        });
        let cell = &mut cells[index].3;
        for (source, position) in source_vertices.into_iter().zip(positions) {
            let mut indices = [0.0; 4];
            let mut weights = [0.0; 4];
            let mut count = 0;
            for &(source_index, weight) in &source.node_sets {
                if count == 4 || source_index < 0 || weight <= 0.0 {
                    continue;
                }
                let target_index = if let Some(map) = &node_map {
                    let Some(target_index) = map.get(source_index as usize).copied().flatten()
                    else {
                        continue;
                    };
                    target_index
                } else {
                    source_index as usize
                };
                if target_index >= SKINNING_NODE_LIMIT {
                    continue;
                }
                indices[count] = target_index as f32;
                weights[count] = weight;
                count += 1;
            }
            let weight_sum: f32 = weights.iter().sum();
            if weight_sum > f32::EPSILON {
                for weight in &mut weights {
                    *weight /= weight_sum;
                }
            }
            cell.push(RenderModelVertex {
                position,
                normal,
                node_indices: indices,
                node_weights: weights,
                ..Default::default()
            });
        }
    }

    for (region_name, permutation_name, surface, vertices) in cells {
        let count = vertices.len() as u32;
        let Some(first) = mesh.append(vertices.into_iter()) else { continue };
        let start = mesh.indices.len();
        mesh.indices.extend(first..first + count);
        let flat_color = Some(collision_material_color(&surface));
        let material_index = mesh.material(RenderModelMaterial { surface, ..Default::default() });
        mesh.batch(
            start,
            RenderModelBatch { region_name, permutation_name, material_index, flat_color, layer: RenderModelLayer::Collision, ..Default::default() },
        );
    }
}

/// The color a collision material's faces draw in: the same for a name
/// wherever it is, its hue picked from the name, steering clear of the
/// pinks Inspect outlines collision in. Unnamed faces keep collision's pink.
pub(super) fn collision_material_color(name: &str) -> [u8; 3] {
    if name.is_empty() {
        return COLLISION_COLOR;
    }
    // FNV-1a, stable from run to run, unlike the standard library's hasher.
    let hash = name
        .to_ascii_lowercase()
        .bytes()
        .fold(0x811c_9dc5_u32, |hash, byte| (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193));
    // 300 of the wheel's 360 degrees: all but 290-350, the pinks.
    let mut hue = (hash % 300) as f32;
    if hue >= 290.0 {
        hue += 60.0;
    }
    // A second hash byte varies the shade, so neighboring hues still part.
    let value = if (hash >> 16) & 1 == 0 { 0.92 } else { 0.72 };
    blam_tags::math::color_math::hsv_to_rgb_halo2([hue / 360.0, 0.6, value])
        .map(|channel| (channel * 255.0).round() as u8)
}

/// A collision tag (`coll`, or H1 `model_collision_geometry`) as solid flat
/// geometry, posed by `skeleton` when the owning model supplies one.
pub fn collision_model_geometry(tag: &TagFile, skeleton: Option<&[JmsNode]>) -> Result<LoadedRenderModel, String> {
    let jms = collision_jms_for_game(tag, skeleton).map_err(|error| error.to_string())?;
    let mut mesh = MeshBuilder::new();
    append_collision_jms(&mut mesh, &jms, skeleton);
    mesh.finish("collision model")
}

/// Collision BSP vertices are converted from bone-local coordinates into the
/// render skeleton's bind pose by [`collision_jms_for_game`].
/// Tool-report points use the same local coordinates and influences, so apply
/// the identical bind transform. Only the collision tag's node names are
/// needed to remap its report influences into the render skeleton.
pub(crate) fn pose_collision_reports(errors: &mut [ModelErrorPrimitive], tag: &TagFile, skeleton: &[JmsNode]) {
    if errors.is_empty() {
        return;
    }
    let classic = Game::of(tag) == Game::Halo1;
    let node_map: Vec<_> = tag.root().elements("nodes")
        .iter()
        .map(|source| {
            let name = source.read_string_id("name").or_else(|| classic.then(|| source.read_string("name")).flatten()).unwrap_or_default();
            skeleton.iter().position(|node| node.name == name)
        })
        .collect();
    pose_collision_errors(errors, &node_map, skeleton);
}

fn pose_collision_errors(errors: &mut [ModelErrorPrimitive], node_map: &[Option<usize>], skeleton: &[JmsNode]) {
    let pose_point = |point: &mut ModelErrorPoint| {
        let posed = pose_collision_value(point.position, point, node_map, skeleton, true);
        if posed.total_weight > f32::EPSILON {
            point.position = posed.value.map(|component| component / posed.total_weight);
            point.node_indices = posed.node_indices;
            point.node_weights = posed.node_weights.map(|weight| weight / posed.total_weight);
        }
    };
    let pose_direction = |point: &ModelErrorPoint, direction: &mut [f32; 3]| {
        let posed = pose_collision_value(*direction, point, node_map, skeleton, false);
        let length = posed
            .value
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        if posed.total_weight > f32::EPSILON && length > f32::EPSILON {
            *direction = posed.value.map(|component| component / length);
        }
    };

    for error in errors {
        match &mut error.shape {
            ModelErrorShape::Point(point) => pose_point(point),
            ModelErrorShape::Vector { point, normal, .. } => {
                pose_direction(point, normal);
                pose_point(point);
            }
            ModelErrorShape::Polyline(points) | ModelErrorShape::Face(points) => {
                for point in points {
                    pose_point(point);
                }
            }
        }
    }
}

struct PosedCollisionValue {
    value: [f32; 3],
    total_weight: f32,
    node_indices: [i16; 4],
    node_weights: [f32; 4],
}

fn pose_collision_value(
    value: [f32; 3],
    influences: &ModelErrorPoint,
    node_map: &[Option<usize>],
    skeleton: &[JmsNode],
    include_translation: bool,
) -> PosedCollisionValue {
    let mut posed = PosedCollisionValue {
        value: [0.0; 3],
        total_weight: 0.0,
        node_indices: [-1; 4],
        node_weights: [0.0; 4],
    };
    for slot in 0..4 {
        let source_index = influences.node_indices[slot];
        let weight = influences.node_weights[slot];
        if source_index < 0 || weight <= 0.0 {
            continue;
        }
        let Some(target_index) = node_map.get(source_index as usize).copied().flatten() else {
            continue;
        };
        let Some(node) = skeleton.get(target_index) else {
            continue;
        };
        let transformed = if include_translation {
            place(&node.rotation, to_world(point(&node.translation)), value)
        } else {
            rotate(&node.rotation, value)
        };
        for axis in 0..3 {
            posed.value[axis] += weight * transformed[axis];
        }
        posed.node_indices[slot] = target_index as i16;
        posed.node_weights[slot] = weight;
        posed.total_weight += weight;
    }
    posed
}

#[cfg(test)]
mod tests {
    use super::super::tests::jms_triangle_vertices;
    use super::*;
    use crate::models::models::MODEL_ERROR_FALLBACK_COLOR;
    use blam_tags::math::{RealPoint3d, RealQuaternion};
    use blam_tags::{JmsMaterial, JmsTriangle};

    fn node(name: &str, translation: RealPoint3d, rotation: RealQuaternion) -> JmsNode {
        JmsNode { name: name.to_owned(), parent: -1, rotation, translation }
    }

    fn rest(name: &str) -> JmsNode {
        node(name, RealPoint3d::ZERO, RealQuaternion::IDENTITY)
    }

    fn built(jms: &JmsFile, skeleton: Option<&[JmsNode]>) -> LoadedRenderModel {
        let mut mesh = MeshBuilder::new();
        append_collision_jms(&mut mesh, jms, skeleton);
        mesh.build()
    }

    /// The cell a Halo CE material label names wins over the JMS's region
    /// table, or every triangle would be the first region's `default`.
    #[test]
    fn cells_keep_variant_names_and_remap_bones_by_name() {
        let mut vertices = jms_triangle_vertices();
        for vertex in &mut vertices {
            vertex.node_sets = vec![(0, 1.0)];
        }
        let jms = JmsFile {
            nodes: vec![rest("spine")],
            regions: vec!["wrong fallback".to_owned()],
            materials: vec![JmsMaterial { name: "metal".to_owned(), material_name: "(1) major armor".to_owned() }],
            vertices,
            triangles: vec![JmsTriangle { material: 0, v: [0, 1, 2], region: 0 }],
            ..Default::default()
        };
        let model = built(&jms, Some(&[rest("pelvis"), rest("spine")]));
        assert_eq!(model.batches[0].region_name, "armor");
        assert_eq!(model.batches[0].permutation_name, "major");
        assert_eq!(model.batches[0].layer, RenderModelLayer::Collision);
        assert_eq!(model.vertices[0].node_indices[0], 1.0);
        assert_eq!(model.vertices[0].node_weights[0], 1.0);
        assert_eq!(model.regions[0].permutations, ["major"]);
    }

    /// A face of no material (a negative index) does not take material 0's
    /// name and color.
    #[test]
    fn a_face_with_no_material_takes_no_surface() {
        let jms = JmsFile {
            materials: vec![JmsMaterial { name: "metal".to_owned(), material_name: "default default".to_owned() }],
            vertices: jms_triangle_vertices(),
            triangles: vec![JmsTriangle { material: -1, v: [0, 1, 2], region: 0 }],
            ..Default::default()
        };
        let model = built(&jms, None);
        assert_eq!(model.batches.len(), 1);
        assert_eq!(model.materials[usize::from(model.batches[0].material_index)].surface, "");
        assert_eq!(model.batches[0].flat_color, Some(COLLISION_COLOR));
    }

    #[test]
    fn error_points_follow_the_same_bind_pose_as_the_mesh() {
        let half_turn = std::f32::consts::FRAC_1_SQRT_2;
        let quarter_turn = RealQuaternion { i: half_turn, j: 0.0, k: 0.0, w: half_turn };
        let skeleton = [rest("pelvis"), node("spine", RealPoint3d { x: 100.0, y: 200.0, z: 300.0 }, quarter_turn)];
        let point = ModelErrorPoint { position: [0.0, 1.0, 0.0], node_indices: [0, -1, -1, -1], node_weights: [1.0, 0.0, 0.0, 0.0] };
        let mut errors = [ModelErrorPrimitive {
            label: "open edge".into(),
            non_critical: false,
            color: MODEL_ERROR_FALLBACK_COLOR,
            layer: RenderModelLayer::Collision,
            shape: ModelErrorShape::Vector { point, normal: [0.0, 1.0, 0.0], length: 1.0 },
        }];
        pose_collision_errors(&mut errors, &[Some(1)], &skeleton);
        let ModelErrorShape::Vector { point, normal, .. } = &errors[0].shape else {
            panic!("expected vector error");
        };
        assert_eq!(point.node_indices[0], 1, "bone remapped by name");
        for (at, expected) in point.position.into_iter().zip([1.0, 2.0, 4.0]) {
            assert!((at - expected).abs() < 0.001, "{:?}", point.position);
        }
        assert!(normal[1].abs() < 0.001 && (normal[2] - 1.0).abs() < 0.001);
    }

    #[test]
    fn materials_take_steady_colors_clear_of_pink() {
        assert_eq!(collision_material_color(""), COLLISION_COLOR);
        assert_eq!(collision_material_color("cyborg_armor"), collision_material_color("Cyborg_Armor"));
        assert_ne!(collision_material_color("rock"), collision_material_color("metal"));
        for name in (0..500).map(|index| format!("material_{index}")) {
            let [r, g, b] = collision_material_color(&name).map(|channel| f32::from(channel) / 255.0);
            let (max, min) = (r.max(g).max(b), r.min(g).min(b));
            // The hue, in degrees: collision's pink is about 320.
            let hue = if max == r {
                60.0 * ((g - b) / (max - min)).rem_euclid(6.0)
            } else if max == g {
                60.0 * ((b - r) / (max - min) + 2.0)
            } else {
                60.0 * ((r - g) / (max - min) + 4.0)
            };
            assert!(!(291.0..349.0).contains(&hue), "{name}: hue {hue}");
        }
    }
}
