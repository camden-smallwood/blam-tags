//! Display geometry derived from non-render tags: collision models, physics
//! models, structure BSPs and ASS scenes, as plain meshes. It owns the
//! conversion of blam-tags' JMS and ASS scenes and of physics primitives;
//! reading drawn geometry and drawing belong elsewhere.

use blam_tags::game::Game;
use blam_tags::math::real_math::{Aabb, cross, length, minus};
use blam_tags::math::{RealPoint3d, RealQuaternion, RealVector3d};
use blam_tags::{JmsFile, TagHandle};
use blam_tags_definitions::runtime::TagReference;

use crate::models::models::{LoadedObject, LoadedRenderModel, RenderModelBatch, RenderModelLayer, RenderModelMaterial, RenderModelVertex};
use crate::models::render_model_markers::RenderModelPreviewRegion;
use crate::tag_files::Tags;

pub mod ass_scene;
pub mod collision_models;
pub mod model_overlays;
pub mod physics_models;
pub mod structure_bsp;

pub use collision_models::collision_model_geometry;
pub use physics_models::physics_model_geometry;
pub use structure_bsp::{structure_bsp_geometry, structure_bsp_object};

use collision_models::collision_material_color;

/// JMS and ASS positions are world units × 100 (centimeters); a drawn mesh is
/// in world units, and an overlay on one must agree.
const JMS_SCALE: f32 = 100.0;

pub const COLLISION_REGION: &str = "collision";
pub const PHYSICS_REGION: &str = "physics";
const RENDER_REGION: &str = "render";
const PORTAL_REGION: &str = "portals";
const WEATHER_REGION: &str = "weather";
const DEFAULT_PERMUTATION: &str = "default";

/// Fixed overlay colors, chosen apart from the render palette so a collision
/// or physics layer reads at a glance no matter what it overlaps.
pub const COLLISION_COLOR: [u8; 3] = [0xED, 0x5E, 0xBE];
pub const PHYSICS_COLOR: [u8; 3] = [0xFF, 0x56, 0x56];
const PORTAL_COLOR: [u8; 3] = [120, 196, 176];
const WEATHER_COLOR: [u8; 3] = [150, 168, 200];

/// Skinning reaches this many nodes; a vertex of a later one stays where the
/// bind pose puts it.
const SKINNING_NODE_LIMIT: usize = 256;

/// A corner of a flat triangle: its position and the face's normal.
type Corner = ([f32; 3], [f32; 3]);

fn point(p: &RealPoint3d) -> [f32; 3] {
    [p.x, p.y, p.z]
}

fn rotate(q: &RealQuaternion, v: [f32; 3]) -> [f32; 3] {
    let r = q.rotate(RealVector3d {
        i: v[0],
        j: v[1],
        k: v[2],
    });
    [r.i, r.j, r.k]
}

/// A JMS or ASS position, in centimeters, in world units.
fn to_world(p: [f32; 3]) -> [f32; 3] {
    [p[0] / JMS_SCALE, p[1] / JMS_SCALE, p[2] / JMS_SCALE]
}

/// `local` turned by `q`, then moved to `at`.
fn place(q: &RealQuaternion, at: [f32; 3], local: [f32; 3]) -> [f32; 3] {
    let r = rotate(q, local);
    [r[0] + at[0], r[1] + at[1], r[2] + at[2]]
}

fn face_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let n = cross(minus(b, a), minus(c, a));
    let length = length(n);
    if length <= f32::EPSILON {
        [0.0, 0.0, 1.0]
    } else {
        [n[0] / length, n[1] / length, n[2] / length]
    }
}

/// The triangles of a convex polygon, fanned from its first corner.
fn push_fan(corners: &mut Vec<Corner>, ring: &[[f32; 3]]) {
    let Some((&first, rest)) = ring.split_first() else { return };
    for pair in rest.windows(2) {
        let normal = face_normal(first, pair[0], pair[1]);
        corners.extend([first, pair[0], pair[1]].map(|position| (position, normal)));
    }
}

/// The layer a derived region draws on: collision and physics as the
/// translucent overlays, whichever path (tag or ASS scene) built them.
fn region_layer(region_name: &str) -> RenderModelLayer {
    match region_name {
        COLLISION_REGION => RenderModelLayer::Collision,
        PHYSICS_REGION => RenderModelLayer::Physics,
        _ => RenderModelLayer::Render,
    }
}

/// A plain mesh while its parts are appended. Its bounds hold every vertex,
/// so nobody walks the vertices again for them.
struct MeshBuilder {
    regions: Vec<RenderModelPreviewRegion>,
    vertices: Vec<RenderModelVertex>,
    indices: Vec<u32>,
    batches: Vec<RenderModelBatch>,
    materials: Vec<RenderModelMaterial>,
    bounds: Aabb,
}

impl MeshBuilder {
    fn new() -> Self {
        Self { regions: Vec::new(), vertices: Vec::new(), indices: Vec::new(), batches: Vec::new(), materials: Vec::new(), bounds: Aabb::EMPTY }
    }

    /// Appends `vertices`; the number of the first. `None`: they are more than
    /// 32-bit indices can still name, and none was appended.
    fn append(&mut self, vertices: impl ExactSizeIterator<Item = RenderModelVertex>) -> Option<u32> {
        let first = u32::try_from(self.vertices.len()).ok()?;
        first.checked_add(u32::try_from(vertices.len()).ok()?)?;
        let bounds = &mut self.bounds;
        self.vertices.extend(vertices.inspect(|vertex| *bounds = bounds.with_point(vertex.position)));
        Some(first)
    }

    /// Adds a material; its number, which a batch holds in 16 bits.
    fn material(&mut self, material: RenderModelMaterial) -> u16 {
        let number = self.materials.len().min(usize::from(u16::MAX)) as u16;
        self.materials.push(material);
        number
    }

    /// Adds `batch` over the indices from `start` to the end, and its region
    /// and permutation where they are new. Nothing without an index.
    fn batch(&mut self, start: usize, batch: RenderModelBatch) {
        let count = self.indices.len() - start;
        if count == 0 {
            return;
        }
        let permutations = match self.regions.iter().position(|region| region.name == batch.region_name) {
            Some(region) => &mut self.regions[region].permutations,
            None => {
                self.regions.push(RenderModelPreviewRegion { name: batch.region_name.clone(), permutations: Vec::new() });
                let last = self.regions.len() - 1;
                &mut self.regions[last].permutations
            }
        };
        if !permutations.contains(&batch.permutation_name) {
            permutations.push(batch.permutation_name.clone());
        }
        self.batches.push(RenderModelBatch { index_start: start as u32, index_count: count as u32, ..batch });
    }

    /// Appends flat triangles, three `corners` each in world units, as one
    /// batch in `color`. The region's one permutation makes the region list its
    /// toggle. `surface`: the collision material they are of, else empty.
    fn flat_batch(&mut self, region_name: &str, color: [u8; 3], surface: &str, corners: &[Corner]) {
        if corners.is_empty() {
            return;
        }
        let vertices = corners.iter().map(|&(position, normal)| RenderModelVertex { position, normal, ..Default::default() });
        let Some(first) = self.append(vertices) else { return };
        let start = self.indices.len();
        self.indices.extend(first..first + corners.len() as u32);
        let material_index = self.material(RenderModelMaterial { surface: surface.to_owned(), ..Default::default() });
        self.batch(
            start,
            RenderModelBatch {
                region_name: region_name.to_owned(),
                permutation_name: DEFAULT_PERMUTATION.to_owned(),
                material_index,
                flat_color: Some(color),
                layer: region_layer(region_name),
                ..Default::default()
            },
        );
    }

    /// A collision layer's faces as one batch a collision material, each named
    /// by its material and colored by it, as a `coll` tag's are: the Inspect
    /// box names the material under the pointer. All in the one `collision`
    /// region, whose toggle shows them all.
    fn collision_batches(&mut self, by_surface: &[(String, Vec<Corner>)]) {
        for (surface, corners) in by_surface {
            self.flat_batch(COLLISION_REGION, collision_material_color(surface), surface, corners);
        }
    }

    /// The model as it stands. Without a vertex its bounds are the origin.
    fn build(self) -> LoadedRenderModel {
        let bounds = if self.bounds.is_empty() { Aabb::default() } else { self.bounds };
        LoadedRenderModel {
            regions: self.regions,
            vertices: self.vertices.into(),
            indices: self.indices.into(),
            batches: self.batches,
            materials: self.materials,
            bounds_min: bounds.min,
            bounds_max: bounds.max,
            ..Default::default()
        }
    }

    /// [`Self::build`], or why there is nothing to show of the `what`.
    fn finish(self, what: &str) -> Result<LoadedRenderModel, String> {
        if self.vertices.is_empty() {
            return Err(nothing_to_show(what));
        }
        Ok(self.build())
    }
}

fn nothing_to_show(what: &str) -> String {
    format!("This {what} has no previewable geometry.")
}

/// The object of an opened tag that is a mesh of its own.
fn object_of_mesh(raw: &TagHandle, model: LoadedRenderModel, tags: &Tags) -> LoadedObject {
    let game = crate::models::render_models::game_of(raw, tags.game());
    let model = LoadedRenderModel { game, generation: Some(Game::of(raw)), ..model };
    LoadedObject::mesh_with_tags(&raw.key, model, tags)
}

/// A Halo CE structure BSP's collision JMS as the `collision` layer, a batch
/// for each collision material, in the order each material is first met. A face
/// whose material index names none takes no surface. Normals are the faces'
/// own: the collision JMS writes a constant one.
fn append_jms_collision_by_material(mesh: &mut MeshBuilder, jms: &JmsFile) {
    let mut by_surface: Vec<(String, Vec<Corner>)> = Vec::new();
    for triangle in &jms.triangles {
        let corners = triangle.v.map(|index| jms.vertices.get(index as usize));
        let [Some(a), Some(b), Some(c)] = corners else {
            continue;
        };
        let positions = [a, b, c].map(|vertex| to_world(point(&vertex.position)));
        let normal = face_normal(positions[0], positions[1], positions[2]);
        let surface = usize::try_from(triangle.material)
            .ok()
            .and_then(|index| jms.materials.get(index))
            .map_or("", |material| material.name.as_str());
        let slot = match by_surface.iter().position(|(name, _)| name == surface) {
            Some(slot) => slot,
            None => {
                by_surface.push((surface.to_owned(), Vec::new()));
                by_surface.len() - 1
            }
        };
        by_surface[slot].1.extend(positions.map(|position| (position, normal)));
    }
    mesh.collision_batches(&by_surface);
}

/// A collision or physics tag opened on its own. Neither carries render
/// geometry: collision BSPs are walked into triangles, physics primitives
/// tessellated. Posed on the skeleton of the `.model` that owns it when one is
/// found, else as stored, bone by bone round the origin.
pub fn collision_or_physics_object(tag: &TagReference, tags: &Tags) -> Result<LoadedObject, String> {
    let raw = tags.raw(tag).map_err(|error| error.to_string())?;
    let skeleton = model_overlays::owning_skeleton(tags, &tag.path);
    let (mut model, layer) = if raw.key.group == u32::from_be_bytes(*b"coll") {
        (collision_model_geometry(&raw, skeleton.as_deref())?, RenderModelLayer::Collision)
    } else {
        (physics_model_geometry(&raw, skeleton.as_deref())?, RenderModelLayer::Physics)
    };
    if crate::render::render_error_report::has_model_errors(&raw.root()) {
        model.error_sources.push(crate::models::models::ModelErrorSource { tag: tag.clone(), layer });
    }
    Ok(object_of_mesh(&raw, model, tags))
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::{JmsMaterial, JmsTriangle, JmsVertex};

    /// Three corners of a right triangle with legs of 100, one world unit.
    pub(super) fn jms_triangle_vertices() -> Vec<JmsVertex> {
        [(0.0, 0.0), (100.0, 0.0), (0.0, 100.0)]
            .into_iter()
            .map(|(x, y)| JmsVertex {
                position: RealPoint3d { x, y, z: 0.0 },
                normal: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
                tangent: None,
                binormal: None,
                node_sets: Vec::new(),
                uvs: Vec::new(),
                color: None,
            })
            .collect()
    }

    #[test]
    fn a_fan_covers_a_convex_ring() {
        let ring = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let mut corners = Vec::new();
        push_fan(&mut corners, &ring);
        assert_eq!(corners.iter().map(|corner| corner.0).collect::<Vec<_>>(), [ring[0], ring[1], ring[2], ring[0], ring[2], ring[3]]);
        assert!(corners.iter().all(|corner| corner.1 == [0.0, 0.0, 1.0]));
        push_fan(&mut corners, &ring[..2]);
        assert_eq!(corners.len(), 6, "two corners are no face");
    }

    #[test]
    fn batches_name_their_own_vertices_and_regions() {
        let mut mesh = MeshBuilder::new();
        let corners = |x: f32| [0.0, 1.0, 2.0].map(|y| ([x, y, 0.0], [0.0, 0.0, 1.0]));
        mesh.flat_batch(PORTAL_REGION, PORTAL_COLOR, "", &corners(3.0));
        mesh.flat_batch(COLLISION_REGION, COLLISION_COLOR, "rock", &[]);
        mesh.collision_batches(&[("rock".to_owned(), corners(5.0).to_vec()), (String::new(), corners(-4.0).to_vec())]);
        let model = match mesh.finish("test") {
            Ok(model) => model,
            Err(error) => panic!("{error}"),
        };
        let batches: Vec<_> = model.batches.iter().map(|batch| (batch.region_name.as_str(), batch.material_index, batch.index_start, batch.index_count)).collect();
        assert_eq!(batches, [("portals", 0, 0, 3), ("collision", 1, 3, 3), ("collision", 2, 6, 3)]);
        assert_eq!(model.indices[..], [0, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(model.materials[1].surface, "rock");
        assert_eq!(model.batches[2].flat_color, Some(COLLISION_COLOR), "faces of no material keep the plain color");
        assert_eq!(model.regions.len(), 2);
        assert_eq!((model.bounds_min, model.bounds_max), ([-4.0, 0.0, 0.0], [5.0, 2.0, 0.0]));
        assert!(MeshBuilder::new().finish("test").is_err());
    }

    /// Faces on alternating materials still make one batch a material.
    #[test]
    fn a_halo_ce_bsps_collision_is_batched_by_material() {
        let triangle = |material| JmsTriangle { material, v: [0, 1, 2], region: 0 };
        let material = |name: &str| JmsMaterial { name: name.to_owned(), material_name: String::new() };
        let jms = JmsFile {
            vertices: jms_triangle_vertices(),
            materials: vec![material("grass"), material("rock")],
            triangles: vec![triangle(0), triangle(1), triangle(0), triangle(-1)],
            ..Default::default()
        };
        let mut mesh = MeshBuilder::new();
        append_jms_collision_by_material(&mut mesh, &jms);
        let model = mesh.build();
        let surfaces: Vec<_> = model.batches.iter().map(|batch| (model.materials[usize::from(batch.material_index)].surface.as_str(), batch.index_count)).collect();
        assert_eq!(surfaces, [("grass", 6), ("rock", 3), ("", 3)]);
        assert_eq!(model.vertices[1].position, [1.0, 0.0, 0.0], "world units");
        assert_eq!(model.vertices[1].normal, [0.0, 0.0, 1.0]);
    }

    /// The kit's own collision and physics models build their meshes, and a
    /// shipped BSP its render layer beside the others.
    #[test]
    fn real_kit_collision_physics_and_bsp_tags_build_previews() {
        use crate::tag_files::test_kits::{kit, kit_root, tags_under};
        use blam_tags::game::GameId;
        let (Some(root), Some(kit)) = (kit_root(GameId::Halo3), kit(GameId::Halo3)) else { return };
        let tags = kit.tags();
        let folder = root.join("objects").join("vehicles");
        for (extension, group, build) in [
            ("collision_model", *b"coll", collision_model_geometry as fn(&blam_tags::TagFile, Option<&[blam_tags::JmsNode]>) -> Result<LoadedRenderModel, String>),
            ("physics_model", *b"phmo", physics_model_geometry),
        ] {
            let paths = tags_under(&root, &folder, extension);
            assert!(!paths.is_empty(), "the kit's vehicles have {extension} tags");
            let mut built = 0;
            for path in paths.into_iter().take(10) {
                let reference = TagReference { group: Some(u32::from_be_bytes(group)), path };
                let raw = tags.raw(&reference).unwrap_or_else(|error| panic!("{}: {error}", reference.path));
                // A tag with nothing to show says so; what builds has vertices.
                if let Ok(model) = build(&raw, None) {
                    assert!(!model.vertices.is_empty(), "{}", reference.path);
                    built += 1;
                }
            }
            assert!(built > 0, "no {extension} of the kit's vehicles built");
        }
        let bsp = TagReference { group: Some(u32::from_be_bytes(*b"sbsp")), path: r"levels\dlc\sidewinder\sidewinder".to_owned() };
        let model = structure_bsp_geometry(&bsp, false, &tags).unwrap_or_else(|error| panic!("{error}"));
        assert!(!model.vertices.is_empty());
        assert!(model.regions.iter().any(|region| region.name == RENDER_REGION), "no render layer");
        assert!(model.regions.iter().any(|region| region.name == COLLISION_REGION), "no collision layer");
    }
}
