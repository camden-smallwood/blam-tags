//! Structure BSPs as display geometry: their drawn meshes, each where it is
//! placed, or their ASS scene; the cluster portals and the collision.

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_tags::game::Game;
use blam_tags::geometry::{CollisionEdge, collision_ring};
use blam_tags::math::RealMatrix4x3;
use blam_tags::math::matrix_math::{frame, transform_point};
use blam_tags::math::real_math::{Aabb, IDENTITY3, basis_apply};
use blam_tags::render_geometry::{GeometryParams, IndexRange, RenderGeometry};
use blam_tags::render_model::RenderMeshPart;
use blam_tags::{AssFile, Column, JmsFile, Reads, TagBlock, TagFile, TagHandle, TagLoadError, TagStruct, Want};
use blam_tags_definitions::runtime::TagReference;

use super::ass_scene::{ass_scene_geometry, instanced_ass_scene};
use super::{
    Corner, DEFAULT_PERMUTATION, MeshBuilder, PORTAL_COLOR, PORTAL_REGION, RENDER_REGION, append_jms_collision_by_material,
    nothing_to_show, object_of_mesh, push_fan,
};
use crate::models::models::{
    InstancedRenderMesh, LoadedObject, LoadedRenderModel, ModelErrorSource, RenderModelBatch, RenderModelLayer, RenderModelMaterial,
    RenderMeshPlacement, RenderModelVertex,
};
use crate::models::render_model_markers::RenderModelPreviewRegion;
use crate::render::render_error_report::has_model_errors;
use crate::structures::structures::StructureBspModel;
use crate::tag_files::Tags;

/// A structure BSP as one plain mesh in world space for callers that require
/// baked vertices, including the scenario composite. A standalone preview
/// uses [`structure_bsp_object`] instead.
/// `render_only` leaves the collision, portal and weather layers out. A layer
/// that does not decode, though the BSP draws, is noted.
pub fn structure_bsp_geometry(tag: &TagReference, render_only: bool, tags: &Tags) -> Result<LoadedRenderModel, String> {
    // The scenario composite needs no collision or portal rows. Keep its
    // drawn BSP on the same skim/range path as the level unless it needs the
    // ASS fallback.
    if render_only && tags.game().is_some_and(|game| game.generation() == Game::Halo3) {
        let skim = tags.skim(tag).map_err(|error| error.to_string())?;
        let root = skim.root();
        if has_drawn_rows(&root) {
            let drawn = DrawnStructure::read(tag, tags)?;
            let mut mesh = MeshBuilder::new();
            append_drawn_meshes(&mut mesh, &drawn);
            let mut model = mesh.finish("structure BSP")?;
            if has_model_errors(&root) {
                model.error_sources.push(ModelErrorSource { tag: tag.clone(), layer: RenderModelLayer::Render });
            }
            return Ok(model);
        }
    }
    let raw = tags.raw(tag).map_err(|error| error.to_string())?;
    structure_bsp_from_raw(tag, &raw, render_only, false, tags)
}

fn structure_bsp_from_raw(
    tag: &TagReference,
    raw: &TagHandle,
    render_only: bool,
    instanced: bool,
    tags: &Tags,
) -> Result<LoadedRenderModel, String> {
    let game = Game::of(raw);
    let native = match game {
        Game::Halo1 => true,
        Game::Halo2 => false,
        // Campaign Evolved's BSPs ship no render geometry: Unreal owns
        // everything drawn, and the ASS builder shows their collision.
        Game::Halo3 => tags.game().is_some() && has_drawn_rows(&raw.root()),
    };
    let mut model = if native {
        let drawn = DrawnStructure::read(tag, tags)?;
        let mut mesh = MeshBuilder::new();
        let instances = if instanced {
            append_materials(&mut mesh, &drawn);
            let instances = instanced_drawn_meshes(&drawn);
            if !instances.is_empty() {
                mesh.regions.push(RenderModelPreviewRegion {
                    name: RENDER_REGION.to_owned(),
                    permutations: vec![DEFAULT_PERMUTATION.to_owned()],
                });
            }
            instances
        } else {
            append_drawn_meshes(&mut mesh, &drawn);
            Vec::new()
        };
        if !render_only {
            append_layers(&mut mesh, raw, &drawn.model, tags);
        }
        let mut model = mesh.build();
        if !instances.is_empty() {
            model.instanced_geometry = Some(drawn.geometry);
        }
        keep_instanced_meshes(&mut model, instances);
        model
    } else {
        let scene = match game {
            Game::Halo2 => AssFile::from_scenario_structure_bsp_h2(raw),
            Game::Halo1 | Game::Halo3 => AssFile::from_scenario_structure_bsp(raw),
        };
        let scene = scene.map_err(|error| error.to_string())?;
        if instanced { instanced_ass_scene(&scene) } else { ass_scene_geometry(&scene, render_only) }
    };
    if model.vertices.is_empty() && model.instanced_meshes.is_empty() {
        return Err(nothing_to_show("structure BSP"));
    }
    if has_model_errors(&raw.root()) {
        model.error_sources.push(ModelErrorSource { tag: tag.clone(), layer: RenderModelLayer::Render });
    }
    Ok(model)
}

/// A standalone BSP keeps definitions and placements separate. Collision,
/// portal and weather layers remain individually selectable.
pub fn structure_bsp_object(tag: &TagReference, tags: &Tags) -> Result<LoadedObject, String> {
    let raw = tags.raw(tag).map_err(|error| error.to_string())?;
    structure_bsp_object_from_raw(tag, &raw, tags)
}

pub(crate) fn structure_bsp_object_from_raw(tag: &TagReference, raw: &TagHandle, tags: &Tags) -> Result<LoadedObject, String> {
    Ok(object_of_mesh(raw, structure_bsp_from_raw(tag, raw, false, true, tags)?, tags))
}

pub(super) fn keep_instanced_meshes(model: &mut LoadedRenderModel, meshes: Vec<InstancedRenderMesh>) {
    let mut bounds = if model.vertices.is_empty() {
        Aabb::EMPTY
    } else {
        Aabb { min: model.bounds_min, max: model.bounds_max }
    };
    for mesh in &meshes {
        for placement in &*mesh.placements {
            bounds = bounds.union(mesh.bounds.transformed(&placement.transform));
        }
    }
    if !bounds.is_empty() {
        (model.bounds_min, model.bounds_max) = (bounds.min, bounds.max);
    }
    model.instanced_meshes = meshes;
}

fn has_drawn_rows(root: &TagStruct<'_>) -> bool {
    root.field_path("render geometry/per mesh temporary").and_then(|field| field.as_block()).is_some_and(|rows| !rows.is_empty())
}

/// A structure BSP drawn from its own render geometry, as the level view reads
/// it: real UVs, tangent frames and the materials' shaders.
struct DrawnStructure {
    model: Arc<StructureBspModel>,
    geometry: Arc<RenderGeometry>,
}

impl DrawnStructure {
    fn read(tag: &TagReference, tags: &Tags) -> Result<Self, String> {
        let model = tags.runtime::<StructureBspModel>(tag, &()).map_err(|error| error.to_string())?;
        let geometry = match tags.runtime::<RenderGeometry>(tag, &GeometryParams::level()) {
            Ok(geometry) => geometry,
            // A BSP that draws nothing still shows its portals and collision.
            Err(TagLoadError::NotUsable { .. }) if tags.game().is_some() => Arc::new(RenderGeometry { meshes: Box::default() }),
            Err(error) => return Err(error.to_string()),
        };
        Ok(Self { model, geometry })
    }

    /// The meshes as they are placed: the clusters', which are stored in world
    /// space, then the instances'.
    fn placed(&self) -> impl Iterator<Item = Placed<'_>> {
        let model: &StructureBspModel = &self.model;
        let clusters = model.clusters.iter().filter_map(|cluster| Some(Placed { mesh: cluster.mesh?, at: None }));
        let instances = model.instances.iter().filter_map(move |instance| {
            let definition = model.definitions.get(usize::from(instance.definition?))?;
            Some(Placed { mesh: definition.mesh?, at: Some(&instance.transform) })
        });
        clusters.chain(instances)
    }

    /// Whether the game's color passes draw `part`. Halo 3's
    /// `part_is_renderable` (halo3.dll 0x18069EB90; Ares
    /// `render/render_mesh.cpp:414-423`) refuses a lightmap-only part (the
    /// invisible surfaces baked only to feed the lightmapper), and a part whose
    /// material names no shader. It is the only test of the part's type, so the
    /// not-drawn and shadow-only types still draw. Halo CE's parts pass the
    /// first test and are held to the second.
    fn draws(&self, part: &RenderMeshPart) -> bool {
        !part.part_type.is_for_lightmapper(self.model.game) && self.model.materials.get(usize::from(part.material_index)).is_some_and(names_shader)
    }
}

fn names_shader(material: &TagReference) -> bool {
    !material.path.trim().is_empty()
}

/// A mesh of the BSP and where it stands.
struct Placed<'a> {
    mesh: u16,
    /// `None`: world space, as stored.
    at: Option<&'a RealMatrix4x3>,
}

impl Placed<'_> {
    /// Forward, left and up without the scale, which turn the vertices'
    /// normals and tangents.
    fn axes(&self) -> [[f32; 3]; 3] {
        self.at.map_or(IDENTITY3, |at| [at.forward, at.left, at.up].map(|axis| axis.to_array()))
    }

    /// The axes scaled, then the position. A scale that is 0 or no number
    /// counts as 1: the instance would be a point.
    fn transform(&self) -> [f32; 12] {
        let (origin, scale) = self.at.map_or(([0.0; 3], 1.0), |at| (at.position.to_array(), at.scale));
        frame(self.axes(), origin, if scale.is_finite() && scale != 0.0 { scale } else { 1.0 })
    }
}

fn append_materials(out: &mut MeshBuilder, drawn: &DrawnStructure) {
    // Numbered as the parts name them.
    for material in &drawn.model.materials {
        out.material(if names_shader(material) {
            RenderModelMaterial { shader_path: material.path.clone(), shader_group: material.group.unwrap_or_default(), ..Default::default() }
        } else {
            RenderModelMaterial::default()
        });
    }
}

/// Every placed mesh, in one batch a material and in material order: a level
/// is thousands of cluster and instance parts, and one draw a part would be
/// the slow way to spend a frame.
fn append_drawn_meshes(out: &mut MeshBuilder, drawn: &DrawnStructure) {
    append_materials(out, drawn);
    // Group source ranges rather than staging a second copy of the baked
    // indices. Each range is emitted directly into the final index buffer.
    let mut by_material = vec![Vec::new(); drawn.model.materials.len()];
    for placed in drawn.placed() {
        let Some(mesh) = drawn.geometry.mesh(usize::from(placed.mesh)) else { continue };
        let (transform, axes) = (placed.transform(), placed.axes());
        for piece in mesh.pieces.iter() {
            let view = piece.view();
            // No weights: a BSP is static.
            let vertices = (0..view.vertex_count()).map(|vertex| RenderModelVertex {
                position: transform_point(&transform, view.position(vertex)),
                normal: basis_apply(&axes, view.normal(vertex)),
                texcoord: view.texcoord(vertex),
                tangent: basis_apply(&axes, view.tangent(vertex)),
                binormal: basis_apply(&axes, view.binormal(vertex)),
                ..Default::default()
            });
            let Some(first) = out.append(vertices) else { continue };
            for part in piece.parts.iter().filter(|part| drawn.draws(part)) {
                if part.index_count >= 3 {
                    by_material[usize::from(part.material_index)].push((first, piece, part));
                }
            }
        }
    }
    for (material, ranges) in by_material.into_iter().enumerate().filter(|(_, ranges)| !ranges.is_empty()) {
        let start = out.indices.len();
        for (first, piece, part) in ranges {
            append_drawn_indices(&mut out.indices, first, &piece.indices, piece.vertex_count, part);
        }
        out.batch(
            start,
            RenderModelBatch {
                region_name: RENDER_REGION.to_owned(),
                permutation_name: DEFAULT_PERMUTATION.to_owned(),
                material_index: material.min(usize::from(u16::MAX)) as u16,
                ..Default::default()
            },
        );
    }
}

fn append_drawn_indices(indices: &mut Vec<u32>, first: u32, source: &IndexRange, vertex_count: u32, part: &RenderMeshPart) {
    let available = source.count.saturating_sub(part.index_start);
    for triangle in 0..part.index_count.min(available) / 3 {
        let corner = |k: u32| source.get(part.index_start + 3 * triangle + k);
        if let [Some(a), Some(b), Some(c)] = [corner(0), corner(1), corner(2)]
            && a.max(b).max(c) < vertex_count
        {
            indices.extend([a, b, c].map(|vertex| first + vertex));
        }
    }
}

fn instanced_drawn_meshes(drawn: &DrawnStructure) -> Vec<InstancedRenderMesh> {
    let mut placed = BTreeMap::<u16, Vec<RenderMeshPlacement>>::new();
    for placement in drawn.placed() {
        placed.entry(placement.mesh).or_default().push(RenderMeshPlacement {
            transform: placement.transform(),
            normal_axes: placement.axes(),
        });
    }
    let mut result = Vec::new();
    for (number, placements) in placed {
        let Some(mesh) = drawn.geometry.mesh(usize::from(number)) else { continue };
        let placements: Arc<[RenderMeshPlacement]> = placements.into();
        let bounds = Aabb { min: mesh.bounds[0], max: mesh.bounds[1] };
        for (piece_index, piece) in mesh.pieces.iter().enumerate() {
            let batches: Vec<_> = piece.parts.iter().filter(|part| drawn.draws(part)).filter_map(|part| {
                let count = part.index_count.min(piece.indices.count.saturating_sub(part.index_start)) / 3 * 3;
                if count == 0 {
                    return None;
                }
                Some(RenderModelBatch {
                    region_name: RENDER_REGION.to_owned(),
                    permutation_name: DEFAULT_PERMUTATION.to_owned(),
                    material_index: part.material_index,
                    index_start: part.index_start,
                    index_count: count,
                    ..Default::default()
                })
            }).collect();
            if !batches.is_empty() {
                result.push(InstancedRenderMesh {
                    layout: piece.layout,
                    vertices: piece.vertices.clone(),
                    indices: piece.indices.clone(),
                    streams: piece.streams.clone(),
                    batches,
                    bounds,
                    placements: Arc::clone(&placements),
                    source_piece: Some((number, piece_index)),
                });
            }
        }
    }
    result
}

/// The layers beside the drawn geometry: from Halo 3 on the cluster portals
/// and the collision, in Halo CE the collision alone.
fn append_layers(mesh: &mut MeshBuilder, raw: &TagFile, model: &StructureBspModel, tags: &Tags) {
    match Game::of(raw) {
        Game::Halo1 => match JmsFile::from_scenario_structure_bsp_ce_collision(raw) {
            Ok(jms) => append_jms_collision_by_material(mesh, &jms),
            Err(error) => tags.note(format!("the collision BSP: {error}")),
        },
        Game::Halo2 | Game::Halo3 => {
            append_portals(mesh, &raw.root());
            append_collision(mesh, &raw.root(), model);
        }
    }
}

fn block<'a>(holder: &TagStruct<'a>, name: &str) -> Option<TagBlock<'a>> {
    holder.field(name).and_then(|field| field.as_block())
}

/// Cluster portals as a fan-triangulated `portals` layer. Portal points are
/// stored in world units, so no rescale.
fn append_portals(mesh: &mut MeshBuilder, root: &TagStruct<'_>) {
    let mut corners = Vec::new();
    for portal in root.elements("cluster portals") {
        push_fan(&mut corners, &points(block(&portal, "vertices")));
    }
    mesh.flat_batch(PORTAL_REGION, PORTAL_COLOR, "", &corners);
}

/// The sealed-world collision BSP as a `collision` layer, walked straight off
/// the winged-edge blocks. H3/ODST keep it in `collision bsp`; Reach-era
/// tags moved it to `large collision bsp`: read whichever are present.
/// A batch per collision material, named as the Halo CE path names them
/// (`JmsFile::from_scenario_structure_bsp_ce_collision`): by the basename of
/// the `collision materials` entry's render method; a surface whose index
/// names no entry takes no name.
fn append_collision(mesh: &mut MeshBuilder, root: &TagStruct<'_>, model: &StructureBspModel) {
    let mut by_material = BTreeMap::new();
    for name in ["collision bsp", "large collision bsp"] {
        for bsp in root.elements(&format!("resource interface/raw_resources[0]/raw_items/{name}")) {
            append_collision_surfaces(&bsp, &mut by_material);
        }
    }
    let name_of = |material: i32| {
        let material = usize::try_from(material).ok().and_then(|index| model.collision_materials.get(index));
        let path = material.and_then(|material| material.render_method.as_ref()).map_or("", |reference| reference.path.as_str());
        path.rsplit_once('\\').map_or(path, |(_, name)| name)
    };
    // Two entries can share a render method: one batch per name.
    let mut by_surface: Vec<(String, Vec<Corner>)> = Vec::new();
    for (material, corners) in by_material {
        let surface = name_of(material);
        match by_surface.iter_mut().find(|(name, _)| name == surface) {
            Some((_, existing)) => existing.extend(corners),
            None => by_surface.push((surface.to_owned(), corners)),
        }
    }
    mesh.collision_batches(&by_surface);
}

/// Walk one collision BSP's surfaces and fan-triangulate the ring of each into
/// the triangles of the surface's `material` (-1 for none). A surface whose
/// ring does not close, or names a vertex that is not there, is not a face:
/// fanning it would draw garbage across the BSP. Returns how many are faces.
fn append_collision_surfaces(bsp: &TagStruct<'_>, by_material: &mut BTreeMap<i32, Vec<Corner>>) -> usize {
    let (Some(surfaces), Some(edges)) = (block(bsp, "surfaces"), block(bsp, "edges")) else { return 0 };
    let vertices = points(block(bsp, "vertices"));
    let [first_edges, materials] = indices::<SurfaceFields, 2>(&surfaces);
    let [starts, ends, forwards, reverses, lefts, rights] = indices::<EdgeFields, 6>(&edges);
    let edge = |at: i32| {
        let at = usize::try_from(at).ok().filter(|&at| at < edges.len())?;
        Some(CollisionEdge { start: starts[at], end: ends[at], forward: forwards[at], reverse: reverses[at], left: lefts[at], right: rights[at] })
    };
    let vertex = |at: i32| vertices.get(usize::try_from(at).ok()?).copied();
    let mut faces = 0;
    for (surface, (&first_edge, &material)) in first_edges.iter().zip(&materials).enumerate() {
        if first_edge < 0 {
            continue;
        }
        let Some(ring) = collision_ring(surface as i32, first_edge, edges.len() * 2 + 8, edge) else { continue };
        let Some(ring) = ring.into_iter().map(vertex).collect::<Option<Vec<_>>>() else { continue };
        faces += 1;
        push_fan(by_material.entry(material).or_default(), &ring);
    }
    faces
}

struct PointFields;
impl Reads for PointFields {
    const FIELDS: &'static [Want] = &[Want::new("point")];
}

struct SurfaceFields;
impl Reads for SurfaceFields {
    const FIELDS: &'static [Want] = &[Want::new("first edge"), Want::new("material")];
}

struct EdgeFields;
impl Reads for EdgeFields {
    const FIELDS: &'static [Want] = &[
        Want::new("start vertex"),
        Want::new("end vertex"),
        Want::new("forward edge"),
        Want::new("reverse edge"),
        Want::new("left surface"),
        Want::new("right surface"),
    ];
}

/// The `point` of every row.
fn points(rows: Option<TagBlock<'_>>) -> Vec<[f32; 3]> {
    let Some(rows) = rows else { return Vec::new() };
    let plan = rows.plan::<PointFields>();
    let Some(point) = rows.column(&plan, 0) else { return Vec::new() };
    (0..rows.len()).map(|row| point.reals::<3>(row)).collect()
}

/// `R`'s fields of every row as indices, -1 for none and for a missing field.
fn indices<R: Reads, const N: usize>(rows: &TagBlock<'_>) -> [Vec<i32>; N] {
    let plan = rows.plan::<R>();
    std::array::from_fn(|field| match rows.column(&plan, field) {
        Some(column) => (0..rows.len()).map(|row| index(&column, row)).collect(),
        None => vec![-1; rows.len()],
    })
}

/// The later games keep these in 16 bits that index past 32767 (Reach's
/// edges run to `UNSIGNED_SHORT_MAX`); only 0xFFFF is none.
fn index(column: &Column<'_>, row: usize) -> i32 {
    let value = column.int(row);
    match column.bytes(row).len() {
        2 => match value as u16 {
            u16::MAX => -1,
            stored => i32::from(stored),
        },
        _ => i32::try_from(value).unwrap_or(-1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::render_model::GeometryPartType;
    use crate::geometry::derived_geometry::COLLISION_REGION;
    use crate::tag_files::test_kits::kit;
    use blam_tags::game::GameId;
    use blam_tags::math::{RealPoint3d, RealVector3d};

    fn sbsp(path: &str) -> TagReference {
        TagReference { group: Some(u32::from_be_bytes(*b"sbsp")), path: path.to_owned() }
    }

    /// The BSP at `path` in `game`'s kit; `None` skips the test, saying why.
    fn kit_bsp(game: GameId, path: &str) -> Option<(Tags, TagReference)> {
        let (tags, tag) = (kit(game)?.tags(), sbsp(path));
        if !tags.exists(&tag) {
            eprintln!("skipping: {}'s kit has no {path}", game.as_str());
            return None;
        }
        Some((tags, tag))
    }

    fn built<T, E: std::fmt::Display>(result: Result<T, E>) -> T {
        result.unwrap_or_else(|error| panic!("{error}"))
    }

    #[test]
    fn drawn_ranges_rebase_valid_triangles_in_order() {
        let mut source = IndexRange::new(&[0, 1, 2, 2, 1, 0, 0, 3, 1, 1, 2, 0, 2, 0]);
        source.first = 3; // Ignore a preceding piece in the same buffer.
        source.count -= 3;
        let mut indices = Vec::new();
        let part = RenderMeshPart {
            material_index: 0,
            index_start: 0,
            index_count: u32::MAX,
            part_type: GeometryPartType::OpaqueNonShadowing,
            sort_position: None,
            flags: Default::default(),
        };
        append_drawn_indices(&mut indices, 10, &source, 3, &part);
        assert_eq!(indices, [12, 11, 10, 11, 12, 10]);
        let part = RenderMeshPart { index_start: 6, index_count: 3, ..part };
        append_drawn_indices(&mut indices, 20, &source, 3, &part);
        assert_eq!(indices, [12, 11, 10, 11, 12, 10, 21, 22, 20]);
    }

    /// Instanced geometry lands where its basis puts it: a swapped basis or a
    /// missed scale scatters a level's crates and railings into the wrong
    /// rooms.
    #[test]
    fn a_placement_applies_basis_scale_and_position() {
        // A quarter turn: local X is world Y, local Y world -X.
        let mut at = RealMatrix4x3 {
            scale: 2.0,
            forward: RealVector3d { i: 0.0, j: 1.0, k: 0.0 },
            left: RealVector3d { i: -1.0, j: 0.0, k: 0.0 },
            up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            position: RealPoint3d { x: 10.0, y: 20.0, z: 30.0 },
        };
        let placed = Placed { mesh: 0, at: Some(&at) };
        assert_eq!(transform_point(&placed.transform(), [1.0, 0.0, 0.0]), [10.0, 22.0, 30.0]);
        assert_eq!(transform_point(&placed.transform(), [0.0, 1.0, 0.0]), [8.0, 20.0, 30.0]);
        assert_eq!(basis_apply(&placed.axes(), [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], "normals turn and nothing else");
        for scale in [0.0, f32::NAN] {
            at.scale = scale;
            let placed = Placed { mesh: 0, at: Some(&at) };
            assert_eq!(transform_point(&placed.transform(), [1.0, 0.0, 0.0]), [10.0, 21.0, 30.0], "a scale of {scale} counts as 1");
        }
        let cluster = Placed { mesh: 0, at: None };
        assert_eq!(transform_point(&cluster.transform(), [1.0, 2.0, 3.0]), [1.0, 2.0, 3.0]);
    }

    /// Sidewinder's collision has 54,540 edges, indexed in 16 bits past 32767:
    /// every surface still closes its ring. Counted ring by ring, because a
    /// total of triangles would let large rings hide surfaces that were
    /// dropped.
    #[test]
    fn a_collision_bsp_past_32767_edges_keeps_every_surface() {
        let Some((tags, tag)) = kit_bsp(GameId::Halo3, r"levels\dlc\sidewinder\sidewinder") else { return };
        let raw = built(tags.raw(&tag));
        let bsps = raw.root().elements("resource interface/raw_resources[0]/raw_items/collision bsp");
        let count = |name: &str| block(&bsps[0], name).map_or(0, |rows| rows.len());
        assert!(count("edges") > 32768, "{} edges", count("edges"));
        let mut by_material = BTreeMap::new();
        assert_eq!(append_collision_surfaces(&bsps[0], &mut by_material), count("surfaces"));
        assert!(by_material.len() > 1, "{} collision materials", by_material.len());
    }

    /// Batches by collision material, each named by its render method, so that
    /// Inspect names the material under the pointer.
    #[test]
    fn a_bsps_collision_is_batched_by_its_collision_materials() {
        let Some((tags, tag)) = kit_bsp(GameId::Halo3, r"levels\dlc\sidewinder\sidewinder") else { return };
        let plain = built(structure_bsp_geometry(&tag, false, &tags));
        let mut surfaces: Vec<&str> = plain
            .batches
            .iter()
            .filter(|batch| batch.region_name == COLLISION_REGION)
            .map(|batch| plain.materials[usize::from(batch.material_index)].surface.as_str())
            .collect();
        let batches = surfaces.len();
        surfaces.sort_unstable();
        surfaces.dedup();
        assert!(batches > 1 && surfaces.len() == batches, "one batch a name: {batches} batches of {surfaces:?}");
        assert!(surfaces.iter().all(|surface| !surface.contains('\\')), "names, not paths: {surfaces:?}");
    }

    #[test]
    fn a_standalone_bsp_retains_the_runtime_buffers_and_separate_placements() {
        let Some((tags, tag)) = kit_bsp(GameId::Halo3, r"levels\dlc\sidewinder\sidewinder") else { return };
        let opened = built(structure_bsp_object(&tag, &tags));
        let model = opened.mesh.as_deref().expect("the standalone model");
        let repeated = model.instanced_meshes.iter().find(|mesh| mesh.placements.len() > 1).expect("a reused definition");
        let piece = model.instanced_piece(repeated).expect("the native source piece");
        assert_eq!(repeated.vertices.buffer.id(), piece.vertices.buffer.id());
        assert_eq!(repeated.indices.buffer.id(), piece.indices.buffer.id());
        let source = built(tags.runtime::<RenderGeometry>(&tag, &GeometryParams::level()));
        assert!(Arc::ptr_eq(model.instanced_geometry.as_ref().unwrap(), &source));
        assert!(model.batches.iter().all(|batch| batch.region_name != RENDER_REGION));
        assert!(model.errors.is_empty());
        assert!(opened.error_reports.get().is_none());
    }

    /// A shipped Halo 3 BSP's drawn layer keeps what diffuse, normal mapping
    /// and alpha test need: UVs, tangent frames and the materials' shaders,
    /// whose slots find a base map and a bump map.
    #[test]
    fn a_real_bsps_render_layer_keeps_uvs_tangents_and_shader_paths() {
        use crate::render_methods::material_resolve::slots::TextureSlot;
        use crate::render_methods::surface_shader::surface_shader;
        use blam_tags::TagReferenceAt;
        let Some((tags, tag)) = kit_bsp(GameId::Halo3, r"levels\dlc\sidewinder\sidewinder") else { return };
        let drawn = built(structure_bsp_geometry(&tag, true, &tags));
        assert!(!drawn.vertices.is_empty());
        let nonzero_uv = drawn.vertices.iter().filter(|vertex| vertex.texcoord[0].abs() > 0.001 || vertex.texcoord[1].abs() > 0.001).count();
        assert!(nonzero_uv > drawn.vertices.len() / 4, "UVs: {nonzero_uv} of {}", drawn.vertices.len());
        let with_tangent = drawn.vertices.iter().filter(|vertex| blam_tags::math::real_math::length(vertex.tangent) > 0.5).count();
        assert!(with_tangent > drawn.vertices.len() / 4, "tangents: {with_tangent} of {}", drawn.vertices.len());
        let named: Vec<&RenderModelMaterial> = drawn.materials.iter().filter(|material| !material.shader_path.is_empty()).collect();
        assert!(!named.is_empty(), "the materials name their shaders");
        let slots: Vec<_> = named
            .iter()
            .take(12)
            .map(|material| surface_shader(&tags, Some(TagReferenceAt { group: material.shader_group, name: &material.shader_path })).slots())
            .collect();
        assert!(slots.iter().any(|slots| slots.get(TextureSlot::Base).is_some()), "no diffuse map");
        assert!(slots.iter().any(|slots| slots.get(TextureSlot::Bump).is_some()), "no normal map");
    }

    /// A Halo CE BSP opened alone draws a batch per lightmap material, each
    /// naming its `shader`, with the vertices' UVs, and every such shader makes
    /// a Halo CE shader. The control: the collision layer's materials name no
    /// shader.
    #[test]
    fn a_halo_ce_bsp_draws_its_lightmap_materials_shaders() {
        use crate::render_methods::surface_shader::{SurfaceShader, surface_shader};
        use blam_tags::TagReferenceAt;
        for path in [r"levels\test\bloodgulch\bloodgulch", r"levels\a10\a10a", r"levels\c40\c40_a"] {
            let Some((tags, tag)) = kit_bsp(GameId::HaloCe, path) else { return };
            let model = built(structure_bsp_geometry(&tag, false, &tags));
            let of_layer = |layer: RenderModelLayer| -> Vec<&RenderModelBatch> { model.batches.iter().filter(|batch| batch.layer == layer).collect() };
            let render = of_layer(RenderModelLayer::Render);
            assert!(render.len() > 1, "{path}: one render batch a lightmap material, not {}", render.len());
            let corners: Vec<u32> = render
                .iter()
                .flat_map(|batch| &model.indices[batch.index_start as usize..][..batch.index_count as usize])
                .copied()
                .collect();
            let textured = corners.iter().filter(|&&index| model.vertices[index as usize].texcoord != [0.0, 0.0]).count();
            assert!(textured > corners.len() / 2, "{path}: the UVs did not survive");
            for batch in &render {
                let material = &model.materials[usize::from(batch.material_index)];
                assert!(!material.shader_path.is_empty(), "{path}: a render batch names no shader");
                let shader = surface_shader(&tags, Some(TagReferenceAt { group: material.shader_group, name: &material.shader_path }));
                assert!(matches!(shader, SurfaceShader::Halo1(_)), "{path}: {}: {shader:?}", material.shader_path);
            }
            let collision = of_layer(RenderModelLayer::Collision);
            assert!(!collision.is_empty(), "{path}: the collision layer is there");
            assert!(collision.iter().all(|batch| model.materials[usize::from(batch.material_index)].shader_path.is_empty()));
        }
    }
}
