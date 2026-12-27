//! A render model as one plain mesh (Ares `models/render_models.cpp`): its
//! meshes in drawing order, its instance placements, where each part sorts,
//! and its nodes and markers in the bind pose. The vertices are those of the
//! tag's [`RenderGeometry`], which everything else draws from too, copied once.
//!
//! The rules for appending geometry (where an append's indices count from, and
//! what happens once the vertices no longer fit a 32-bit index) have no Ares
//! counterpart: the game's geometry is built by the tools.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use blam_tags::game::{Game, GameId};
use blam_tags::math::real_math::Aabb;
use blam_tags::math::{RealPoint3d, RealQuaternion, RealVector3d};
use blam_tags::render_geometry::{GeometryMesh, GeometryMeshes, GeometryParams, GeometryPiece, RenderGeometry};
use blam_tags::render_model::{GeometryPartType, Marker, Node, RenderMesh, RenderMeshPart, RenderMeshSubpart};
use blam_tags::{RenderModel, TagFile, TagLoadError};
use blam_tags_definitions::runtime::TagReference;

use crate::models::models::{
    BatchSortPosition, DetailCull, LoadedRenderModel, ModelErrorSource, RenderModelBatch, RenderModelInstances, RenderModelLayer,
    RenderModelMaterial, RenderModelVertex,
};
use crate::models::render_model_definitions_dx9::apply_detail_level;
use crate::models::render_model_markers::{RenderModelPreviewMarker, RenderModelPreviewNode, RenderModelPreviewRegion};
use crate::render::render_error_report::has_model_errors;
use crate::tag_files::Tags;
use crate::tag_files::object_load::not_usable;

/// How many nodes a skinned model may have: its skinning palette's length,
/// three vec4 rows per node. A node index is a byte, so 256 covers every
/// skeleton any graph can address (`model_constants.h`'s
/// `MAXIMUM_NODES_PER_MODEL` is 255; Reach's halsey alone has 163 nodes,
/// and a budget of 96 refused her animations). 768 vec4 rows sit well
/// inside desktop uniform limits, whose practical floor is 1024 vec4. A
/// model with more nodes is not skinned; a collision or physics part bound
/// to a node past it is left out.
pub const SKINNING_NODE_LIMIT: usize = 256;

/// The meshes a loaded model holds, in the order its vertices lie: by region and
/// permutation, which is not the tag's. Anything parallel to the vertices has
/// to walk this too. Each is a region, permutation and mesh index.
pub fn mesh_order(
    model: &RenderModel,
    mesh_count: usize,
) -> Vec<(usize, usize, usize)> {
    let mut order = Vec::new();
    for (region_index, region) in model.regions.iter().enumerate() {
        for (permutation_index, permutation) in region.permutations.iter().enumerate() {
            // NONE, whatever its count says: a permutation with no geometry.
            let Ok(first_mesh) = usize::try_from(permutation.mesh_index) else {
                continue;
            };
            let count = permutation.mesh_count.max(0) as usize;
            for mesh_index in first_mesh..first_mesh.saturating_add(count) {
                if mesh_index < mesh_count {
                    order.push((region_index, permutation_index, mesh_index));
                }
            }
        }
    }
    order
}

/// What an append does when a model's vertices, with its own, outgrow a
/// `u32` index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Overflow {
    /// Nothing is appended once the vertex count, or the count with the
    /// append's own, no longer fits a `u32` index. Indices are plain sums from
    /// the base, which cannot pass it.
    RefusesAppend,
    /// As `RefusesAppend`, and each index is also summed checked, so a triangle
    /// with one that would pass `u32::MAX` is left out.
    DropsTriangle,
}

/// The first vertex an append's indices count from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VertexBase {
    first: u32,
}

impl VertexBase {
    /// The base for appending `adding` vertices after `existing`, or `None`
    /// when `rule` refuses the append.
    pub fn of(
        existing: usize,
        adding: usize,
        rule: Overflow,
    ) -> Option<Self> {
        match rule {
            Overflow::RefusesAppend | Overflow::DropsTriangle => {
                let first = u32::try_from(existing).ok()?;
                if adding
                    .checked_add(existing)
                    .is_none_or(|count| count > u32::MAX as usize)
                {
                    return None;
                }
                Some(Self { first })
            }
        }
    }

    /// The append's `index`th vertex: a plain sum, for `RefusesAppend`, whose
    /// base and count fit.
    pub fn offset(self, index: u32) -> u32 {
        self.first + index
    }

    /// The append's `index`th vertex, or `None` past `u32::MAX`, for
    /// `DropsTriangle`.
    pub fn checked_offset(self, index: u32) -> Option<u32> {
        self.first.checked_add(index)
    }
}

/// A part's indices: `count` of them from `start`, cut at the end of
/// `indices`; none when it starts past the end.
pub fn part_indices(indices: &[u32], start: usize, count: usize) -> &[u32] {
    let end = start.saturating_add(count).min(indices.len());
    indices.get(start..end).unwrap_or_default()
}

/// The whole triangles of `indices` whose corners all name one of
/// `vertex_count` vertices: a triangle naming one the mesh lacks is left
/// out whole, so those after it keep their corners, and a trailing index or
/// two that make no triangle are left out.
pub fn valid_triangles(
    indices: &[u32],
    vertex_count: usize,
) -> impl Iterator<Item = [u32; 3]> + '_ {
    indices
        .as_chunks::<3>()
        .0
        .iter()
        .filter(move |corners| corners.iter().all(|&index| (index as usize) < vertex_count))
        .copied()
}

/// Bounds no append reached, still infinite, made a point at the origin.
pub fn zero_unreached_bounds(preview: &mut LoadedRenderModel) {
    if !preview.bounds_min.iter().all(|bound| bound.is_finite()) {
        preview.bounds_min = [0.0; 3];
        preview.bounds_max = [0.0; 3];
    }
}

pub fn expand_preview_bounds_local(
    min: &mut [f32; 3],
    max: &mut [f32; 3],
    point: [f32; 3],
) {
    for axis in 0..3 {
        min[axis] = min[axis].min(point[axis]);
        max[axis] = max[axis].max(point[axis]);
    }
}

/// A plain mesh while geometry is added to it.
pub(crate) struct PlainMesh {
    /// What is known of the model; its vertices, indices and bounds come at
    /// the end ([`Self::finish`]).
    pub(crate) model: LoadedRenderModel,
    vertices: Vec<RenderModelVertex>,
    indices: Vec<u32>,
    bounds: Aabb,
}

impl PlainMesh {
    pub(crate) fn new(model: LoadedRenderModel) -> Self {
        Self { model, vertices: Vec::new(), indices: Vec::new(), bounds: Aabb::EMPTY }
    }

    /// Adds `vertices` and says where their indices count from; `None`, and
    /// nothing added, when they no longer fit a 32-bit index.
    pub(crate) fn push_vertices(&mut self, vertices: impl ExactSizeIterator<Item = RenderModelVertex>) -> Option<VertexBase> {
        let base = VertexBase::of(self.vertices.len(), vertices.len(), Overflow::RefusesAppend)?;
        self.vertices.reserve(vertices.len());
        for vertex in vertices {
            self.bounds = self.bounds.with_point(vertex.position);
            self.vertices.push(vertex);
        }
        Some(base)
    }

    /// Adds `triangles` of the vertices at `base` as one batch, unless there
    /// are none. `batch` says the rest of it. The batch's number, if it was
    /// added.
    pub(crate) fn push_batch(
        &mut self,
        base: VertexBase,
        triangles: impl Iterator<Item = [u32; 3]>,
        batch: RenderModelBatch,
    ) -> Option<usize> {
        let index_start = u32::try_from(self.indices.len()).ok()?;
        self.indices.extend(triangles.flatten().map(|index| base.offset(index)));
        let index_count = u32::try_from(self.indices.len()).ok()? - index_start;
        if index_count == 0 {
            return None;
        }
        self.model.batches.push(RenderModelBatch { index_start, index_count, ..batch });
        Some(self.model.batches.len() - 1)
    }

    pub(crate) fn finish(self) -> LoadedRenderModel {
        let Aabb { min, max } = if self.bounds.is_empty() { Aabb { min: [0.0; 3], max: [0.0; 3] } } else { self.bounds };
        LoadedRenderModel {
            vertices: self.vertices.into(),
            indices: self.indices.into(),
            bounds_min: min,
            bounds_max: max,
            ..self.model
        }
    }

    /// Adds one piece of a mesh, a batch for each part `rule` draws. Its
    /// vertices stay shared by its triangles: dense meshes come from Campaign
    /// Evolved.
    fn append(&mut self, piece: &impl MeshPiece, region: &str, permutation: &str, rule: PartRule, sort: MeshSort) {
        let count = piece.vertex_count();
        let Some(base) = self.push_vertices((0..count).map(|vertex| piece.vertex(vertex))) else {
            return;
        };
        for part in piece.parts() {
            if !rule.draws(part, &self.model.materials) {
                continue;
            }
            let batch = RenderModelBatch {
                region_name: region.to_owned(),
                permutation_name: permutation.to_owned(),
                material_index: part.material_index,
                layer: RenderModelLayer::Render,
                sort_position: sort.part(piece.region_sort(), part),
                ..RenderModelBatch::default()
            };
            let Some(batch) = self.push_batch(base, triangles(piece, part.index_start, part.index_count), batch) else {
                continue;
            };
            if let Some(cull) = DetailCull::of_part(&part.flags) {
                self.model.detail_culls.insert(batch, cull);
            }
            if part.flags.transparent_should_output_depth_for_dof {
                self.model.dof_depth_batches.insert(batch);
            }
        }
    }

    /// `render_object_context_instances`: each placement draws its subpart of
    /// the instance mesh, carried from there into the model by its own
    /// transform and riding its node from then on. A mirrored one winds
    /// backward.
    fn append_instances(&mut self, model: &RenderModel, pieces: &[impl MeshPiece], rule: PartRule) {
        let subparts = pieces.iter().flat_map(|piece| piece.subparts().iter().map(move |subpart| (piece, subpart)));
        for (instance, (placement, (piece, subpart))) in model.instance_placements.iter().zip(subparts).enumerate() {
            let (Some(part), Ok(node)) =
                (piece.parts().get(subpart.part_index as usize), usize::try_from(placement.node_index))
            else {
                continue;
            };
            if !rule.draws(part, &self.model.materials) {
                continue;
            }
            let scale = placement.scale;
            let axes = [placement.forward, placement.left, placement.up].map(vector3_to_array);
            let turned = |vector: [f32; 3]| blam_tags::math::real_math::basis_apply(&axes, vector);
            let direction = |vector: [f32; 3]| turned(vector).map(|value| value * scale.signum());
            let origin = point3_to_array(placement.position);
            // Each vertex the triangles name is added once, numbered from 0 in
            // the order they are first named.
            let mut remapped = HashMap::new();
            let mut vertices = Vec::new();
            let mut placed = Vec::new();
            for corners in triangles(piece, subpart.index_start, subpart.index_count) {
                let mut corners = corners.map(|index| {
                    let next = remapped.len() as u32;
                    *remapped.entry(index).or_insert_with(|| {
                        let vertex = piece.vertex(index);
                        let position = turned(vertex.position);
                        vertices.push(RenderModelVertex {
                            position: std::array::from_fn(|axis| position[axis] * scale + origin[axis]),
                            normal: direction(vertex.normal),
                            texcoord: vertex.texcoord,
                            tangent: direction(vertex.tangent),
                            binormal: direction(vertex.binormal),
                            node_indices: [node as f32, 0.0, 0.0, 0.0],
                            node_weights: [1.0, 0.0, 0.0, 0.0],
                        });
                        next
                    })
                });
                if scale < 0.0 {
                    corners.swap(1, 2);
                }
                placed.push(corners);
            }
            let Some(base) = self.push_vertices(vertices.into_iter()) else {
                continue;
            };
            let batch = RenderModelBatch { material_index: part.material_index, ..RenderModelBatch::default() };
            if let Some(batch) = self.push_batch(base, placed.into_iter(), batch) {
                self.model.instances.batches.insert(batch, instance);
            }
        }
    }
}

/// What a plain mesh takes from a drawn mesh: its vertices, already
/// decompressed and bound to the model's nodes, and its triangle list.
trait MeshPiece {
    fn vertex_count(&self) -> u32;
    fn vertex(&self, vertex: u32) -> RenderModelVertex;
    fn index(&self, at: u32) -> Option<u32>;
    fn parts(&self) -> &[RenderMeshPart];
    fn subparts(&self) -> &[RenderMeshSubpart];
    /// Its parts sort by the number of their region, not by their own points.
    fn region_sort(&self) -> bool;
}

/// One piece of a tag's mesh.
struct TagPiece<'a> {
    mesh: &'a GeometryMesh,
    piece: &'a GeometryPiece,
}

impl MeshPiece for TagPiece<'_> {
    fn vertex_count(&self) -> u32 {
        self.piece.vertex_count
    }

    fn vertex(&self, vertex: u32) -> RenderModelVertex {
        let view = self.piece.view();
        let (mut node_indices, mut node_weights) = ([0.0; 4], [0.0; 4]);
        let slots = node_indices.iter_mut().zip(&mut node_weights);
        for ((index, weight), (node, share)) in slots.zip(view.influences(vertex)) {
            (*index, *weight) = (f32::from(node), share);
        }
        RenderModelVertex {
            position: view.position(vertex),
            normal: view.normal(vertex),
            texcoord: view.texcoord(vertex),
            tangent: view.tangent(vertex),
            binormal: view.binormal(vertex),
            node_indices,
            node_weights,
        }
    }

    fn index(&self, at: u32) -> Option<u32> {
        self.piece.indices.get(at)
    }

    fn parts(&self) -> &[RenderMeshPart] {
        &self.piece.parts
    }

    fn subparts(&self) -> &[RenderMeshSubpart] {
        &self.piece.subparts
    }

    fn region_sort(&self) -> bool {
        self.mesh.flags.region_sort
    }
}

/// A mesh no tag stores, as Campaign Evolved's is put together.
impl MeshPiece for &RenderMesh {
    fn vertex_count(&self) -> u32 {
        u32::try_from(self.vertices.len()).unwrap_or(u32::MAX)
    }

    fn vertex(&self, vertex: u32) -> RenderModelVertex {
        let Some(vertex) = self.vertices.get(vertex as usize) else {
            return RenderModelVertex::default();
        };
        RenderModelVertex {
            position: point3_to_array(vertex.position),
            normal: vector3_to_array(vertex.normal),
            texcoord: [vertex.texcoord.x, vertex.texcoord.y],
            tangent: vector3_to_array(vertex.tangent),
            binormal: vector3_to_array(vertex.binormal),
            node_indices: vertex.node_indices.map(|index| index as f32),
            node_weights: vertex.node_weights,
        }
    }

    fn index(&self, at: u32) -> Option<u32> {
        self.indices.get(at as usize).copied()
    }

    fn parts(&self) -> &[RenderMeshPart] {
        &self.parts
    }

    fn subparts(&self) -> &[RenderMeshSubpart] {
        &self.subparts
    }

    fn region_sort(&self) -> bool {
        self.use_region_index_for_sorting
    }
}

/// The whole triangles of `count` indices from `start` whose corners all name
/// a vertex of `piece`, as [`valid_triangles`] takes them.
fn triangles<P: MeshPiece>(piece: &P, start: u32, count: u32) -> impl Iterator<Item = [u32; 3]> {
    let vertices = piece.vertex_count();
    (0..count / 3)
        .map_while(move |triangle| {
            let first = start.checked_add(triangle * 3)?;
            Some([piece.index(first)?, piece.index(first.checked_add(1)?)?, piece.index(first.checked_add(2)?)?])
        })
        .filter(move |corners| corners.iter().all(|&index| index < vertices))
}

/// A `particle_model` (`pmdf`, Halo 2 `PRTM`) as a plain mesh. It carries its
/// geometry inline, but it is not a render model: no regions, no permutations,
/// no materials, no nodes, no tangents. Its objects are the entries of the JMI
/// the artist imported: `blam_tags` splits them apart, and each becomes a
/// region with its own toggle. They are named after `stem` ([`tag_stem`]).
pub fn particle_model_geometry(tag: &TagFile, stem: &str) -> Result<LoadedRenderModel, String> {
    let meshes = blam_tags::particle_model_meshes(tag, stem).map_err(|error| error.to_string())?;
    let mut plain = PlainMesh::new(LoadedRenderModel::default());
    for mesh in &meshes {
        let vertices = mesh.vertices.iter().map(|vertex| RenderModelVertex {
            position: point3_to_array(vertex.position),
            normal: vector3_to_array(vertex.normal),
            ..RenderModelVertex::default()
        });
        let Some(base) = plain.push_vertices(vertices) else {
            continue;
        };
        let batch = RenderModelBatch {
            region_name: mesh.name.clone(),
            permutation_name: PARTICLE_OBJECT_PERMUTATION.to_owned(),
            ..RenderModelBatch::default()
        };
        if plain.push_batch(base, valid_triangles(&mesh.indices, mesh.vertices.len()), batch).is_some() {
            plain.model.regions.push(RenderModelPreviewRegion {
                name: mesh.name.clone(),
                permutations: vec![PARTICLE_OBJECT_PERMUTATION.to_owned()],
            });
        }
    }
    if plain.model.batches.is_empty() {
        return Err("This particle_model has no previewable geometry.".to_owned());
    }
    Ok(plain.finish())
}

/// A particle object has no permutations; the region list still needs a
/// selectable entry per region, so every object gets this single one.
pub const PARTICLE_OBJECT_PERMUTATION: &str = "default";

/// The plain mesh of a render model (`mode`) or a Halo CE `gbxmodel` (`mod2`).
///
/// One path for every engine: `RenderModel::from_tag` dispatches on the game
/// and [`RenderGeometry`] holds the drawn meshes, so batches carry the render
/// model's own region and permutation names. JMS is for export, never drawn.
///
/// Of a Halo CE or Halo 2 model only the level of detail drawn is read:
/// `detail_level` by index, lowest first; `None` for the highest.
pub fn render_model_geometry(
    tag: &TagReference,
    detail_level: Option<usize>,
    tags: &Tags,
) -> Result<LoadedRenderModel, TagLoadError> {
    let file = tags.tag(tag)?;
    let mut model = RenderModel::from_tag(&file).map_err(|error| not_usable(file.key(), error.to_string(), tags))?;
    let mesh_count = stored_mesh_count(&file);
    let detail_levels = apply_detail_level(&file, &mut model, mesh_count, detail_level);
    let game = game_of(&file, tags.game());
    // The tag alone does not tell Reach from Halo 4, and only Reach maps the
    // nodes of its instance placements.
    if game == Some(GameId::HaloReach) {
        reach_map_instance_placement_nodes(&file, &mut model);
    }
    // Nothing here draws by a palette, so no mesh has to be cut up for one.
    let named = GeometryMeshes::Of(named_meshes(&model, mesh_count));
    let params = GeometryParams { meshes: named, node_slots: u8::MAX, unweighted_slot: false };
    let geometry = tags.runtime::<RenderGeometry>(tag, &params)?;
    let meshes: &[GeometryMesh] = &geometry.meshes;
    let rigid: Vec<Option<i16>> = meshes.iter().map(|mesh| mesh.rigid_node).collect();
    let sort = PartSort::of_tag(&file, &rigid);
    let pieces = |mesh: usize| -> Vec<TagPiece<'_>> {
        let mesh = &meshes[mesh];
        mesh.pieces.iter().map(|piece| TagPiece { mesh, piece }).collect()
    };
    let mut loaded = assemble(&model, meshes.len(), pieces, PartRule::of_tag(&file), &sort);
    if loaded.batches.is_empty() {
        return Err(not_usable(file.key(), "This render tag has no previewable draw batches.", tags));
    }
    if game == Some(GameId::HaloCeSpeartest) {
        // The materials are in the model, by the same numbers.
        for (index, material) in (0..).zip(&mut loaded.materials) {
            material.shader_path.clone_from(&tag.path);
            material.shader_group = file.key().group;
            material.in_model = Some(index);
        }
    }
    if has_model_errors(&file.root()) {
        loaded.error_sources.push(ModelErrorSource { tag: tag.clone(), layer: RenderModelLayer::Render });
    }
    Ok(LoadedRenderModel { detail_levels, game, generation: Some(Game::of(&file)), ..loaded })
}

/// The game a tag of `kit` is drawn by: Halo CE's (1999 and MCC) and Halo 2's tags say it
/// themselves; a later tag is its kit's.
pub(crate) fn game_of(tag: &TagFile, kit: Option<GameId>) -> Option<GameId> {
    match Game::of(tag) {
        Game::Halo1 if tag.speartest_name().is_some() => Some(GameId::HaloCeSpeartest),
        Game::Halo1 => Some(GameId::HaloCe),
        Game::Halo2 => Some(GameId::Halo2),
        Game::Halo3 => kit,
    }
}

/// How many meshes a render model or gbxmodel stores.
fn stored_mesh_count(tag: &TagFile) -> usize {
    let path = match Game::of(tag) {
        Game::Halo1 => "geometries",
        Game::Halo2 => "sections",
        Game::Halo3 => "render geometry/meshes",
    };
    tag.root().field_path(path).and_then(|field| field.as_block()).map_or(0, |block| block.len())
}

/// The meshes some permutation names, and the one the instances draw from,
/// ascending.
fn named_meshes(model: &RenderModel, mesh_count: usize) -> Arc<[u16]> {
    let drawn = mesh_order(model, mesh_count).into_iter().map(|(_, _, mesh)| mesh);
    let named: BTreeSet<usize> = drawn.chain(model.instance_mesh_index.filter(|&mesh| mesh < mesh_count)).collect();
    named.into_iter().filter_map(|mesh| u16::try_from(mesh).ok()).collect()
}

/// Reach's node an instance placement follows (`render_object_instances`,
/// M haloreach.dll `sub_18029A238`, X `0x82744CB0`). With the render
/// model's `has node maps` flag (flags +4 bit 2) the placement's
/// `node_index` indexes the `node map mapping` block (+0x110), whose entry
/// is a matrix of the skinning's instance region
/// (`model_skinning_get_instance_node_matrix`, M `sub_18024F228`), which
/// `render_model_build_skinning` (X `0x83046D20`) fills from the instance
/// mesh's `per mesh node map`: its entry there is the skeleton node.
/// Without the flag `node_index` is the node (`model_skinning_get_node_matrix`).
///
/// `node map mapping` is a runtime block (empty in a kit's tags):
/// `render_model_postprocess` (MCC Reach tool.exe `0x140BA2D67`) builds it
/// per skeleton node as that node's first index in the instance mesh's node
/// map, NONE where the map lacks it. Read through it the placement follows
/// its own `node_index`; one whose node the map lacks gives `None`
/// [deviation: the game reads the matrix before the instance region].
///
/// The matrix is the node's skinning matrix (its node matrix times its
/// inverse bind, `render_model_build_skinning_for_base_nodes` X
/// `0x830469C8`), so a placement is authored in model space and rides its
/// node's motion from the bind pose: a vertex at that node with weight 1
/// (`PlainMesh::append_instances`).
pub fn reach_instance_placement_node(render_tag: &TagFile, model: &RenderModel, node_index: i16) -> Option<i16> {
    if !model.flags.contains(blam_tags::render_model::RenderModelFlags::HasNodeMaps) {
        return Some(node_index);
    }
    let root = render_tag.root();
    let instance_map: Vec<i128> = model
        .instance_mesh_index
        .and_then(|mesh| {
            let geometry = root.field("render geometry")?.as_struct()?;
            let map = geometry.field("per mesh node map")?.as_block()?.element(mesh)?.field("node map")?.as_block()?;
            Some(map.iter().filter_map(|entry| entry.read_int_any("node index")).collect())
        })
        .unwrap_or_default();
    // The postprocess builds nothing without an instance mesh node map; the
    // node is then the placement's own.
    if instance_map.is_empty() {
        return Some(node_index);
    }
    let stored = root.field("node map mapping").and_then(|field| field.as_block()).filter(|block| !block.is_empty());
    let mapped = match stored {
        Some(block) => block.element(usize::try_from(node_index).ok()?)?.read_int_any("instance_node map region node index").and_then(|k| usize::try_from(k).ok()),
        None => instance_map.iter().position(|&node| node == i128::from(node_index)),
    }?;
    instance_map.get(mapped).and_then(|&node| i16::try_from(node).ok())
}

/// [`reach_instance_placement_node`] written into each of `model`'s
/// placements (`-1`, which draws nothing, where it is out of range).
fn reach_map_instance_placement_nodes(render_tag: &TagFile, model: &mut RenderModel) {
    let nodes: Vec<i16> = model.instance_placements.iter().map(|placement| reach_instance_placement_node(render_tag, model, placement.node_index).unwrap_or(-1)).collect();
    for (placement, node) in model.instance_placements.iter_mut().zip(nodes) {
        placement.node_index = node;
    }
}

/// Whether a render model is Halo 3's or ODST's: of the generation that
/// shares their geometry, the one whose parts carry no `specialized render`
/// (see [`parts_have_specialized_render`]).
fn is_halo3_or_odst(render_tag: &TagFile) -> bool {
    Game::of(render_tag) == Game::Halo3
        && !parts_have_specialized_render(render_tag)
}

/// Whether the tag's mesh parts carry a `specialized render` field, as
/// Reach's, Halo 4's and H2A's do and Halo 3's and ODST's do not.
fn parts_have_specialized_render(render_tag: &TagFile) -> bool {
    let Some(part) = render_tag
        .root()
        .field("render geometry")
        .and_then(|field| field.as_struct())
        .and_then(|geometry| geometry.field("meshes"))
        .and_then(|field| field.as_block())
        .and_then(|meshes| meshes.element(0))
        .and_then(|mesh| mesh.field("parts"))
        .and_then(|field| field.as_block())
        .and_then(|parts| parts.element(0))
    else {
        return false;
    };
    part.field_names()
        .any(|name| blam_tags::clean_field_name(name) == "specialized render")
}

/// Which mesh parts a plain mesh draws.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PartRule {
    /// Every part with triangles, as Halo CE, Halo 2 and the Campaign
    /// Evolved reconstruction have always been drawn.
    Every,
    /// The Halo 3 family's `part_is_renderable` (see [`part_draws`]).
    Renderable,
}

impl PartRule {
    /// The rule a render model of `generation` is drawn by: the Halo 3
    /// family's geometry carries the part types and render-method indices
    /// `part_is_renderable` reads; the older generations are left as they
    /// were.
    pub fn of(generation: Game) -> Self {
        match generation {
            Game::Halo3 => Self::Renderable,
            Game::Halo1 | Game::Halo2 => Self::Every,
        }
    }

    /// [`Self::of`] for a render model tag, narrowed to Halo 3 and ODST.
    /// Reach, Halo 4 and H2A share the generation but not the rule: their
    /// `part_is_renderable` (Reach X360 0x82674F20, Halo 4 0x82AA0000) skips
    /// a part whose `specialized render` is set, which those parts' own
    /// renderers (fur, decal, shield, water, hologram) draw instead, and
    /// Reach drops the part-type test. Their parts are the ones carrying
    /// that field, so a tag whose parts have it keeps every part drawn.
    pub fn of_tag(render_tag: &TagFile) -> Self {
        if is_halo3_or_odst(render_tag) {
            return Self::Renderable;
        }
        match Game::of(render_tag) {
            Game::Halo3 => Self::Every,
            generation => Self::of(generation),
        }
    }

    fn draws(
        self,
        part: &RenderMeshPart,
        materials: &[RenderModelMaterial],
    ) -> bool {
        self == Self::Every || part_draws(part, materials)
    }
}

/// Where a render model's parts sort among the transparents.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PartSort {
    /// At the engine's sorting position, on its first node: Halo CE's part
    /// centroid, and whatever the Campaign Evolved reconstruction carries.
    Authored,
    /// Halo 2's (Sapien 0x82C500): every part of a section at the origin of
    /// one of the object's skinning matrices. By section, the node that
    /// matrix poses (`halo2_section_node`).
    Node(Vec<usize>),
    /// Halo 3's and every later game's
    /// (`c_object_renderer::submit_object_mesh_parts` and
    /// `add_transparent_mesh_part`, Ares `render/render_objects.cpp` 541-551
    /// and 661-700): the part's positioning point, or the origin when it has
    /// none or its mesh sorts by region index, through its region's first
    /// skinning matrix, taken `region_index * 0.1` farther. The function is
    /// the same in every Sapien: Halo 3 0x14085B620, ODST 0x1408D1D80, Reach
    /// 0x140BAE790, Halo 4 0x140C7B7B0, Halo 2 Anniversary 0x140C79E20. By
    /// mesh, the node that matrix poses (`region_first_node`).
    Region(Vec<usize>),
}

impl PartSort {
    /// How `render_tag`'s game sorts its parts; `rigid` is the one node of
    /// each mesh that has one, in the tag's order.
    pub fn of_tag(render_tag: &TagFile, rigid: &[Option<i16>]) -> Self {
        match Game::of(render_tag) {
            Game::Halo1 => Self::Authored,
            Game::Halo2 => Self::of_sections(render_tag, rigid),
            Game::Halo3 => Self::of_regions(render_tag, rigid),
        }
    }

    /// [`Self::Node`], from a Halo 2 render model's sections.
    fn of_sections(render_tag: &TagFile, rigid: &[Option<i16>]) -> Self {
        let root = render_tag.root();
        let force_node_maps = root.has_flag("flags", "force node maps");
        let sections = root.field("sections").and_then(|field| field.as_block());
        let first_mapped = |section: usize| -> Option<u8> {
            let section = sections.as_ref()?.element(section)?;
            let nodes = section.field_path("section data[0]/node map")?.as_block()?;
            nodes.element(0)?.read_int_any("node index").map(|node| node as u8)
        };
        Self::Node(
            rigid
                .iter()
                .enumerate()
                .map(|(index, &node)| halo2_section_node(force_node_maps, first_mapped(index), node))
                .collect(),
        )
    }

    /// [`Self::Region`], from a gen3 render model's node maps.
    fn of_regions(render_tag: &TagFile, rigid: &[Option<i16>]) -> Self {
        let node_maps = render_tag
            .root()
            .field("render geometry")
            .and_then(|field| field.as_struct())
            .and_then(|geometry| geometry.field("per mesh node map"))
            .and_then(|field| field.as_block());
        let has_node_maps = node_maps.as_ref().is_some_and(|maps| !maps.is_empty());
        let first_mapped = |mesh: usize| -> Option<u8> {
            let map = node_maps.as_ref()?.element(mesh)?;
            let nodes = map.field("node map")?.as_block()?;
            let first = nodes.element(0)?;
            first.read_int_any("node index").map(|node| node as u8)
        };
        Self::Region(
            rigid
                .iter()
                .enumerate()
                .map(|(index, &node)| region_first_node(has_node_maps, first_mapped(index), node))
                .collect(),
        )
    }

    /// How the parts of mesh `mesh_index`, in region `region_index`, sort.
    fn of_mesh(&self, region_index: usize, mesh_index: usize) -> MeshSort {
        match self {
            Self::Authored => MeshSort::Authored,
            Self::Node(nodes) => MeshSort::Node(nodes.get(mesh_index).copied().unwrap_or(0)),
            Self::Region(nodes) => MeshSort::Region {
                region_index,
                node: nodes.get(mesh_index).copied().unwrap_or(0),
            },
        }
    }
}

/// The node whose skinning matrix comes first in a mesh's region, as Halo
/// 3's `render_model_build_skinning` lays them out (Ares
/// `models/model_skinning.cpp:196-237`; Halo 4 Sapien 0x1405130D0 and Halo 2
/// Anniversary Sapien 0x140511260 do the same): the mesh's first node-map entry when
/// the geometry has node maps at all, else its rigid node, else node 0 (the
/// skeleton's own matrices, from the first). A mesh with an empty map in
/// geometry that has them takes node 0.
fn region_first_node(has_node_maps: bool, first_mapped: Option<u8>, rigid: Option<i16>) -> usize {
    if has_node_maps {
        return first_mapped.map_or(0, usize::from);
    }
    rigid.and_then(|node| usize::try_from(node).ok()).unwrap_or(0)
}

/// The node whose skinning matrix a Halo 2 section's parts sort from (Sapien
/// 0x82C500): a section on one node takes that node, or its first node-map
/// entry when the render model forces node maps; a skinned section takes node
/// 0, as does one whose forced map is empty.
fn halo2_section_node(force_node_maps: bool, first_mapped: Option<u8>, rigid: Option<i16>) -> usize {
    let Some(rigid) = rigid else {
        return 0;
    };
    if force_node_maps {
        return first_mapped.map_or(0, usize::from);
    }
    usize::try_from(rigid).unwrap_or(0)
}

/// [`PartSort`] for one mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
enum MeshSort {
    Authored,
    Node(usize),
    Region { region_index: usize, node: usize },
}

impl MeshSort {
    /// Where `part` sorts; `region_sort`: its mesh sorts by the number of its
    /// region.
    fn part(self, region_sort: bool, part: &RenderMeshPart) -> Option<BatchSortPosition> {
        match self {
            Self::Authored => part.sort_position.map(|at| BatchSortPosition {
                point: point3_to_array(at.position),
                node: usize::from(at.node_indices[0]),
                farther: 0.0,
            }),
            Self::Node(node) => Some(BatchSortPosition { point: [0.0; 3], node, farther: 0.0 }),
            Self::Region { region_index, node } => Some(BatchSortPosition {
                point: part
                    .sort_position
                    .filter(|_| !region_sort)
                    .map_or([0.0; 3], |at| point3_to_array(at.position)),
                node,
                farther: region_index as f32 * 0.1,
            }),
        }
    }
}

/// The regions, materials, nodes and markers of `model`, and its meshes in
/// drawing order: a batch for each part `rule` draws, sorted as `sort` says.
/// `pieces` gives the pieces of a mesh by its number, below `mesh_count`.
fn assemble<P: MeshPiece>(
    model: &RenderModel,
    mesh_count: usize,
    pieces: impl Fn(usize) -> Vec<P>,
    rule: PartRule,
    sort: &PartSort,
) -> LoadedRenderModel {
    let node_world = &node_world_transforms(&model.nodes);
    let regions = model.regions.iter().map(|region| RenderModelPreviewRegion {
        name: region.name.clone(),
        permutations: region.permutations.iter().map(|permutation| permutation.name.clone()).collect(),
    });
    // By number as `RenderMeshPart::material_index` has it, which is what the
    // batches carry.
    let materials = model.materials.iter().map(|material| RenderModelMaterial {
        shader_path: material.render_method.clone(),
        shader_group: material.render_method_group,
        ..RenderModelMaterial::default()
    });
    let markers = model.marker_groups.iter().flat_map(|group| {
        group.markers.iter().map(move |marker| RenderModelPreviewMarker {
            name: group.name.clone(),
            node_index: marker.node_index,
            position: transform_marker_position(marker, node_world),
            scale: marker.scale,
            axes: transform_marker_axes(marker, node_world),
            only_under: marker_permutation(model, marker),
        })
    });
    let mut plain = PlainMesh::new(LoadedRenderModel {
        regions: regions.collect(),
        materials: materials.collect(),
        nodes: skeleton_nodes_from_world(&model.nodes, node_world),
        markers: markers.collect(),
        instances: instance_masks(model),
        ..LoadedRenderModel::default()
    });
    for (region_index, permutation, mesh) in mesh_order(model, mesh_count) {
        let region = &model.regions[region_index];
        let permutation = &region.permutations[permutation].name;
        for piece in pieces(mesh) {
            plain.append(&piece, &region.name, permutation, rule, sort.of_mesh(region_index, mesh));
        }
    }
    if let Some(mesh) = model.instance_mesh_index.filter(|&mesh| mesh < mesh_count) {
        plain.append_instances(model, &pieces(mesh), rule);
    }
    plain.finish()
}

/// The plain mesh of `model` over `meshes` that no tag stores.
#[cfg(any(feature = "iostore", test))]
pub(crate) fn plain_model(model: &RenderModel, meshes: &[RenderMesh], rule: PartRule, sort: &PartSort) -> LoadedRenderModel {
    assemble(model, meshes.len(), |mesh| meshes.get(mesh).into_iter().collect::<Vec<&RenderMesh>>(), rule, sort)
}

/// The names of `model`'s instance placements and which of them its
/// permutations allow.
fn instance_masks(model: &RenderModel) -> RenderModelInstances {
    let mut instances = RenderModelInstances {
        names: model.instance_placements.iter().map(|placement| placement.name.clone()).collect(),
        ..RenderModelInstances::default()
    };
    for region in &model.regions {
        if region.permutations.iter().all(|permutation| permutation.mesh_index < 0) {
            instances.empty_regions.insert(region.name.clone());
        }
        for permutation in &region.permutations {
            let words = permutation.instance_mask.iter().rev();
            let mask = words.fold(0u128, |mask, word| mask << 32 | u128::from(*word));
            instances.masks.entry(region.name.clone()).or_default().insert(permutation.name.clone(), mask);
        }
    }
    instances
}

fn marker_permutation(
    model: &RenderModel,
    marker: &Marker,
) -> Option<(String, String)> {
    let region = model
        .regions
        .get(usize::try_from(marker.region_index).ok()?)?;
    let permutation = region
        .permutations
        .get(usize::try_from(marker.permutation_index).ok()?)?;
    Some((region.name.clone(), permutation.name.clone()))
}

/// The loaded model's copy of the skeleton: parent-local bind pose plus the
/// inverse of the accumulated bind world transform, ready for skinning.
pub fn skeleton_nodes(
    nodes: &[Node],
) -> Vec<RenderModelPreviewNode> {
    let world = node_world_transforms(nodes);
    skeleton_nodes_from_world(nodes, &world)
}

/// Builds the skeleton from the bind world transforms already
/// computed for these same nodes, in node order.
fn skeleton_nodes_from_world(
    nodes: &[Node],
    world: &[(RealQuaternion, RealPoint3d)],
) -> Vec<RenderModelPreviewNode> {
    debug_assert_eq!(nodes.len(), world.len());
    nodes
        .iter()
        .zip(world)
        .map(|(node, (world_rot, world_trans))| {
            let bind_world =
                blam_tags::math::matrix_math::Matrix4::from_loc_rot_scale(*world_trans, *world_rot, 1.0);
            let inverse = bind_world.inverse();
            RenderModelPreviewNode {
                name: node.name.clone(),
                parent: node.parent_node,
                bind_rotation: node.default_rotation.normalized().to_array(),
                bind_translation: point3_to_array(node.default_translation),
                inverse_bind: [inverse.m[0], inverse.m[1], inverse.m[2]],
            }
        })
        .collect()
}

pub fn node_world_transforms(
    nodes: &[Node],
) -> Vec<(RealQuaternion, RealPoint3d)> {
    let mut world: Vec<(RealQuaternion, RealPoint3d)> = Vec::with_capacity(nodes.len());
    for node in nodes {
        let local_rot = node.default_rotation.normalized();
        let local_trans = node.default_translation;
        if node.parent_node >= 0
            && let Some((parent_rot, parent_trans)) = world.get(node.parent_node as usize).copied()
        {
            let rot = (parent_rot * local_rot).normalized();
            let trans = parent_trans + (parent_rot * local_trans.as_vector());
            world.push((rot, trans));
            continue;
        }
        world.push((local_rot, local_trans));
    }
    world
}

pub fn transform_marker_position(
    marker: &Marker,
    node_world: &[(RealQuaternion, RealPoint3d)],
) -> [f32; 3] {
    let local = marker.translation;
    let world = if marker.node_index >= 0 {
        node_world
            .get(marker.node_index as usize)
            .map(|(rot, trans)| *trans + (*rot * local.as_vector()))
            .unwrap_or(local)
    } else {
        local
    };
    point3_to_array(world)
}

pub fn transform_marker_axes(
    marker: &Marker,
    node_world: &[(RealQuaternion, RealPoint3d)],
) -> [[f32; 3]; 3] {
    let local_rot = marker.rotation.normalized();
    let world_rot = if marker.node_index >= 0 {
        node_world
            .get(marker.node_index as usize)
            .map(|(rot, _)| (*rot * local_rot).normalized())
            .unwrap_or(local_rot)
    } else {
        local_rot
    };
    [
        vector3_to_array(
            world_rot
                * RealVector3d {
                    i: 1.0,
                    j: 0.0,
                    k: 0.0,
                },
        ),
        vector3_to_array(
            world_rot
                * RealVector3d {
                    i: 0.0,
                    j: 1.0,
                    k: 0.0,
                },
        ),
        vector3_to_array(
            world_rot
                * RealVector3d {
                    i: 0.0,
                    j: 0.0,
                    k: 1.0,
                },
        ),
    ]
}

pub fn point3_to_array(p: RealPoint3d) -> [f32; 3] {
    [p.x, p.y, p.z]
}

pub fn vector3_to_array(v: RealVector3d) -> [f32; 3] {
    [v.i, v.j, v.k]
}

/// A tag path's base name, which names gen3 particle objects (a `pmdf`
/// stores no object names — see `blam_tags::particle_model`). Only the last
/// extension goes, as the JMI extract's file stem drops it:
/// `spark.v2.particle_model` names its objects `spark.v2`. `particle_model`
/// when the path has no usable leaf.
pub fn tag_stem(path: &str) -> String {
    let name = path.rsplit_once('\\').map_or(path, |(_, name)| name);
    // A dot that starts the name is not an extension.
    let stem = match name.rfind('.') {
        Some(dot) if dot > 0 => &name[..dot],
        _ => name,
    };
    if stem.is_empty() { "particle_model" } else { stem }.to_owned()
}

/// Whether the game's color passes draw `part`. Halo 3's
/// `part_is_renderable` (halo3.dll 0x18069EB90; Ares
/// `render/render_mesh.cpp:414-423`) refuses a lightmap-only part (the
/// invisible surfaces baked only to feed the lightmapper), and a part whose
/// render method is NONE or names no shader. ODST Sapien's (0x1408BA090) refuses
/// its light blockers too, a type Halo 3 does not have. It is the only part-type test on
/// the structure, object and instance paths, so the not-drawn and
/// shadow-only types still draw.
pub fn part_draws(
    part: &RenderMeshPart,
    materials: &[RenderModelMaterial],
) -> bool {
    !matches!(part.part_type, GeometryPartType::LightmapOnly | GeometryPartType::LightBlocker)
        && materials
            .get(usize::from(part.material_index))
            .is_some_and(|material| !material.shader_path.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::math::RealPoint2d;
    use blam_tags::render_model::RenderVertex;

    #[test]
    fn a_particle_model_stem_drops_only_its_last_extension() {
        assert_eq!(tag_stem("fx\\spark.v2.particle_model"), "spark.v2");
        assert_eq!(tag_stem("fx\\spark.particle_model"), "spark");
        assert_eq!(tag_stem(""), "particle_model");
    }

    const MOST: usize = u32::MAX as usize;

    #[test]
    fn an_append_that_fits_counts_from_the_vertices_before_it() {
        assert_eq!(
            VertexBase::of(5, 1, Overflow::RefusesAppend).map(|base| base.offset(4)),
            Some(9)
        );
    }

    #[test]
    fn a_refused_append_is_one_whose_vertices_no_longer_fit() {
        for rule in [Overflow::RefusesAppend, Overflow::DropsTriangle] {
            assert_eq!(
                VertexBase::of(MOST - 4, 4, rule).map(|base| base.offset(0)),
                Some(u32::MAX - 4),
                "{rule:?}: exactly fits"
            );
            assert_eq!(
                VertexBase::of(MOST - 4, 5, rule),
                None,
                "{rule:?}: one too many"
            );
            assert_eq!(
                VertexBase::of(MOST + 1, 0, rule),
                None,
                "{rule:?}: the base itself too far"
            );
            assert_eq!(
                VertexBase::of(1, usize::MAX, rule),
                None,
                "{rule:?}: the count overflows"
            );
        }
    }

    #[test]
    fn appended_vertices_grow_the_bounds_and_count_from_those_before() {
        let mut plain = PlainMesh::new(LoadedRenderModel::default());
        let at = |position| RenderModelVertex { position, ..Default::default() };
        let first = plain.push_vertices([at([1.0, 2.0, 3.0])].into_iter());
        assert_eq!(first.map(|base| base.offset(0)), Some(0));
        let second = plain.push_vertices([at([-1.0, 5.0, 0.0])].into_iter());
        assert_eq!(second.map(|base| base.offset(0)), Some(1));
        let model = plain.finish();
        assert_eq!(model.vertices.len(), 2);
        assert_eq!((model.bounds_min, model.bounds_max), ([-1.0, 2.0, 0.0], [1.0, 5.0, 3.0]));
        let empty = PlainMesh::new(LoadedRenderModel::default()).finish();
        assert_eq!((empty.bounds_min, empty.bounds_max), ([0.0; 3], [0.0; 3]));
    }

    #[test]
    fn a_part_is_cut_at_the_end_and_keeps_only_whole_valid_triangles() {
        let indices = [0, 1, 2, 0, 9, 1, 2, 1, 0, 1];
        assert_eq!(part_indices(&indices, 3, 100), &indices[3..]);
        assert!(part_indices(&indices, 20, 3).is_empty(), "starts past the end");
        assert_eq!(part_indices(&indices, usize::MAX, 3), &[] as &[u32]);
        let kept: Vec<_> = valid_triangles(&indices, 3).collect();
        assert_eq!(kept, [[0, 1, 2], [2, 1, 0]], "the one naming 9 and the trailing index go");
    }

    #[test]
    fn a_checked_index_past_32_bits_is_none() {
        let base = VertexBase {
            first: u32::MAX - 1,
        };
        assert_eq!(base.checked_offset(1), Some(u32::MAX));
        assert_eq!(base.checked_offset(2), None);
        assert_eq!(base.offset(1), u32::MAX);
    }

    #[test]
    fn shared_bind_world_preserves_preview_skeleton_and_marker_bits() {
        let turn = RealQuaternion::from_yaw(0.47);
        let node = |name: &str, parent_node, x| Node {
            name: name.to_owned(),
            parent_node,
            first_child_node: -1,
            next_sibling_node: -1,
            default_translation: RealPoint3d { x, y: -0.0, z: -0.3 },
            default_rotation: turn,
            inverse_forward: RealVector3d::ZERO,
            inverse_left: RealVector3d::ZERO,
            inverse_up: RealVector3d::ZERO,
            inverse_position: RealPoint3d::ZERO,
            inverse_scale: 1.0,
            distance_from_parent: 0.0,
        };
        let markers = [2, 3, -1, 42].map(|node_index| Marker {
            region_index: -1,
            permutation_index: -1,
            node_index,
            translation: RealPoint3d { x: 0.2, y: -0.0, z: 0.45 },
            rotation: RealQuaternion::from_yaw(-0.2),
            scale: 0.75,
        });
        let model = RenderModel {
            nodes: vec![
                node("root", -1, 0.1),
                node("arm", 0, 0.85),
                node("hand", 1, 0.3),
                node("forward-parent", 4, -0.0),
                node("other-root", -1, 0.7),
            ],
            marker_groups: vec![blam_tags::render_model::MarkerGroup {
                name: "attachment".to_owned(),
                markers: markers.to_vec(),
            }],
            ..Default::default()
        };

        let world = node_world_transforms(&model.nodes);
        let skeleton = skeleton_nodes(&model.nodes);
        let preview = plain_model(&model, &[], PartRule::Every, &PartSort::Authored);
        assert_eq!(preview.nodes.len(), skeleton.len());
        for (actual, expected) in preview.nodes.iter().zip(&skeleton) {
            assert_eq!(actual.name, expected.name);
            assert_eq!(actual.parent, expected.parent);
            assert_eq!(
                actual.bind_rotation.map(f32::to_bits),
                expected.bind_rotation.map(f32::to_bits),
            );
            assert_eq!(
                actual.bind_translation.map(f32::to_bits),
                expected.bind_translation.map(f32::to_bits),
            );
            assert_eq!(
                actual.inverse_bind.map(|row| row.map(f32::to_bits)),
                expected.inverse_bind.map(|row| row.map(f32::to_bits)),
            );
        }
        assert_eq!(preview.markers.len(), markers.len());
        for (actual, marker) in preview.markers.iter().zip(&markers) {
            assert_eq!(actual.name, "attachment");
            assert_eq!(actual.node_index, marker.node_index);
            assert_eq!(
                actual.position.map(f32::to_bits),
                transform_marker_position(marker, &world).map(f32::to_bits),
            );
            assert_eq!(
                actual.axes.map(|axis| axis.map(f32::to_bits)),
                transform_marker_axes(marker, &world).map(|axis| axis.map(f32::to_bits)),
            );
            assert_eq!(actual.scale.to_bits(), marker.scale.to_bits());
            assert_eq!(actual.only_under, None);
        }
    }

    #[test]
    fn indexed_preview_keeps_shared_vertices_and_part_batches() {
        let vertex = |x, y| RenderVertex {
            position: RealPoint3d { x, y, z: 0.0 },
            texcoord: RealPoint2d { x, y },
            normal: RealVector3d {
                i: 0.0,
                j: 0.0,
                k: 1.0,
            },
            tangent: RealVector3d::ZERO,
            binormal: RealVector3d::ZERO,
            node_indices: [0; 4],
            node_weights: [0.0; 4],
            lightmap_texcoord: RealPoint2d { x: 0.0, y: 0.0 },
            vert_color: RealVector3d::ZERO,
            texcoord1: blam_tags::math::RealPoint2d::ZERO,
        };
        let part = |index_start| RenderMeshPart {
            material_index: index_start as u16 / 3,
            index_start,
            index_count: 3,
            part_type: GeometryPartType::OpaqueNonShadowing,
            sort_position: None,
            flags: Default::default(),
        };
        let mesh = RenderMesh {
            vertices: vec![
                vertex(0.0, 0.0),
                vertex(1.0, 0.0),
                vertex(1.0, 1.0),
                vertex(0.0, 1.0),
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
            parts: vec![part(0), part(3)],
            subparts: Vec::new(),
            rigid_node_index: None,
            use_region_index_for_sorting: false,
            has_vertex_color: false,
            vertex_type: Default::default(),
        };
        let mut plain = PlainMesh::new(LoadedRenderModel::default());
        plain.append(&&mesh, "body", "default", PartRule::Every, MeshSort::Authored);
        let preview = plain.finish();

        assert_eq!(preview.vertices.len(), 4);
        assert_eq!(&preview.indices[..], [0, 1, 2, 0, 2, 3]);
        assert_eq!(preview.batches.len(), 2);
        assert_eq!(
            (
                preview.batches[0].index_start,
                preview.batches[0].index_count
            ),
            (0, 3)
        );
        assert_eq!(
            (
                preview.batches[1].index_start,
                preview.batches[1].index_count
            ),
            (3, 3)
        );
    }

    /// Halo 3 sorts a transparent part by its positioning point
    /// through its region's first skinning matrix, a tenth farther per region
    /// (Ares `render/render_objects.cpp` 541-551, 661-700); the point is the
    /// origin when the part has none or its mesh sorts by region index.
    #[test]
    fn halo_3_parts_sort_by_their_positioning_point_on_the_regions_first_node() {
        let vertex = |x, y| RenderVertex {
            position: RealPoint3d { x, y, z: 0.0 },
            texcoord: RealPoint2d { x, y },
            normal: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            tangent: RealVector3d::ZERO,
            binormal: RealVector3d::ZERO,
            node_indices: [0; 4],
            node_weights: [0.0; 4],
            lightmap_texcoord: RealPoint2d { x: 0.0, y: 0.0 },
            vert_color: RealVector3d::ZERO,
            texcoord1: blam_tags::math::RealPoint2d::ZERO,
        };
        let positioned = blam_tags::render_model::SortingPosition {
            position: RealPoint3d { x: 1.0, y: 2.0, z: 3.0 },
            plane: Default::default(),
            radius: 0.0,
            node_indices: [7, 0, 0, 0],
            node_weights: [1.0, 0.0, 0.0],
        };
        let part = |index_start, sort_position: Option<blam_tags::render_model::SortingPosition>| RenderMeshPart {
            material_index: 0,
            index_start,
            index_count: 3,
            part_type: GeometryPartType::Transparent,
            sort_position,
            flags: Default::default(),
        };
        let mesh = |by_region| {
            let mut mesh = RenderMesh::new(
                vec![vertex(0.0, 0.0), vertex(1.0, 0.0), vertex(1.0, 1.0)],
                vec![0, 1, 2, 0, 1, 2],
                vec![part(0, Some(positioned)), part(3, None)],
                None,
            );
            mesh.use_region_index_for_sorting = by_region;
            mesh
        };
        let sorts = |mesh: &RenderMesh, sort| {
            let mut plain = PlainMesh::new(LoadedRenderModel::default());
            plain.append(&mesh, "body", "default", PartRule::Every, sort);
            plain.model.batches.iter().map(|batch| batch.sort_position).collect::<Vec<_>>()
        };
        let at = |point, node, farther| Some(BatchSortPosition { point, node, farther });
        let region = MeshSort::Region { region_index: 2, node: 5 };
        assert_eq!(
            sorts(&mesh(false), region),
            [at([1.0, 2.0, 3.0], 5, 0.2), at([0.0; 3], 5, 0.2)],
            "the positioning point, or the origin, on the region's node and not the point's own"
        );
        assert_eq!(
            sorts(&mesh(true), region),
            [at([0.0; 3], 5, 0.2), at([0.0; 3], 5, 0.2)],
            "a mesh that sorts by region index sorts every part from the origin"
        );
        assert_eq!(
            sorts(&mesh(false), MeshSort::Authored),
            [at([1.0, 2.0, 3.0], 7, 0.0), None],
            "Halo CE keeps its centroid on its own node"
        );
        assert_eq!(
            sorts(&mesh(false), MeshSort::Node(4)),
            [at([0.0; 3], 4, 0.0), at([0.0; 3], 4, 0.0)],
            "a Halo 2 section sorts whole, from its node's matrix"
        );
        assert_eq!(
            PartSort::Region(vec![4, 9]).of_mesh(3, 1),
            MeshSort::Region { region_index: 3, node: 9 }
        );
        assert_eq!(PartSort::Node(vec![4, 9]).of_mesh(3, 1), MeshSort::Node(9));
    }

    /// Every game past Halo 2 takes the region rule, from its own tag: the
    /// mesh's rigid node, or its first mapped node once the tag has node maps.
    #[test]
    fn every_later_games_render_model_sorts_by_region() {
        use blam_tags::TagFieldData;
        for game in ["halo3_mcc", "halo3odst_mcc", "haloreach_mcc", "halo4_mcc", "halo2amp_mcc"] {
            let schema = blam_tags::test_kits::definition(&format!("{game}/render_model.json"));
            let mut tag = TagFile::new(schema).unwrap();
            assert_eq!(PartSort::of_tag(&tag, &[Some(3)]), PartSort::Region(vec![3]), "{game}: its rigid node");
            {
                let mut root = tag.root_mut();
                let mut maps = root.field_path_mut("render geometry/per mesh node map").unwrap();
                let mut maps = maps.as_block_mut().unwrap();
                let map = maps.add_element();
                let mut map = maps.element_mut(map).unwrap();
                let mut nodes = map.field_mut("node map").unwrap();
                let mut nodes = nodes.as_block_mut().unwrap();
                let first = nodes.add_element();
                let mut first = nodes.element_mut(first).unwrap();
                let mut node = first.field_mut("node index").unwrap();
                // Signed in the earlier games' tags, unsigned in the later ones'.
                if node.set(TagFieldData::CharInteger(7)).is_err() {
                    node.set(TagFieldData::ByteInteger(7)).unwrap();
                }
            }
            assert_eq!(
                PartSort::of_tag(&tag, &[Some(3), Some(3)]),
                PartSort::Region(vec![7, 0]),
                "{game}: its first mapped node, and node 0 for a mesh with no map"
            );
        }
    }

    /// Halo 2's section node (Sapien 0x82C500), read from the tag.
    #[test]
    fn a_halo_2_section_sorts_from_its_node_or_its_first_mapped_node() {
        use blam_tags::TagFieldData;
        let schema = blam_tags::test_kits::definition("halo2_mcc/render_model.json");
        let mut tag = TagFile::new(schema).unwrap();
        {
            let mut root = tag.root_mut();
            let mut sections = root.field_mut("sections").unwrap();
            let mut sections = sections.as_block_mut().unwrap();
            for _ in 0..3 {
                sections.add_element();
            }
            for section in [0, 2] {
                let mut section = sections.element_mut(section).unwrap();
                let mut data = section.field_mut("section data").unwrap();
                let mut data = data.as_block_mut().unwrap();
                let added = data.add_element();
                let mut data = data.element_mut(added).unwrap();
                let mut nodes = data.field_mut("node map").unwrap();
                let mut nodes = nodes.as_block_mut().unwrap();
                let first = nodes.add_element();
                nodes.element_mut(first).unwrap().field_mut("node index").unwrap().set(TagFieldData::CharInteger(7)).unwrap();
            }
        }
        // Two sections on node 3, the second with no node map, then a skinned one.
        let rigid = [Some(3), Some(3), None];
        assert_eq!(PartSort::of_sections(&tag, &rigid), PartSort::Node(vec![3, 3, 0]));
        tag.root_mut().field_mut("flags").unwrap().flag_mut("force node maps").unwrap().set(true).unwrap();
        assert_eq!(PartSort::of_sections(&tag, &rigid), PartSort::Node(vec![7, 0, 0]));
    }

    /// The node a Halo 3 region's first skinning matrix poses: the mesh's
    /// first node-map entry once the geometry has node maps, whatever its
    /// rigid node; else its rigid node; else node 0.
    #[test]
    fn a_halo_3_regions_first_matrix_is_its_first_mapped_node_else_its_rigid_node() {
        assert_eq!(region_first_node(true, Some(12), Some(3)), 12);
        assert_eq!(region_first_node(true, None, Some(3)), 0);
        assert_eq!(region_first_node(false, Some(12), Some(3)), 3);
        assert_eq!(region_first_node(false, None, None), 0);
    }

    #[test]
    fn halo_3_parts_the_color_passes_skip_are_not_drawn() {
        let part = |part_type, material_index| RenderMeshPart {
            material_index,
            index_start: 0,
            index_count: 3,
            part_type,
            sort_position: None,
            flags: Default::default(),
        };
        let material = |shader: &str| RenderModelMaterial {
            shader_path: shader.to_owned(),
            ..Default::default()
        };
        let materials = [material(r"levels\shaders\floor"), material("")];
        // Lightmap-only, an empty shader and a material past the end all
        // stay out; the not-drawn and shadow-only types still draw.
        assert!(!part_draws(&part(GeometryPartType::LightmapOnly, 0), &materials));
        assert!(!part_draws(&part(GeometryPartType::LightBlocker, 0), &materials));
        assert!(!part_draws(&part(GeometryPartType::OpaqueShadowCasting, 1), &materials));
        assert!(!part_draws(&part(GeometryPartType::OpaqueShadowCasting, 2), &materials));
        assert!(part_draws(&part(GeometryPartType::OpaqueNotDrawn, 0), &materials));
        assert!(part_draws(&part(GeometryPartType::OpaqueShadowOnly, 0), &materials));
        assert!(part_draws(&part(GeometryPartType::Transparent, 0), &materials));
        // Only the Halo 3 family goes by it.
        let lightmap = part(GeometryPartType::LightmapOnly, 0);
        assert!(!PartRule::of(Game::Halo3).draws(&lightmap, &materials));
        assert!(PartRule::of(Game::Halo2).draws(&lightmap, &materials));
        assert!(PartRule::of(Game::Halo1).draws(&lightmap, &materials));
    }

    #[test]
    fn a_permutation_of_mesh_none_draws_nothing_whatever_its_count() {
        let permutation = |mesh_index, mesh_count| blam_tags::Permutation {
            name: String::new(),
            mesh_index,
            mesh_count,
            instance_mask: [0; 4],
        };
        let region = |permutations| blam_tags::Region {
            name: String::new(),
            permutations,
        };
        let model = RenderModel {
            regions: vec![
                region(vec![permutation(0, 1)]),
                region(vec![permutation(-1, 1)]),
                region(vec![permutation(1, 2)]),
            ],
            ..Default::default()
        };
        assert_eq!(
            mesh_order(&model, 3),
            [(0, 0, 0), (2, 0, 1), (2, 0, 2)]
        );
    }

    /// A placement draws its own subpart where its transform puts it, on its
    /// node alone; a mirrored one winds backward.
    #[test]
    fn an_instance_carries_its_subpart_to_its_node() {
        let vertex = |x, y| RenderVertex { position: RealPoint3d { x, y, z: 0.0 }, ..Default::default() };
        let mesh = RenderMesh {
            subparts: [0, 3].map(|index_start| RenderMeshSubpart { part_index: 0, index_start, index_count: 3 }).into(),
            ..RenderMesh::new(
                vec![vertex(0.0, 0.0), vertex(1.0, 0.0), vertex(1.0, 1.0), vertex(0.0, 1.0)],
                vec![0, 1, 2, 0, 2, 3],
                vec![RenderMeshPart {
                    material_index: 0,
                    index_start: 0,
                    index_count: 6,
                    part_type: GeometryPartType::OpaqueShadowCasting,
                    sort_position: None,
                    flags: Default::default(),
                }],
                None,
            )
        };
        let axis = |i, j, k| RealVector3d { i, j, k };
        let placement = |name: &str, node_index, scale| blam_tags::render_model::InstancePlacement {
            name: name.to_owned(),
            node_index,
            scale,
            forward: axis(1.0, 0.0, 0.0),
            left: axis(0.0, 1.0, 0.0),
            up: axis(0.0, 0.0, 1.0),
            position: RealPoint3d { x: 10.0, y: 0.0, z: 0.0 },
        };
        let model = RenderModel {
            instance_placements: vec![placement("near", 2, 1.0), placement("mirrored", 5, -1.0)],
            instance_mesh_index: Some(0),
            ..Default::default()
        };
        let loaded = plain_model(&model, &[mesh], PartRule::Every, &PartSort::Authored);
        assert_eq!(loaded.instances.names, ["near", "mirrored"]);
        assert_eq!(loaded.instances.batches, std::collections::BTreeMap::from([(0, 0), (1, 1)]));
        assert_eq!(&loaded.indices[..], [0, 1, 2, 3, 5, 4]);
        assert_eq!(loaded.vertices[2].position, [11.0, 1.0, 0.0]);
        assert_eq!(loaded.vertices[4].position, [9.0, -1.0, 0.0]);
        assert_eq!((loaded.vertices[0].node_indices[0], loaded.vertices[3].node_indices[0]), (2.0, 5.0));
        assert_eq!(loaded.vertices[3].node_weights, [1.0, 0.0, 0.0, 0.0]);
    }
}
