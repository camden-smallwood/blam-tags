//! A loaded render model's parts (Ares `models/render_models.cpp`): which
//! per-vertex stream a model carries beside its vertices, and the order its
//! meshes are drawn in; appending geometry to a loaded model (where an
//! append's indices count from, and what each append does once the vertices
//! no longer fit a 32-bit index); and the per-vertex streams beside the
//! model's vertices, such as a game's PRT coefficients, kept parallel to the
//! vertices as overlays, cloth and attached objects add to them. No Ares
//! counterpart for the appends and streams: the game's geometry is built by
//! the tools.

use blam_tags::RenderModel;
use crate::models::models::{LoadedRenderModel, RenderModelVertex};
use std::collections::HashMap;
use blam_tags::TagFile;
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealQuaternion, RealVector3d};
use blam_tags::render_model::{Marker, Node, RenderMesh};
use crate::models::models::{BatchSortPosition, RenderModelBatch, RenderModelLayer, RenderModelMaterial};
use crate::models::render_model_markers::{RenderModelPreviewMarker, RenderModelPreviewNode, RenderModelPreviewRegion};
use crate::render::render_error_report::append_model_errors;

/// How many nodes a skinned model may have: its skinning palette's length,
/// three vec4 rows per node. A node index is a byte, so 256 covers every
/// skeleton any graph can address (`model_constants.h`'s
/// `MAXIMUM_NODES_PER_MODEL` is 255; Reach's halsey alone has 163 nodes,
/// and a budget of 96 refused her animations). 768 vec4 rows sit well
/// inside desktop uniform limits, whose practical floor is 1024 vec4. A
/// model with more nodes is not skinned; a collision or physics part bound
/// to a node past it is left out.
pub const SKINNING_NODE_LIMIT: usize = 256;

/// Which stream: what a pipeline asks for when it draws by one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VertexStreamKind {
    /// The dx9 `Prt` layer's clusters and weights.
    Dx9Prt,
    /// The gen3 shaders' baked coefficients.
    Gen3Prt,
    /// Halo 2's decorators' and Halo CE's detail objects' placements, for
    /// their vertex shaders.
    Decorator,
}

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

// Per-vertex streams.


/// A stream a game's models carry beside their vertices.
pub trait VertexStream: Sync {
    fn kind(&self) -> VertexStreamKind;

    /// Whether `preview` carries it.
    fn present(&self, preview: &LoadedRenderModel) -> bool;

    /// Stay parallel to `count` added vertices that have none of it.
    fn pad(&self, preview: &mut LoadedRenderModel, count: usize);

    /// Take on an attached object's own for its `count` vertices, or pad.
    fn append_attached(
        &self,
        preview: &mut LoadedRenderModel,
        _attached: &LoadedRenderModel,
        count: usize,
    ) {
        self.pad(preview, count);
    }
}

// Appending geometry.

/// What an append does when the preview's vertices, with its own, outgrow a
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

/// Append `vertices` to `preview`, growing its bounds over each, and return
/// where their indices count from; `None`, and nothing appended, when `rule`
/// refuses them.
pub fn push_vertices(
    preview: &mut LoadedRenderModel,
    vertices: impl ExactSizeIterator<Item = RenderModelVertex>,
    rule: Overflow,
) -> Option<VertexBase> {
    let base = VertexBase::of(preview.vertices.len(), vertices.len(), rule)?;
    preview.vertices.reserve(vertices.len());
    for vertex in vertices {
        expand_preview_bounds_local(&mut preview.bounds_min, &mut preview.bounds_max, vertex.position);
        preview.vertices.push(vertex);
    }
    Some(base)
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

/// A preview with nothing in it yet: bounds every append can only shrink
/// onto what it adds.
pub fn empty_preview() -> LoadedRenderModel {
    LoadedRenderModel {
        bounds_min: [f32::INFINITY; 3],
        bounds_max: [f32::NEG_INFINITY; 3],
        ..Default::default()
    }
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

/// What a render model's generation adds to it as it is built: Halo CE's shader
/// permutations. Where each game's parts sort is settled as they are built
/// (`PartSort`).
pub fn finish_render_model(
    generation: blam_tags::game::Game,
    render_tag: &TagFile,
    preview: &mut LoadedRenderModel,
) {
    if generation == blam_tags::game::Game::Halo1 {
        read_shader_permutations(render_tag, preview);
    }
}

/// The render model's precomputed transfer, by the fields its tag has: Halo
/// 2's `PRT info` (which Halo 2 Anniversary's self-describing tags carry
/// too, so this does not go by generation), and the Halo 3 family's
/// `per_mesh_prt_data`.
pub fn read_render_prt(
    render_tag: &TagFile,
    render_model: &blam_tags::RenderModel,
    render_meshes: &[blam_tags::render_model::RenderMesh],
    preview: &mut LoadedRenderModel,
) {
    preview.h2.prt = crate::geometry::geometry_definitions_halo2::read_model_prt(render_tag, render_model, render_meshes)
        .filter(|prt| prt.vertices.len() == preview.vertices.len());
    // Instances draw `static_lighting_sh`, with no transfer of their own.
    let instance_vertices = preview.instances.vertex_count;
    preview.gen3.prt =
        crate::geometry::geometry_definitions::read_gen3_prt(render_tag, render_model, render_meshes)
            .map(|mut prt| {
                prt.pad(instance_vertices);
                prt
            })
            .filter(|prt| prt.vertices.len() == preview.vertices.len());
}


/// A gbxmodel's `shaders` run parallel to its materials.
pub fn read_shader_permutations(
    render_tag: &TagFile,
    preview: &mut LoadedRenderModel,
) {
    let Some(shaders) = render_tag
        .root()
        .field("shaders")
        .and_then(|field| field.as_block())
    else {
        return;
    };
    for (index, material) in preview.materials.iter_mut().enumerate() {
        let permutation = shaders
            .element(index)
            .and_then(|shader| shader.read_int_any("permutation"));
        material.ce.permutation = usize::try_from(permutation.unwrap_or(0)).unwrap_or(0);
    }
}

/// Build preview geometry from a `particle_model` (`pmdf` or Halo 2
/// `PRTM`).
///
/// blam-tags does the decode — splitting the merged strip at the
/// `m_gpu_data/m_variants` boundaries (gen3) or the `models[]` ranges
/// (Halo 2), decompressing positions through the compression bounds, and
/// compacting each object to its own vertex set. Each object lands as a
/// one-permutation region so the existing region list doubles as an
/// object toggle, which is the closest thing the tag has to structure.
pub fn particle_model_geometry(
    tag: &TagFile,
    stem: &str,
) -> Result<LoadedRenderModel, String> {
    let meshes = blam_tags::particle_model_meshes(tag, stem).map_err(|e| e.to_string())?;

    let mut preview = empty_preview();

    for mesh in &meshes {
        let vertices = mesh.vertices.iter().map(|vertex| RenderModelVertex {
            position: [vertex.position.x, vertex.position.y, vertex.position.z],
            normal: [vertex.normal.i, vertex.normal.j, vertex.normal.k],
            // Particle models carry no tangent frame, and this path has no
            // materials to texture with — the defaults leave it unshaded.
            ..Default::default()
        });
        let Some(vertex_base) = push_vertices(&mut preview, vertices, Overflow::RefusesAppend) else {
            continue;
        };

        let Ok(index_start) = u32::try_from(preview.indices.len()) else {
            continue;
        };
        preview
            .indices
            .extend(mesh.indices.iter().map(|&index| vertex_base.offset(index)));
        let Ok(index_end) = u32::try_from(preview.indices.len()) else {
            continue;
        };
        let index_count = index_end - index_start;
        if index_count == 0 {
            continue;
        }

        preview.regions.push(RenderModelPreviewRegion {
            name: mesh.name.clone(),
            permutations: vec![PARTICLE_OBJECT_PERMUTATION.to_owned()],
        });
        preview.batches.push(RenderModelBatch {
            region_name: mesh.name.clone(),
            permutation_name: PARTICLE_OBJECT_PERMUTATION.to_owned(),
            material_index: 0,
            index_start,
            index_count,
            flat_color: None,
            layer: RenderModelLayer::Render,
            outline: Default::default(),
            sort_position: None,
        });
    }

    if preview.vertices.is_empty() {
        preview.bounds_min = [0.0; 3];
        preview.bounds_max = [0.0; 3];
    }
    Ok(preview)
}

/// A particle object has no permutations; the region list still needs a
/// selectable entry per region, so every object gets this single one.
pub const PARTICLE_OBJECT_PERMUTATION: &str = "default";

/// Build preview geometry from a render-geometry tag — a `render_model`
/// (`mode`), a Halo CE `gbxmodel` (`mod2`), or a Halo 2 `render_model`.
///
/// One tag→geometry path for every engine: blam-tags' `RenderModel::from_tag`
/// / `derive_render_meshes` game-dispatch (H3 reads `render geometry`, H2 the
/// `sections`, Halo CE the gbxmodel `geometries`), so batches carry the render
/// model's own region/permutation names and stay in sync with the variant
/// selection. JMS is export-only — never used for rendering.
///
/// `game` is the kit's game, where known: the tag alone does not tell Reach
/// from Halo 4, and only Reach maps its instance placements' nodes
/// ([`reach_instance_placement_node`]).
pub fn render_model_geometry(
    render_tag: &TagFile,
    game: Option<GameId>,
) -> Result<LoadedRenderModel, String> {
    render_model_geometry_at(render_tag, game, None)
}

/// [`render_model_geometry`] at a Halo CE or Halo 2 level of detail, by
/// index, lowest first; `None` for the highest.
pub fn render_model_geometry_at(
    render_tag: &TagFile,
    game: Option<GameId>,
    detail_level: Option<usize>,
) -> Result<LoadedRenderModel, String> {
    let mut render_model = RenderModel::from_tag(render_tag).map_err(|error| error.to_string())?;
    let render_meshes =
        RenderModel::derive_render_meshes(render_tag).map_err(|error| error.to_string())?;
    let detail_levels = crate::models::render_model_definitions_dx9::apply_detail_level(
        render_tag,
        &mut render_model,
        render_meshes.len(),
        detail_level,
    );
    if game == Some(GameId::HaloReach) {
        reach_map_instance_placement_nodes(render_tag, &mut render_model);
    }
    let generation = blam_tags::game::Game::of(render_tag);
    let mut preview = render_model_to_loaded(
        &render_model,
        &render_meshes,
        PartRule::of_tag(render_tag),
        &PartSort::of_tag(render_tag, &render_meshes),
    );
    preview.detail_levels = detail_levels;
    finish_render_model(generation, render_tag, &mut preview);
    read_render_prt(render_tag, &render_model, &render_meshes, &mut preview);
    append_model_errors(render_tag, &mut preview, RenderModelLayer::Render);
    Ok(preview)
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
/// ([`append_instances_to_model`]).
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
    blam_tags::game::Game::of(render_tag) == blam_tags::game::Game::Halo3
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

/// Which mesh parts a preview draws.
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
    pub fn of(generation: blam_tags::game::Game) -> Self {
        match generation {
            blam_tags::game::Game::Halo3 => Self::Renderable,
            _ => Self::Every,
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
        match blam_tags::game::Game::of(render_tag) {
            blam_tags::game::Game::Halo3 => Self::Every,
            generation => Self::of(generation),
        }
    }

    fn draws(
        self,
        part: &blam_tags::render_model::RenderMeshPart,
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
    /// How `render_tag`'s game sorts its parts; `meshes` are its derived
    /// meshes, in the tag's order.
    pub fn of_tag(render_tag: &TagFile, meshes: &[RenderMesh]) -> Self {
        match blam_tags::game::Game::of(render_tag) {
            blam_tags::game::Game::Halo1 => Self::Authored,
            blam_tags::game::Game::Halo2 => Self::of_sections(render_tag, meshes),
            blam_tags::game::Game::Halo3 => Self::of_regions(render_tag, meshes),
        }
    }

    /// [`Self::Node`], from a Halo 2 render model's sections.
    fn of_sections(render_tag: &TagFile, meshes: &[RenderMesh]) -> Self {
        let root = render_tag.root();
        let force_node_maps = crate::tag_files::tag_fields::has_flag(root, "flags", "force node maps");
        let sections = root.field("sections").and_then(|field| field.as_block());
        let first_mapped = |section: usize| -> Option<u8> {
            let section = sections.as_ref()?.element(section)?;
            let nodes = section.field_path("section data[0]/node map")?.as_block()?;
            nodes.element(0)?.read_int_any("node index").map(|node| node as u8)
        };
        Self::Node(
            meshes
                .iter()
                .enumerate()
                .map(|(index, mesh)| halo2_section_node(force_node_maps, first_mapped(index), mesh.rigid_node_index))
                .collect(),
        )
    }

    /// [`Self::Region`], from a gen3 render model's node maps.
    fn of_regions(render_tag: &TagFile, meshes: &[RenderMesh]) -> Self {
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
            meshes
                .iter()
                .enumerate()
                .map(|(index, mesh)| {
                    region_first_node(has_node_maps, first_mapped(index), mesh.rigid_node_index)
                })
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
    /// Where `part`, of `mesh`, sorts.
    fn part(self, mesh: &RenderMesh, part: &blam_tags::render_model::RenderMeshPart) -> Option<BatchSortPosition> {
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
                    .filter(|_| !mesh.use_region_index_for_sorting)
                    .map_or([0.0; 3], |at| point3_to_array(at.position)),
                node,
                farther: region_index as f32 * 0.1,
            }),
        }
    }
}

/// Build flat preview geometry with draw batches grouped by region and
/// permutation. Ported from blam-tags so the GUI owns its preview type; the
/// render meshes are derived separately via `RenderModel::derive_render_meshes`.
/// `rule` says which parts draw, and `sort` where they sort.
pub fn render_model_to_loaded(
    model: &RenderModel,
    render_meshes: &[RenderMesh],
    rule: PartRule,
    sort: &PartSort,
) -> LoadedRenderModel {
    let node_world = node_world_transforms(&model.nodes);
    let mut preview = LoadedRenderModel {
        regions: model
            .regions
            .iter()
            .map(|region| RenderModelPreviewRegion {
                name: region.name.clone(),
                permutations: region
                    .permutations
                    .iter()
                    .map(|permutation| permutation.name.clone())
                    .collect(),
            })
            .collect(),
        // Index-aligned with `RenderMeshPart::material_index`, which is what
        // the batches carry, so a batch's shader is `materials[index]`.
        materials: model
            .materials
            .iter()
            .map(|material| RenderModelMaterial {
                shader_path: material.render_method.clone(),
                shader_group: material.render_method_group,
                ce: Default::default(),
                h2: Default::default(),
                object: 0,
                surface: String::new(),
            })
            .collect(),
        nodes: skeleton_nodes_from_world(&model.nodes, &node_world),
        ..empty_preview()
    };

    for (region_index, permutation, mesh_index) in crate::models::render_models::mesh_order(model, render_meshes.len()) {
        let (region, permutation) = (
            &model.regions[region_index],
            &model.regions[region_index].permutations[permutation],
        );
        append_render_mesh_to_model(
            &mut preview,
            &render_meshes[mesh_index],
            &region.name,
            &permutation.name,
            rule,
            sort.of_mesh(region_index, mesh_index),
        );
    }

    append_instances_to_model(&mut preview, model, render_meshes, rule);

    if preview.vertices.is_empty() {
        preview.bounds_min = [0.0; 3];
        preview.bounds_max = [0.0; 3];
    }

    for group in &model.marker_groups {
        for marker in &group.markers {
            preview.markers.push(RenderModelPreviewMarker {
                name: group.name.clone(),
                node_index: marker.node_index,
                position: transform_marker_position(marker, &node_world),
                scale: marker.scale,
                axes: transform_marker_axes(marker, &node_world),
                only_under: marker_permutation(model, marker),
            });
        }
    }

    preview
}

fn marker_permutation(
    model: &RenderModel,
    marker: &blam_tags::render_model::Marker,
) -> Option<(String, String)> {
    let region = model
        .regions
        .get(usize::try_from(marker.region_index).ok()?)?;
    let permutation = region
        .permutations
        .get(usize::try_from(marker.permutation_index).ok()?)?;
    Some((region.name.clone(), permutation.name.clone()))
}

/// `render_object_context_instances`: each placement draws its subpart of the
/// instance mesh, carried from there into the model by its own transform and
/// riding its node from then on. A mirrored one winds backward.
fn append_instances_to_model(
    preview: &mut LoadedRenderModel,
    model: &RenderModel,
    render_meshes: &[RenderMesh],
    rule: PartRule,
) {
    let instances = &mut preview.instances;
    instances.empty_regions = model
        .regions
        .iter()
        .filter(|region| {
            region
                .permutations
                .iter()
                .all(|permutation| permutation.mesh_index < 0)
        })
        .map(|region| region.name.clone())
        .collect();
    for region in &model.regions {
        for permutation in &region.permutations {
            let mask = permutation
                .instance_mask
                .iter()
                .rev()
                .fold(0u128, |mask, word| mask << 32 | *word as u128);
            instances
                .masks
                .entry(region.name.clone())
                .or_default()
                .insert(permutation.name.clone(), mask);
        }
    }
    instances.names = model
        .instance_placements
        .iter()
        .map(|placement| placement.name.clone())
        .collect();
    let Some(mesh) = model
        .instance_mesh_index
        .and_then(|mesh| render_meshes.get(mesh))
    else {
        return;
    };
    let first_vertex = preview.vertices.len();
    for (instance, (placement, subpart)) in model
        .instance_placements
        .iter()
        .zip(&mesh.subparts)
        .enumerate()
    {
        let (Some(part), Ok(node)) = (
            mesh.parts.get(subpart.part_index as usize),
            usize::try_from(placement.node_index),
        ) else {
            continue;
        };
        if !rule.draws(part, &preview.materials) {
            continue;
        }
        let start = subpart.index_start as usize;
        let Some(source) = mesh
            .indices
            .get(start..start + subpart.index_count as usize)
        else {
            continue;
        };
        let scale = placement.scale;
        let axes = [placement.forward, placement.left, placement.up].map(vector3_to_array);
        let turned = |vector: [f32; 3]| blam_tags::math::real_math::basis_apply(&axes, vector);
        let direction = |vector: [f32; 3]| turned(vector).map(|value| value * scale.signum());
        let origin = point3_to_array(placement.position);
        // Each vertex the triangles name is added once, numbered from 0 in
        // the order they are first named.
        let mut remapped = HashMap::new();
        let mut vertices = Vec::new();
        let mut indices = Vec::with_capacity(source.len());
        for index in crate::models::render_models::valid_triangles(source, mesh.vertices.len()).flatten() {
            let next = remapped.len() as u32;
            let at = *remapped.entry(index).or_insert(next);
            if at == next {
                let vertex = &mesh.vertices[index as usize];
                let placed = turned(point3_to_array(vertex.position));
                vertices.push(RenderModelVertex {
                    position: std::array::from_fn(|axis| placed[axis] * scale + origin[axis]),
                    normal: direction(vector3_to_array(vertex.normal)),
                    texcoord: [vertex.texcoord.x, vertex.texcoord.y],
                    tangent: direction(vector3_to_array(vertex.tangent)),
                    binormal: direction(vector3_to_array(vertex.binormal)),
                    node_indices: [node as f32, 0.0, 0.0, 0.0],
                    node_weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
            indices.push(at);
        }
        let Some(vertex_base) = crate::models::render_models::push_vertices(
            preview,
            vertices.into_iter(),
            crate::models::render_models::Overflow::RefusesAppend,
        ) else {
            continue;
        };
        for index in &mut indices {
            *index = vertex_base.offset(*index);
        }
        if scale < 0.0 {
            indices
                .as_chunks_mut::<3>().0.iter_mut()
                .for_each(|triangle| triangle.swap(1, 2));
        }
        let index_start = preview.indices.len() as u32;
        preview.indices.extend_from_slice(&indices);
        instances_batch(
            preview,
            instance,
            part.material_index,
            index_start,
            indices.len() as u32,
        );
    }
    preview.instances.vertex_count = preview.vertices.len() - first_vertex;
}

fn instances_batch(
    preview: &mut LoadedRenderModel,
    instance: usize,
    material_index: u16,
    index_start: u32,
    index_count: u32,
) {
    preview
        .instances
        .batches
        .insert(preview.batches.len(), instance);
    preview.batches.push(RenderModelBatch {
        region_name: String::new(),
        permutation_name: String::new(),
        material_index,
        index_start,
        index_count,
        flat_color: None,
        layer: RenderModelLayer::Render,
        outline: Default::default(),
        sort_position: None,
    });
}

/// Append one render mesh without flattening every triangle into three unique
/// vertices. The GPU renderer consumes indexed `u32` geometry directly, so
/// retaining the source topology is both faithful and dramatically smaller for
/// dense Campaign Evolved Nanite previews.
fn append_render_mesh_to_model(
    preview: &mut LoadedRenderModel,
    mesh: &RenderMesh,
    region_name: &str,
    permutation_name: &str,
    rule: PartRule,
    sort: MeshSort,
) {
    let vertices = mesh.vertices.iter().map(|vertex| RenderModelVertex {
        position: point3_to_array(vertex.position),
        normal: vector3_to_array(vertex.normal),
        // Already decompressed: `derive_render_meshes` applies the mesh's
        // compression bounds, so these are real UVs rather than the packed
        // [0,1] the buffer stores for the UShort2N formats.
        texcoord: [vertex.texcoord.x, vertex.texcoord.y],
        tangent: vector3_to_array(vertex.tangent),
        binormal: vector3_to_array(vertex.binormal),
        // Global skeleton indices — blam-tags resolves the per-mesh
        // palettes, and rigid meshes arrive as a single full-weight
        // influence, so animation needs no rigid special case.
        node_indices: vertex.node_indices.map(|index| index as f32),
        node_weights: vertex.node_weights,
    });
    let first_vertex = preview.vertices.len();
    let Some(vertex_base) =
        crate::models::render_models::push_vertices(preview, vertices, crate::models::render_models::Overflow::DropsTriangle)
    else {
        return;
    };
    // Every mesh's raw colour red, saturated, beside its vertices: Halo 4's
    // position w (`rasterizer_vertex_write`; `h4_vertex_alpha`).
    let alpha = &mut preview.h4.vertex_alpha;
    alpha.resize(first_vertex, 1.0);
    alpha.extend(mesh.vertices.iter().map(|vertex| vertex.vert_color.i.clamp(0.0, 1.0)));
    // And each one's second UV: Halo 4's `TEXCOORD5` (`h4_vertex_extra`).
    let second = &mut preview.h4.texcoord1;
    second.resize(first_vertex, [0.0; 2]);
    second.extend(mesh.vertices.iter().map(|vertex| [vertex.texcoord1.x, vertex.texcoord1.y]));
    // A vertex-coloured mesh's colours, beside its vertices (`mesh has vertex
    // color`; Halo 3's sky meshes bake them, black included).
    if mesh.has_vertex_color {
        let colors = &mut preview.h3.vertex_colors;
        colors.resize(first_vertex, [0.0; 3]);
        colors.extend(mesh.vertices.iter().map(|vertex| [vertex.vert_color.i, vertex.vert_color.j, vertex.vert_color.k]));
    }

    for part in &mesh.parts {
        if !rule.draws(part, &preview.materials) {
            continue;
        }
        let source_indices = crate::models::render_models::part_indices(
            &mesh.indices,
            part.index_start as usize,
            part.index_count as usize,
        );
        let Ok(index_start) = u32::try_from(preview.indices.len()) else {
            continue;
        };
        for triangle in crate::models::render_models::valid_triangles(source_indices, mesh.vertices.len()) {
            if let [Some(a), Some(b), Some(c)] = triangle.map(|index| vertex_base.checked_offset(index)) {
                preview.indices.extend_from_slice(&[a, b, c]);
            }
        }
        let Ok(index_end) = u32::try_from(preview.indices.len()) else {
            continue;
        };
        let index_count = index_end - index_start;
        if index_count > 0 {
            let sort_position = sort.part(mesh, part);
            if mesh.has_vertex_color {
                preview.h3.vertex_color_batches.push(preview.batches.len());
            }
            if let Some(cull) = crate::models::models::DetailCull::of_part(&part.flags) {
                preview.detail_culls.insert(preview.batches.len(), cull);
            }
            if part.flags.transparent_should_output_depth_for_dof {
                preview.dof_depth_batches.insert(preview.batches.len());
            }
            preview.batches.push(RenderModelBatch {
                region_name: region_name.to_owned(),
                permutation_name: permutation_name.to_owned(),
                material_index: part.material_index,
                index_start,
                index_count,
                flat_color: None,
                layer: RenderModelLayer::Render,
                outline: Default::default(),
                sort_position,
            });
        }
    }
}

/// The preview's copy of the skeleton: parent-local bind pose plus the
/// inverse of the accumulated bind world transform, ready for skinning.
pub fn skeleton_nodes(
    nodes: &[Node],
) -> Vec<RenderModelPreviewNode> {
    let world = node_world_transforms(nodes);
    skeleton_nodes_from_world(nodes, &world)
}

/// Build the preview skeleton from the bind world transforms already
/// computed for these same nodes, in node order.
pub(crate) fn skeleton_nodes_from_world(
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


/// Halo CE's `gbxmodel` and a bare `render_model` opened on their own: they
/// ARE the render geometry, with no `.model` wrapper naming them, so the tag
/// itself loads. `game` is the kit's game, where known; `path` the tag's.
pub fn render_model_object(
    tag: &TagFile,
    path: &str,
    game: Option<GameId>,
    detail_level: Option<usize>,
) -> Result<crate::models::models::LoadedObject, String> {
    let model = render_model_geometry_at(tag, game, detail_level)?;
    if model.batches.is_empty() {
        return Err("This render tag has no previewable draw batches.".to_owned());
    }
    Ok(crate::models::models::LoadedObject::new(path.to_owned(), model, Vec::new()))
}

/// A `particle_model` opened on its own. It carries its geometry inline with
/// no wrapper, but it is not a render model: no regions, no permutations, no
/// materials, no nodes. Its objects are the entries of the JMI the artist
/// imported, so each becomes a region with its own toggle. `path` is the
/// tag's; its objects are named after its stem ([`tag_stem`]).
pub fn particle_model_object(tag: &TagFile, path: &str) -> Result<crate::models::models::LoadedObject, String> {
    let model = particle_model_geometry(tag, &tag_stem(path))?;
    if model.batches.is_empty() {
        return Err("This particle_model has no previewable geometry.".to_owned());
    }
    Ok(crate::models::models::LoadedObject::new(path.to_owned(), model, Vec::new()))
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

#[cfg(test)]
mod tests {
    use super::*;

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
        let mut preview = empty_preview();
        let at = |position| RenderModelVertex { position, ..Default::default() };
        let first = push_vertices(&mut preview, [at([1.0, 2.0, 3.0])].into_iter(), Overflow::RefusesAppend);
        assert_eq!(first.map(|base| base.offset(0)), Some(0));
        let second = push_vertices(&mut preview, [at([-1.0, 5.0, 0.0])].into_iter(), Overflow::DropsTriangle);
        assert_eq!(second.map(|base| base.offset(0)), Some(1));
        assert_eq!(preview.vertices.len(), 2);
        assert_eq!((preview.bounds_min, preview.bounds_max), ([-1.0, 2.0, 0.0], [1.0, 5.0, 3.0]));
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
}

/// Whether the game's colour passes draw `part`. Halo 3's
/// `part_is_renderable` (halo3.dll 0x18069EB90; Ares
/// `render/render_mesh.cpp:414-423`) refuses a lightmap-only part (the
/// invisible surfaces baked only to feed the lightmapper), and a part whose
/// render method is NONE or names no shader. It is the only part-type test on
/// the structure, object and instance paths, so the not-drawn and
/// shadow-only types still draw.
pub fn part_draws(
    part: &blam_tags::render_model::RenderMeshPart,
    materials: &[crate::models::models::RenderModelMaterial],
) -> bool {
    part.part_type != blam_tags::render_model::GeometryPartType::LightmapOnly
        && materials
            .get(usize::from(part.material_index))
            .is_some_and(|material| !material.shader_path.trim().is_empty())
}

/// The gen3 shaders' baked PRT coefficients, beside the model's vertices.
pub struct Gen3PrtStream;

impl VertexStream for Gen3PrtStream {
    fn kind(&self) -> VertexStreamKind {
        VertexStreamKind::Gen3Prt
    }

    fn present(&self, preview: &LoadedRenderModel) -> bool {
        preview.gen3.prt.is_some()
    }

    fn pad(&self, preview: &mut LoadedRenderModel, count: usize) {
        if let Some(prt) = preview.gen3.prt.as_mut() {
            prt.pad(count);
        }
    }

    /// An attached object's own coefficients where it has them for every
    /// vertex; else padding.
    fn append_attached(
        &self,
        preview: &mut LoadedRenderModel,
        attached: &LoadedRenderModel,
        count: usize,
    ) {
        if let Some(prt) = preview.gen3.prt.as_mut() {
            match attached
                .gen3
                .prt
                .as_ref()
                .filter(|own| own.vertices.len() == count)
            {
                Some(own) => prt.append(own),
                None => prt.pad(count),
            }
        }
    }
}

/// The streams the games' models carry beside their vertices, in the order
/// the slot uploads them.
pub fn vertex_streams() -> [&'static dyn VertexStream; 3] {
    [
        &crate::models::render_models_dx9::H2PrtStream,
        &Gen3PrtStream,
        &crate::models::render_models_dx9::DecoratorStream,
    ]
}

/// Whether `preview` carries the stream of `kind`.
pub fn has_vertex_stream(
    preview: &LoadedRenderModel,
    kind: VertexStreamKind,
) -> bool {
    vertex_streams()
        .iter()
        .any(|stream| stream.kind() == kind && stream.present(preview))
}

/// Keep every stream parallel to `count` added vertices that have none.
pub fn pad_vertex_streams(
    preview: &mut LoadedRenderModel,
    count: usize,
) {
    for stream in vertex_streams() {
        stream.pad(preview, count);
    }
}

#[cfg(test)]
mod geometry_tests {
    use blam_tags::RenderModel;
    use super::*;
    use blam_tags::math::{RealPoint2d, RealPoint3d, RealVector3d};
    use blam_tags::render_model::RenderMesh;
    use blam_tags::render_model::{GeometryPartType, RenderMeshPart, RenderVertex};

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

        // Before sharing, construction derived these two inputs separately.
        let world = node_world_transforms(&model.nodes);
        let skeleton = skeleton_nodes(&model.nodes);
        let preview = render_model_to_loaded(&model, &[], PartRule::Every, &PartSort::Authored);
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
        let mut preview = empty_preview();

        append_render_mesh_to_model(&mut preview, &mesh, "body", "default", PartRule::Every, MeshSort::Authored);

        assert_eq!(preview.vertices.len(), 4);
        assert_eq!(preview.indices, vec![0, 1, 2, 0, 2, 3]);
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

    /// WP16a-S2-04: Halo 3 sorts a transparent part by its positioning point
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
            let mut preview = empty_preview();
            append_render_mesh_to_model(&mut preview, mesh, "body", "default", PartRule::Every, sort);
            preview.batches.iter().map(|batch| batch.sort_position).collect::<Vec<_>>()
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
        let mesh = || RenderMesh::new(Vec::new(), Vec::new(), Vec::new(), Some(3));
        for game in ["halo3_mcc", "halo3odst_mcc", "haloreach_mcc", "halo4_mcc", "halo2amp_mcc"] {
            let schema = blam_tags::test_kits::definition(&format!("{game}/render_model.json"));
            let mut tag = TagFile::new(schema).unwrap();
            assert_eq!(PartSort::of_tag(&tag, &[mesh()]), PartSort::Region(vec![3]), "{game}: its rigid node");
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
                PartSort::of_tag(&tag, &[mesh(), mesh()]),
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
        let meshes = [Some(3), Some(3), None].map(|rigid| RenderMesh::new(Vec::new(), Vec::new(), Vec::new(), rigid));
        assert_eq!(PartSort::of_sections(&tag, &meshes), PartSort::Node(vec![3, 3, 0]));
        tag.root_mut().field_mut("flags").unwrap().flag_mut("force node maps").unwrap().set(true).unwrap();
        assert_eq!(PartSort::of_sections(&tag, &meshes), PartSort::Node(vec![7, 0, 0]));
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
    fn halo_3_parts_the_colour_passes_skip_are_not_drawn() {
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
        assert!(!part_draws(&part(GeometryPartType::OpaqueShadowCasting, 1), &materials));
        assert!(!part_draws(&part(GeometryPartType::OpaqueShadowCasting, 2), &materials));
        assert!(part_draws(&part(GeometryPartType::OpaqueNotDrawn, 0), &materials));
        assert!(part_draws(&part(GeometryPartType::OpaqueShadowOnly, 0), &materials));
        assert!(part_draws(&part(GeometryPartType::Transparent, 0), &materials));
        // Only the Halo 3 family goes by it.
        let lightmap = part(GeometryPartType::LightmapOnly, 0);
        assert!(!PartRule::of(blam_tags::game::Game::Halo3).draws(&lightmap, &materials));
        assert!(PartRule::of(blam_tags::game::Game::Halo2).draws(&lightmap, &materials));
        assert!(PartRule::of(blam_tags::game::Game::Halo1).draws(&lightmap, &materials));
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
            crate::models::render_models::mesh_order(&model, 3),
            [(0, 0, 0), (2, 0, 1), (2, 0, 2)]
        );
    }
}
