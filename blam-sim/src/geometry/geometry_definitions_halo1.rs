//! Halo CE's drawn meshes: the vertex blobs of a structure BSP and the
//! geometries of a `gbxmodel`, as [`MeshReader`]s. No Ares counterpart.
//!
//! A structure material's `uncompressed vertices` is `count0 × 56` bytes of
//! rendered vertices (position, normal, binormal, tangent: float3 each;
//! texcoord float2) followed by `count1 × 20` bytes of lightmap vertices
//! (incident radiosity float3, lightmap texcoord float2). The game accepts
//! exactly `count0×56 + count0×20` or `count0×56` (MCC
//! `structure_bsp_material_postprocess_vertex_buffers` `0x8905B0`, error
//! "postprocess: structure vertices are %ld bytes but should be %ld or %ld
//! bytes"). The blob keeps little-endian floats inside the otherwise
//! big-endian tag (1-ce §2.2). The compressed blob is not drawn from by MCC.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, OnceLock};

use blam_tags::geometry::strip_to_list;
use blam_tags::math::RealPlane3d;
use blam_tags::math::real_math::{checked_unit_or_unchanged, length, plus};
use blam_tags::render_geometry::{
    GeometryMeshFlags, LevelVertexLayout, MeshFault, MeshLighting, MeshPlan, MeshReader, MeshWriter, TexcoordRounding, VertexIn, VertexStream,
};
use blam_tags::render_model::{CePartLinks, GeometryPartType, MeshPartFlags, MeshVertexType, RenderMeshPart, SortingPosition};
use blam_tags::{Reads, TagStruct, Want};

use crate::geometry::render_geometry::Rows;
use crate::structures::structures_halo1::{Halo1ClusterMesh, Halo1Walk};

// --------------------------------------------------------------- structure BSP

/// Bytes a rendered vertex.
const RENDERED_VERTEX_SIZE: usize = 56;
/// Bytes a lightmap vertex.
const LIGHTMAP_VERTEX_SIZE: usize = 20;

/// How a material's blob is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlobLayout {
    /// Rendered and lightmap vertices.
    WithLightmap,
    /// Rendered vertices only.
    RenderedOnly,
    /// A size the game refuses at postprocess.
    Refused,
}

/// The layout the game's postprocess accepts for `count` vertices and a
/// blob of `len` bytes.
fn blob_layout(count: usize, len: usize) -> BlobLayout {
    let sized = |vertex: usize| count.checked_mul(vertex) == Some(len);
    if sized(RENDERED_VERTEX_SIZE + LIGHTMAP_VERTEX_SIZE) {
        BlobLayout::WithLightmap
    } else if sized(RENDERED_VERTEX_SIZE) {
        BlobLayout::RenderedOnly
    } else {
        BlobLayout::Refused
    }
}

/// The vertices of one structure material.
pub(crate) struct Halo1Vertices<'a> {
    blob: &'a [u8],
    /// The count the material's vertex buffer states.
    count: usize,
    layout: BlobLayout,
}

impl<'a> Halo1Vertices<'a> {
    pub(crate) fn new(count: usize, blob: &'a [u8]) -> Self {
        Self { blob, count, layout: blob_layout(count, blob.len()) }
    }

    /// How many vertices are there to read, whatever the count states.
    pub(crate) fn len(&self) -> usize {
        self.count.min(self.blob.len() / RENDERED_VERTEX_SIZE)
    }

    pub(crate) fn is_refused(&self) -> bool {
        self.layout == BlobLayout::Refused
    }

    pub(crate) fn has_lightmap(&self) -> bool {
        self.layout == BlobLayout::WithLightmap
    }

    fn reals<const N: usize>(&self, at: usize) -> [f32; N] {
        std::array::from_fn(|k| {
            let bytes = self.blob.get(at + 4 * k..).and_then(|rest| rest.first_chunk());
            bytes.map_or(0.0, |bytes| f32::from_le_bytes(*bytes))
        })
    }

    /// Vertex `v`. The texcoord is as stored (V down, as the game samples it).
    /// [`VertexIn::color`] is the lightmap vertex's incident radiosity vector,
    /// not unit length (its squared length is the "radiosity accuracy", 1-ce
    /// §3.3); zero with no lightmap stream.
    pub(crate) fn vertex(&self, v: usize) -> VertexIn {
        let at = v * RENDERED_VERTEX_SIZE;
        let mut out = VertexIn {
            position: self.reals(at),
            normal: self.reals(at + 12),
            binormal: self.reals(at + 24),
            tangent: self.reals(at + 36),
            texcoord: self.reals(at + 48),
            ..VertexIn::default()
        };
        if self.has_lightmap() {
            let at = self.count * RENDERED_VERTEX_SIZE + v * LIGHTMAP_VERTEX_SIZE;
            out.color = self.reals(at);
            out.lightmap_texcoord = self.reals(at + 12);
        }
        out
    }
}

/// The meshes of a structure BSP, one a cluster.
pub(crate) struct StructureMeshes<'a, 'tag> {
    pub(crate) walk: &'a Halo1Walk<'tag>,
    pub(crate) meshes: &'a [Halo1ClusterMesh],
}

impl MeshReader for StructureMeshes<'_, '_> {
    fn mesh_count(&self) -> usize {
        self.meshes.len()
    }

    fn plan(&self, mesh: usize) -> Option<MeshPlan> {
        let mesh = self.meshes.get(mesh).filter(|mesh| !mesh.indices.is_empty())?;
        Some(MeshPlan {
            vertex_type: MeshVertexType::World,
            layout: LevelVertexLayout::Halo1Structure,
            texcoord: TexcoordRounding::None,
            lighting: MeshLighting::Probe,
            flags: GeometryMeshFlags::default(),
            rigid_node: None,
            vertices: mesh.vertices.len() as u32,
            streams: vec![VertexStream::LightmapUv],
            parts: mesh.parts.clone(),
            subparts: Vec::new(),
            subpart_lights: Vec::new(),
            node_maps: Vec::new(),
        })
    }

    fn write(&self, mesh: usize, out: &mut MeshWriter<'_>) -> Result<(), MeshFault> {
        let Some(mesh) = self.meshes.get(mesh) else { return Ok(()) };
        for (place, &(material, vertex)) in mesh.vertices.iter().enumerate() {
            if let Some(vertices) = self.walk.vertices(material) {
                out.vertex(place as u32, &vertices.vertex(usize::from(vertex)));
            }
        }
        out.indices(mesh.indices.clone());
        Ok(())
    }
}

// ------------------------------------------------------------------- gbxmodel

/// A vertex of `uncompressed vertices`, 68 bytes in the game's own buffer.
struct ModelVertexFields;

impl ModelVertexFields {
    const POSITION: usize = 0;
    const NORMAL: usize = 1;
    const BINORMAL: usize = 2;
    const TANGENT: usize = 3;
    const TEXCOORD: usize = 4;
    const NODES: [usize; 2] = [5, 6];
    const WEIGHTS: [usize; 2] = [7, 8];
}

impl Reads for ModelVertexFields {
    const FIELDS: &'static [Want] = &[
        Want::new("position"),
        Want::new("normal"),
        Want::new("binormal"),
        Want::new("tangent"),
        Want::new("texture coords"),
        Want::new("node0 index"),
        Want::new("node1 index"),
        Want::new("node0 weight"),
        Want::new("node1 weight"),
    ];
}

type ModelVertices<'a> = Rows<'a, 9>;

struct TriangleFields;

impl Reads for TriangleFields {
    const FIELDS: &'static [Want] = &[Want::new("vertex0 index"), Want::new("vertex1 index"), Want::new("vertex2 index")];
}

/// One of a model's `geometries`: a level of detail of some permutations.
struct ModelGeometry<'a> {
    element: TagStruct<'a>,
    /// By part, its own vertices. They stand one after the other in the mesh.
    vertices: Vec<ModelVertices<'a>>,
    /// Indices and parts, for the geometries that are drawn.
    drawn: OnceLock<DrawnGeometry>,
}

#[derive(Default)]
struct DrawnGeometry {
    indices: Vec<u32>,
    parts: Vec<RenderMeshPart>,
    node_maps: Vec<Arc<[u16]>>,
}

/// The meshes of a `gbxmodel`, one for each of its `geometries`.
struct ModelMeshes<'a> {
    geometries: Vec<ModelGeometry<'a>>,
    /// `base map u-scale`, `v-scale`, which the engine multiplies into every
    /// texcoord; 0 stands for 1.
    uv_scale: [f32; 2],
    /// The parts' vertices name entries of the part's own node table.
    has_local_nodes: bool,
    /// By geometry, over the vertices of its parts, the normals after
    /// [`blend_shared_normals`]. `None`: as stored.
    normals: Option<Vec<Vec<[f32; 3]>>>,
}

/// The meshes of the `gbxmodel` (or `model`) at `root`, by geometry.
pub(crate) fn model_mesh_reader_halo1<'a>(root: &TagStruct<'a>) -> Box<dyn MeshReader + 'a> {
    let geometries: Vec<ModelGeometry<'a>> = root
        .elements("geometries")
        .into_iter()
        .map(|element| ModelGeometry {
            vertices: element.elements("parts").iter().map(|part| Rows::of::<ModelVertexFields>(part, "uncompressed vertices")).collect(),
            element,
            drawn: OnceLock::new(),
        })
        .collect();
    let scale = |name: &str| Some(root.real(name)).filter(|&scale| scale > 0.0).unwrap_or(1.0);
    let flag = |name: &str| root.has_flag("flags", name);
    let normals = flag("blend shared normals").then(|| blended_normals(root, &geometries));
    Box::new(ModelMeshes {
        uv_scale: [scale("base map u-scale"), scale("base map v-scale")],
        has_local_nodes: flag("parts have local nodes"),
        normals,
        geometries,
    })
}

/// The normals of `geometries` after the game's load step.
fn blended_normals(root: &TagStruct<'_>, geometries: &[ModelGeometry<'_>]) -> Vec<Vec<[f32; 3]>> {
    let all = |field: usize| -> Vec<Vec<[f32; 3]>> {
        let of = |rows: &ModelVertices<'_>| (0..rows.len()).map(|row| rows.reals(field, row)).collect::<Vec<[f32; 3]>>();
        geometries.iter().map(|geometry| geometry.vertices.iter().flat_map(of).collect()).collect()
    };
    let mut normals = all(ModelVertexFields::NORMAL);
    let regions: Vec<Vec<[Option<usize>; 5]>> = root
        .elements("regions")
        .iter()
        .map(|region| {
            region
                .elements("permutations")
                .iter()
                .map(|permutation| ["super low", "low", "medium", "high", "super high"].map(|level| permutation.index(level)))
                .collect()
        })
        .collect();
    blend_shared_normals(&all(ModelVertexFields::POSITION), &mut normals, &regions);
    normals
}

/// The load step `blend shared normals` (Halo CE `0x59FA60`): vertices that
/// meet at one place share a normal, over the seams between parts, regions
/// and permutations. A place is as wide as a thousandth of the model along
/// each axis.
///
/// By level of detail, coarsest first, and within one by region, permutation,
/// part and vertex, each vertex gathers those from itself onward that lie at
/// its place. Their normals are summed by region and each region's sum counts
/// alike; the result replaces the normal of every one of them at once, so
/// that a later vertex sums what an earlier one left. A geometry that several
/// permutations name counts once for each.
///
/// `positions`, `normals`: by geometry. `regions`: by region and permutation,
/// the geometry of each level.
fn blend_shared_normals(positions: &[Vec<[f32; 3]>], normals: &mut [Vec<[f32; 3]>], regions: &[Vec<[Option<usize>; 5]>]) {
    const PLACE: f32 = 0.001;
    const SHORTEST: f32 = 1e-4;
    let (mut low, mut high) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for position in positions.iter().flatten() {
        for axis in 0..3 {
            low[axis] = low[axis].min(position[axis]);
            high[axis] = high[axis].max(position[axis]);
        }
    }
    let reach: [f32; 3] = std::array::from_fn(|axis| PLACE * (high[axis] - low[axis]));
    // Cells wider than the reach, so that a place never spans more than the
    // neighbors of its own cell.
    let cell = |position: &[f32; 3]| -> [i64; 3] {
        std::array::from_fn(|axis| (f64::from(position[axis]) / (f64::from(reach[axis]) * 1.5).max(1e-9)).floor() as i64)
    };
    for level in 0..5 {
        // (region, geometry, vertex), in the order of the game's loops.
        let mut entries: Vec<(usize, usize, usize)> = Vec::new();
        for (region, permutations) in regions.iter().enumerate() {
            for geometry in permutations.iter().filter_map(|levels| levels[level]) {
                let vertices = positions.get(geometry).map_or(0, Vec::len);
                entries.extend((0..vertices).map(|vertex| (region, geometry, vertex)));
            }
        }
        let mut cells: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
        for (entry, &(_, geometry, vertex)) in entries.iter().enumerate() {
            cells.entry(cell(&positions[geometry][vertex])).or_default().push(entry);
        }
        let mut hits = Vec::new();
        for (entry, &(_, geometry, vertex)) in entries.iter().enumerate() {
            let place = positions[geometry][vertex];
            let [x, y, z] = cell(&place);
            hits.clear();
            for near in 0..27 {
                let [dx, dy, dz] = [near % 3 - 1, near / 3 % 3 - 1, near / 9 - 1];
                let Some(others) = cells.get(&[x.saturating_add(dx), y.saturating_add(dy), z.saturating_add(dz)]) else { continue };
                hits.extend(others.iter().copied().filter(|&other| {
                    let (_, geometry, vertex) = entries[other];
                    let at = positions[geometry][vertex];
                    other >= entry && (0..3).all(|axis| (at[axis] - place[axis]).abs() <= reach[axis])
                }));
            }
            // The cells give them out of order.
            hits.sort_unstable();
            let mut sums: BTreeMap<usize, [f32; 3]> = BTreeMap::new();
            for &hit in &hits {
                let (region, geometry, vertex) = entries[hit];
                let sum = sums.entry(region).or_default();
                *sum = plus(*sum, normals[geometry][vertex]);
            }
            // A region whose normals cancel out counts with what is left.
            let total = sums.into_values().map(checked_unit_or_unchanged).fold([0.0; 3], plus);
            let long = length(total);
            if long > SHORTEST {
                let normal = total.map(|axis| axis / long);
                for &hit in &hits {
                    let (_, geometry, vertex) = entries[hit];
                    normals[geometry][vertex] = normal;
                }
            }
        }
    }
}

/// A part's transparent sort position, as tool's model postprocess bakes it
/// (MCC `haloce_mcc_tool` 0x4A10C0); tags on disk leave the nodes zero. The
/// part's own `centroid`, carried by the two nodes its vertices weigh most by
/// their stored `node0`/`node1` indices, the weights shared out between them.
/// `render_model_parts` sorts by the centroid under the primary node alone.
fn part_sort_position(part: &TagStruct<'_>, vertices: &ModelVertices<'_>) -> SortingPosition {
    const MOST_NODES: usize = 64;
    let mut totals = [0.0f32; MOST_NODES];
    for row in 0..vertices.len() {
        for (node, weight) in ModelVertexFields::NODES.into_iter().zip(ModelVertexFields::WEIGHTS) {
            let node = usize::try_from(vertices.int_or(node, row, -1)).ok();
            if let Some(total) = node.and_then(|node| totals.get_mut(node)) {
                *total += vertices.real(weight, row);
            }
        }
    }
    let (mut primary, mut secondary) = ((0, 0.0f32), (0, 0.0f32));
    for (node, total) in totals.into_iter().enumerate() {
        if total > primary.1 {
            secondary = primary;
            primary = (node, total);
        } else if total > secondary.1 {
            secondary = (node, total);
        }
    }
    let sum = primary.1 + secondary.1;
    let weights = if primary.1 == 0.0 { [1.0, 0.0, 0.0] } else { [primary.1 / sum, secondary.1 / sum, 0.0] };
    SortingPosition {
        plane: RealPlane3d::default(),
        position: part.read_point3d("centroid"),
        radius: 0.0,
        node_indices: [primary.0 as u8, secondary.0 as u8, 0, 0],
        node_weights: weights,
    }
}

/// The first `num_nodes` entries of a part's `local_node_table`, each a node
/// of the model: the engine uploads matrix `table[i]` to skinning slot `i`
/// (`rasterizer_model_setupnodeparts`, CE Anniversary X360).
fn part_local_nodes(part: &TagStruct<'_>) -> Arc<[u16]> {
    let count = usize::try_from(part.int("num_nodes")).unwrap_or(0);
    part.elements("local_node_table").iter().take(count).map(|entry| entry.int("node index") as u16).collect()
}

impl ModelMeshes<'_> {
    fn geometry(&self, mesh: usize) -> Option<(&ModelGeometry<'_>, &DrawnGeometry)> {
        let geometry = self.geometries.get(mesh)?;
        Some((geometry, geometry.drawn.get_or_init(|| self.read(geometry))))
    }

    fn read(&self, geometry: &ModelGeometry<'_>) -> DrawnGeometry {
        let mut out = DrawnGeometry::default();
        let mut first = 0;
        for (part, vertices) in geometry.element.elements("parts").iter().zip(&geometry.vertices) {
            // Every row's three indices, one after the other, are one strip;
            // -1 starts it anew.
            let rows = Rows::<3>::of::<TriangleFields>(part, "triangles");
            let strip: Vec<u16> = (0..rows.len()).flat_map(|row| [0, 1, 2].map(|corner| rows.int_or(corner, row, -1) as u16)).collect();
            let index_start = out.indices.len() as u32;
            for (a, b, c) in strip_to_list(&strip) {
                if [a, b, c].iter().any(|&vertex| usize::from(vertex) >= vertices.len()) {
                    continue;
                }
                // The stored triangles wind against their normals.
                out.indices.extend([a, c, b].map(|vertex| first + u32::from(vertex)));
            }
            out.parts.push(RenderMeshPart {
                material_index: part.index("shader index").unwrap_or(0) as u16,
                index_start,
                index_count: out.indices.len() as u32 - index_start,
                part_type: GeometryPartType::OpaqueNonShadowing,
                sort_position: Some(part_sort_position(part, vertices)),
                flags: MeshPartFlags { ce_links: CePartLinks::read(part), ..MeshPartFlags::default() },
            });
            out.node_maps.push(if self.has_local_nodes { part_local_nodes(part) } else { Arc::default() });
            first += vertices.len() as u32;
        }
        out
    }

    /// Vertex `row` of a part whose vertices name `nodes`. The two weights
    /// are the stored ones, not made to sum to 1; an index of -1 (or past the
    /// part's table) is node 0 without weight.
    fn vertex(&self, vertices: &ModelVertices<'_>, row: usize, nodes: &[u16]) -> VertexIn {
        type Fields = ModelVertexFields;
        let texcoord: [f32; 2] = vertices.reals(Fields::TEXCOORD, row);
        let mut out = VertexIn {
            position: vertices.reals(Fields::POSITION, row),
            normal: vertices.reals(Fields::NORMAL, row),
            binormal: vertices.reals(Fields::BINORMAL, row),
            tangent: vertices.reals(Fields::TANGENT, row),
            texcoord: [texcoord[0] * self.uv_scale[0], texcoord[1] * self.uv_scale[1]],
            ..VertexIn::default()
        };
        for slot in 0..2 {
            let node = u8::try_from(vertices.int_or(Fields::NODES[slot], row, -1)).ok();
            if let Some(node) = node.filter(|&node| !self.has_local_nodes || usize::from(node) < nodes.len()) {
                out.nodes[slot] = node;
                out.weights[slot] = vertices.real(Fields::WEIGHTS[slot], row);
            }
        }
        out
    }
}

impl MeshReader for ModelMeshes<'_> {
    fn mesh_count(&self) -> usize {
        self.geometries.len()
    }

    fn plan(&self, mesh: usize) -> Option<MeshPlan> {
        let (geometry, drawn) = self.geometry(mesh).filter(|(_, drawn)| !drawn.indices.is_empty())?;
        Some(MeshPlan {
            vertex_type: MeshVertexType::Skinned,
            layout: LevelVertexLayout::Skinned,
            texcoord: TexcoordRounding::None,
            lighting: MeshLighting::Probe,
            flags: GeometryMeshFlags::default(),
            rigid_node: None,
            vertices: geometry.vertices.iter().map(|rows| rows.len() as u32).sum(),
            streams: Vec::new(),
            parts: drawn.parts.clone(),
            subparts: Vec::new(),
            subpart_lights: Vec::new(),
            node_maps: drawn.node_maps.clone(),
        })
    }

    fn write(&self, mesh: usize, out: &mut MeshWriter<'_>) -> Result<(), MeshFault> {
        let Some((geometry, drawn)) = self.geometry(mesh) else { return Ok(()) };
        let normals = self.normals.as_ref().and_then(|normals| normals.get(mesh));
        let mut place = 0;
        for (vertices, nodes) in geometry.vertices.iter().zip(&drawn.node_maps) {
            for row in 0..vertices.len() {
                let mut vertex = self.vertex(vertices, row, nodes);
                if let Some(normal) = normals.and_then(|normals| normals.get(place)) {
                    vertex.normal = *normal;
                }
                out.vertex(place as u32, &vertex);
                place += 1;
            }
        }
        out.indices(drawn.indices.clone());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_follow_the_postprocess_rule() {
        assert_eq!(blob_layout(10, 760), BlobLayout::WithLightmap);
        assert_eq!(blob_layout(10, 560), BlobLayout::RenderedOnly);
        // The disagreeing case: any other size is refused.
        assert_eq!(blob_layout(10, 561), BlobLayout::Refused);
    }

    #[test]
    fn a_vertex_reads_little_endian() {
        let mut blob = vec![0u8; 76];
        blob[0..4].copy_from_slice(&86.204f32.to_le_bytes());
        blob[56 + 12..56 + 16].copy_from_slice(&0.811f32.to_le_bytes());
        let v = Halo1Vertices::new(1, &blob).vertex(0);
        assert_eq!(v.position[0], 86.204);
        assert_eq!(v.lightmap_texcoord[0], 0.811);
        let v = Halo1Vertices::new(1, &blob[..56]).vertex(0);
        assert_eq!(v.position[0], 86.204);
        assert_eq!(v.lightmap_texcoord[0], 0.0);
    }

    /// Two vertices at one place in two geometries end with one normal, a
    /// third away from them keeps its own.
    #[test]
    fn vertices_at_one_place_share_a_normal() {
        let positions = [vec![[0.0; 3], [1.0, 0.0, 0.0]], vec![[0.0005, 0.0, 0.0]]];
        let stored = || vec![vec![[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], vec![[0.0, 1.0, 0.0]]];
        let regions = [vec![[None, None, None, None, Some(0)]], vec![[None, None, None, None, Some(1)]]];
        let mut normals = stored();
        blend_shared_normals(&positions, &mut normals, &regions);
        let half = std::f32::consts::FRAC_1_SQRT_2;
        for normal in [normals[0][0], normals[1][0]] {
            assert!((normal[0] - half).abs() < 1e-6 && (normal[1] - half).abs() < 1e-6, "{normal:?}");
        }
        assert_eq!(normals[0][1], [0.0, 0.0, 1.0]);
        // The control: geometries that never show together stay apart.
        let apart = [vec![[None, None, None, Some(0), None]], vec![[None, None, None, None, Some(1)]]];
        let mut normals = stored();
        blend_shared_normals(&positions, &mut normals, &apart);
        assert_eq!(normals, stored());
    }

    /// With the Halo CE kit: each part of the cyborg's gbxmodel sorts from its
    /// `centroid` on the node its vertices weigh most, as tool's postprocess
    /// weighs it (MCC `haloce_mcc_tool` `0x4A10C0`): every `uncompressed
    /// vertices` row once, by its raw `node0`/`node1 index`, a tie to the
    /// lower node. Tags on disk say node 0; some part rides a node past it.
    #[test]
    fn a_halo_ce_part_sorts_from_its_centroid_on_its_heaviest_node() {
        use blam_tags::game::GameId;
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::HaloCe) else { return };
        let tags = kit.tags();
        let model = tags.tag((b"mod2", r"characters\cyborg\cyborg")).unwrap_or_else(|error| panic!("the cyborg's gbxmodel: {error}"));
        let root = model.root();
        let (mut parts, mut off_the_root) = (0, 0);
        for geometry in root.elements("geometries") {
            for part in geometry.elements("parts") {
                let mut totals = [0.0f32; 64];
                for vertex in part.elements("uncompressed vertices") {
                    for (index, weight) in [("node0 index", "node0 weight"), ("node1 index", "node1 weight")] {
                        let node = vertex.read_int_any(index).and_then(|node| usize::try_from(node).ok());
                        if let Some(total) = node.and_then(|node| totals.get_mut(node)) {
                            *total += vertex.read_real(weight).unwrap_or(0.0);
                        }
                    }
                }
                let heaviest = (0..totals.len()).fold(0, |best, node| if totals[node] > totals[best] { node } else { best });
                let rows = Rows::of::<ModelVertexFields>(&part, "uncompressed vertices");
                let sort = part_sort_position(&part, &rows);
                assert_eq!(sort.position, part.read_point3d("centroid"), "a part sorts from its centroid");
                assert_eq!(usize::from(sort.node_indices[0]), heaviest, "part {parts}: its heaviest node by stored index");
                parts += 1;
                off_the_root += usize::from(heaviest != 0);
            }
        }
        assert!(parts > 0, "the cyborg has parts");
        assert!(off_the_root > 0, "some part rides a node past the root");
    }
}
