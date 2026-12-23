//! [`RenderGeometry`]: the drawn meshes of one tag, packed once and shared by
//! everything that draws, samples or picks them.
//!
//! The bytes are the GPU's ([`GeometryBuffer`]); [`RenderMeshView`] reads
//! them back for the CPU, so there is no second copy of a mesh. What differs
//! by placement (vertex light, baked transfer, lightmap coordinates) is a
//! [`VertexStream`] beside the vertices and never a copy of them.

use std::collections::BTreeSet;
use std::sync::{Arc, OnceLock};

use super::buffer::{GeometryBuffer, IndexRange, VertexRange};
use super::triangle_tree::TriangleTree;
use super::vertex_layout::{
    LevelVertexLayout, VertexElement, VertexFormat, VertexPlaces, VertexStream, cross, unpack, unpack_at,
};
use crate::render_model::{MeshVertexType, RenderMeshPart, RenderMeshSubpart};

/// The drawn meshes of one tag, numbered as in the tag: `mode`, `mod2`,
/// `sbsp`, `Lbsp`, `pmdf`. Meshes nobody asked for are there with `pieces`
/// empty.
///
/// Vertices are pages of at most 64 MiB, a mesh is never split over two;
/// index values are relative to their piece.
#[derive(Clone, Debug)]
pub struct RenderGeometry {
    pub meshes: Box<[GeometryMesh]>,
}

impl RenderGeometry {
    pub fn mesh(&self, index: usize) -> Option<&GeometryMesh> {
        self.meshes.get(index)
    }

    /// Heap bytes. A buffer that several meshes share counts once.
    pub fn heap_bytes(&self) -> usize {
        let mut counted = BTreeSet::new();
        let mut buffer = |buffer: &GeometryBuffer| if counted.insert(buffer.id()) { buffer.bytes().len() } else { 0 };
        let mut bytes = size_of_val(&*self.meshes);
        for mesh in self.meshes.iter() {
            bytes += size_of_val(&*mesh.pieces);
            for piece in mesh.pieces.iter() {
                bytes += buffer(&piece.vertices.buffer) + buffer(&piece.indices.buffer);
                bytes += piece.streams.iter().map(|(_, range)| buffer(&range.buffer)).sum::<usize>();
                bytes += size_of_val(&*piece.parts)
                    + size_of_val(&*piece.part_numbers)
                    + size_of_val(&*piece.subparts)
                    + size_of_val(&*piece.subpart_lights)
                    + size_of_val(&*piece.nodes)
                    + size_of_val(&*piece.streams);
                bytes += piece.exact.as_deref().map_or(0, ExactValues::heap_bytes);
                bytes += piece.source_vertices.as_ref().map_or(0, |source| size_of_val(&*source.indices));
                bytes += piece.tree.get().map_or(0, TriangleTree::heap_bytes);
            }
        }
        bytes
    }
}

/// One mesh of the tag.
#[derive(Clone, Debug)]
pub struct GeometryMesh {
    pub vertex_type: MeshVertexType,
    /// Worked out as the games' load step does (H3 0x1406B4C90, ODST
    /// 0x140740480, Reach 0x140809EA0, H4 0x1409685E0, H2A 0x140966D90). The
    /// stored `lighting policy` is never read.
    pub lighting: MeshLighting,
    pub flags: GeometryMeshFlags,
    /// Every vertex follows this node; the stored indices are ignored.
    pub rigid_node: Option<i16>,
    /// `[min, max]` over all pieces in mesh space; min > max when empty.
    pub bounds: [[f32; 3]; 2],
    /// One, but for a model mesh whose parts use more than
    /// `GeometryParams::node_slots` nodes: then one for each group of parts,
    /// in part order.
    pub pieces: Box<[GeometryPiece]>,
}

/// How the game lights a mesh that has no lightmap of its own.
///
/// `VertexColor`: `mesh has vertex color`. `Prt`: a PRT stream of this kind.
/// H3, ODST take all three kinds; Reach, H4, H2A `Ambient` only; else
/// `Probe`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MeshLighting {
    Probe,
    VertexColor,
    Prt(Transfer),
}

/// Order of the baked transfer: 1, 4 or 9 terms a vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Transfer {
    Ambient,
    Linear,
    Quadratic,
}

/// The mesh flags the renderers ask for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GeometryMeshFlags {
    pub region_sort: bool,
    pub vertex_color: bool,
    pub per_instance_lighting: bool,
    pub no_lightmap: bool,
}

/// What one set of buffers draws.
#[derive(Clone, Debug)]
pub struct GeometryPiece {
    pub layout: LevelVertexLayout,
    pub vertices: VertexRange,
    pub vertex_count: u32,
    /// Triangle list in the tag's order, strips unrolled. Never reordered:
    /// surface maps count on it.
    pub indices: IndexRange,
    /// `index_start` is relative to `indices`.
    pub parts: Box<[RenderMeshPart]>,
    /// `parts[i]`'s number in the tag's part block.
    pub part_numbers: Box<[u16]>,
    /// `part_index` counts in `parts`.
    pub subparts: Box<[RenderMeshSubpart]>,
    /// Reach: `analytical light index` by subpart, including the BSP or sky
    /// bits. Other games leave this empty.
    pub subpart_lights: Box<[i32]>,
    /// Slot -> node of the model. Empty for level meshes. With
    /// `GeometryParams::unweighted_slot` the last slot is `u16::MAX`:
    /// identity.
    pub nodes: Arc<[u16]>,
    /// In the order the layout's shaders name them; a level mesh's own
    /// lightmap coordinates are here too.
    pub streams: Box<[(VertexStream, VertexRange)]>,
    /// Original Halo 4 render-model vertices, for mesh-local PCA shapes.
    pub source_vertices: Option<SourceVertices>,
    /// Level meshes of Reach, H4, H2A; `None`: the bytes are the tag's
    /// values.
    pub(crate) exact: Option<Arc<ExactValues>>,
    /// Made at the first [`RenderMeshView::ray`] or
    /// [`RenderMeshView::triangles_in`]; clones share it.
    pub(crate) tree: Arc<OnceLock<TriangleTree>>,
}

/// Maps a piece back to the vertices before bone-palette splitting.
#[derive(Clone, Debug)]
pub struct SourceVertices {
    pub count: u32,
    /// Empty when this piece retains the source order.
    pub indices: Arc<[u32]>,
}

impl SourceVertices {
    pub fn original(&self, vertex: usize) -> Option<usize> {
        let index = if self.indices.is_empty() {
            vertex
        } else {
            *self.indices.get(vertex)? as usize
        };
        (index < self.count as usize).then_some(index)
    }
}

impl GeometryPiece {
    pub fn view(&self) -> RenderMeshView<'_> {
        RenderMeshView { piece: self }
    }

    pub fn stream(&self, stream: VertexStream) -> Option<&VertexRange> {
        self.streams.iter().find(|(kind, _)| *kind == stream).map(|(_, range)| range)
    }
}

/// The tag's values where packing rounds them: light samples read these. One
/// entry a vertex; a list is empty when the layout keeps that value as it is
/// (H4, H2A: only `texcoord` is filled).
#[derive(Debug, Default, PartialEq)]
pub(crate) struct ExactValues {
    pub texcoord: Vec<[f32; 2]>,
    pub lightmap_texcoord: Vec<[f32; 2]>,
    pub normal: Vec<[f32; 3]>,
    pub tangent: Vec<[f32; 3]>,
}

impl ExactValues {
    fn heap_bytes(&self) -> usize {
        size_of_val(&*self.texcoord)
            + size_of_val(&*self.lightmap_texcoord)
            + size_of_val(&*self.normal)
            + size_of_val(&*self.tangent)
    }
}

/// CPU reading of packed vertices. Values are the tag's after the game's
/// load: repaired where the game repairs them, `texcoord` not rounded. Out of
/// range: zeros.
#[derive(Clone, Copy)]
pub struct RenderMeshView<'a> {
    pub piece: &'a GeometryPiece,
}

impl<'a> RenderMeshView<'a> {
    pub fn vertex_count(self) -> u32 {
        self.piece.vertex_count
    }

    pub fn position(self, vertex: u32) -> [f32; 3] {
        first(unpack(VertexFormat::Float32x3, self.bytes(vertex)))
    }

    pub fn normal(self, vertex: u32) -> [f32; 3] {
        match self.exact().and_then(|exact| exact.normal.get(vertex as usize)) {
            Some(normal) => *normal,
            None => self.element(self.places().normal, vertex),
        }
    }

    pub fn texcoord(self, vertex: u32) -> [f32; 2] {
        match self.exact().and_then(|exact| exact.texcoord.get(vertex as usize)) {
            Some(texcoord) => *texcoord,
            None => self.element(self.places().texcoord, vertex),
        }
    }

    pub fn lightmap_texcoord(self, vertex: u32) -> [f32; 2] {
        match self.exact().and_then(|exact| exact.lightmap_texcoord.get(vertex as usize)) {
            Some(texcoord) => *texcoord,
            None => self.stream_element(VertexStream::lightmap_texcoord, vertex).unwrap_or_default(),
        }
    }

    pub fn tangent(self, vertex: u32) -> [f32; 3] {
        match self.exact().and_then(|exact| exact.tangent.get(vertex as usize)) {
            Some(tangent) => *tangent,
            None => self.element(self.places().tangent, vertex),
        }
    }

    /// Reach and Halo 4 vertices hold only the side it lies on: there it is
    /// `cross(normal, tangent)`, as their shaders make it.
    pub fn binormal(self, vertex: u32) -> [f32; 3] {
        let places = self.places();
        if places.binormal.is_some() || places.tangent.is_none() {
            return self.element(places.binormal, vertex);
        }
        let side = self.piece.layout.side(self.bytes(vertex));
        cross(self.normal(vertex), self.tangent(vertex)).map(|component| component * side)
    }

    /// `(node of the model, weight)`, weightless ones left out. `rigid_node`
    /// counts: its slot is in the vertices. The slot of the vertices without
    /// weights has no node and is left out too.
    pub fn influences(self, vertex: u32) -> impl Iterator<Item = (u16, f32)> + 'a {
        let places = self.places();
        let slots: [f32; 4] = self.element(places.node_indices, vertex);
        let weights: [f32; 4] = self.element(places.node_weights, vertex);
        let nodes: &'a [u16] = &self.piece.nodes;
        slots.into_iter().zip(weights).filter(|(_, weight)| *weight > 0.0).filter_map(move |(slot, weight)| {
            // A slot is a whole number below 256.
            let node = *nodes.get(slot as usize)?;
            (node != u16::MAX).then_some((node, weight))
        })
    }

    /// H2: `COLOR0` of the light stream. CE structure: incident radiosity.
    /// H3, ODST, Reach: painted color.
    pub fn color(self, vertex: u32) -> Option<[f32; 3]> {
        match self.places().radiosity {
            Some(radiosity) => Some(self.element(Some(radiosity), vertex)),
            None => self.stream_element(VertexStream::color, vertex),
        }
    }

    pub fn triangle_count(self) -> u32 {
        self.piece.indices.triangle_count()
    }

    pub fn triangle(self, triangle: u32) -> [u32; 3] {
        self.piece.indices.triangle(triangle).unwrap_or_default()
    }

    pub fn corners(self, triangle: u32) -> [[f32; 3]; 3] {
        self.triangle(triangle).map(|vertex| self.position(vertex))
    }

    /// Index into `parts`; triangles of no part: `None`.
    pub fn part_of(self, triangle: u32) -> Option<u16> {
        let index = triangle.checked_mul(3)?;
        let part = self
            .piece
            .parts
            .iter()
            .position(|part| index.checked_sub(part.index_start).is_some_and(|into| into < part.index_count))?;
        u16::try_from(part).ok()
    }

    /// Nearest triangle that `accept` takes, both sides, `0 <= t < longest`;
    /// equal distance: the lowest triangle number, as a walk in order finds
    /// it.
    pub fn ray(
        self,
        origin: [f32; 3],
        direction: [f32; 3],
        longest: f32,
        mut accept: impl FnMut(u32) -> bool,
    ) -> Option<TriangleHit> {
        self.tree().ray(&|triangle| self.corners(triangle), origin, direction, longest, &mut accept)
    }

    /// Triangles whose box meets this one, ascending.
    pub fn triangles_in(self, bounds: [[f32; 3]; 2]) -> Vec<u32> {
        self.tree().triangles_in(&|triangle| self.corners(triangle), bounds)
    }

    fn tree(self) -> &'a TriangleTree {
        self.piece
            .tree
            .get_or_init(|| TriangleTree::build(self.triangle_count(), &|triangle| self.corners(triangle)))
    }

    fn places(self) -> &'static VertexPlaces {
        self.piece.layout.places()
    }

    fn exact(self) -> Option<&'a ExactValues> {
        self.piece.exact.as_deref()
    }

    /// One vertex of the layout, empty past the end.
    fn bytes(self, vertex: u32) -> &'a [u8] {
        row(&self.piece.vertices, self.piece.layout.stride(), vertex)
    }

    fn element<const N: usize>(self, place: Option<VertexElement>, vertex: u32) -> [f32; N] {
        match place {
            Some(place) => read(place, self.bytes(vertex)),
            None => [0.0; N],
        }
    }

    /// A value of the first stream that has it at `place`.
    fn stream_element<const N: usize>(
        self,
        place: impl Fn(VertexStream) -> Option<VertexElement>,
        vertex: u32,
    ) -> Option<[f32; N]> {
        self.piece.streams.iter().find_map(|(stream, range)| {
            let place = place(*stream)?;
            Some(read(place, row(range, stream.table().stride, vertex)))
        })
    }
}

/// Row `at` of a range, empty past its end.
fn row(range: &VertexRange, stride: u32, at: u32) -> &[u8] {
    let stride = stride as usize;
    let start = (at as usize).saturating_mul(stride);
    range.bytes().get(start..start.saturating_add(stride)).unwrap_or_default()
}

/// One value of a row. An empty row is all zeros: a missing fourth component,
/// which the GPU takes as 1, would be a weight.
fn read<const N: usize>(place: VertexElement, row: &[u8]) -> [f32; N] {
    if row.is_empty() { [0.0; N] } else { first(unpack_at(place, row)) }
}

/// The first `N` of four components.
fn first<const N: usize>(values: [f32; 4]) -> [f32; N] {
    std::array::from_fn(|at| values[at])
}

/// Weights of corners 1 and 2 are `u`, `v`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TriangleHit {
    pub triangle: u32,
    pub t: f32,
    pub u: f32,
    pub v: f32,
}

/// What a reader is asked for.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GeometryParams {
    pub meshes: GeometryMeshes,
    /// 0: a level or rigid mesh, no bones. CE 44, H2 64, H3 to H2A 70.
    pub node_slots: u8,
    /// Reach, H4, H2A: vertices without weights get a slot of their own; only
    /// pieces that have such vertices.
    pub unweighted_slot: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum GeometryMeshes {
    All,
    /// Ascending.
    Of(Arc<[u16]>),
    /// All meshes. Above 16 MiB of direct base vertices, pack those vertices
    /// into separate pages by this group per mesh. Missing entries use group 0.
    Grouped(Arc<[u16]>),
}

impl GeometryParams {
    /// Every mesh, without bones.
    pub fn level() -> Self {
        Self { meshes: GeometryMeshes::All, node_slots: 0, unweighted_slot: false }
    }

    /// Every mesh, for a shader that takes `node_slots` nodes a draw.
    pub fn model(node_slots: u8, unweighted_slot: bool) -> Self {
        Self { meshes: GeometryMeshes::All, node_slots, unweighted_slot }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render_geometry::vertex_layout::{TexcoordRounding, VertexIn, pack_stream, pack_vertex};
    use crate::render_model::{GeometryPartType, MeshPartFlags};

    fn piece(layout: LevelVertexLayout, vertices: &[VertexIn], streams: &[VertexStream], indices: &[u32]) -> GeometryPiece {
        let stride = layout.stride() as usize;
        let mut bytes = vec![0; stride * vertices.len()];
        for (vertex, out) in vertices.iter().zip(bytes.chunks_exact_mut(stride)) {
            pack_vertex(layout, &TexcoordRounding::Half, vertex, out);
        }
        let streams = streams.iter().map(|stream| {
            let stride = stream.table().stride as usize;
            let mut bytes = vec![0; stride * vertices.len()];
            for (vertex, out) in vertices.iter().zip(bytes.chunks_exact_mut(stride)) {
                pack_stream(*stream, vertex, out);
            }
            (*stream, VertexRange::from(bytes))
        });
        GeometryPiece {
            layout,
            vertices: bytes.into(),
            vertex_count: vertices.len() as u32,
            indices: indices.into(),
            parts: Box::default(),
            part_numbers: Box::default(),
            subparts: Box::default(),
            subpart_lights: Box::default(),
            nodes: Arc::from([]),
            streams: streams.collect(),
            source_vertices: None,
            exact: None,
            tree: Arc::default(),
        }
    }

    fn part(index_start: u32, index_count: u32) -> RenderMeshPart {
        RenderMeshPart {
            material_index: 0,
            index_start,
            index_count,
            part_type: GeometryPartType::OpaqueShadowCasting,
            sort_position: None,
            flags: MeshPartFlags::default(),
        }
    }

    /// 0.1 is no half float and no 16-bit step: the view gives the tag's
    /// value where one was kept, the drawn one where none was.
    #[test]
    fn exact_values_come_before_the_packed_ones() {
        let vertex = VertexIn {
            normal: [0.6, 0.0, 0.8],
            tangent: [0.8, 0.0, -0.6],
            binormal: [0.0, -1.0, 0.0],
            texcoord: [0.1, 0.0],
            lightmap_texcoord: [0.1, 0.0],
            ..VertexIn::default()
        };
        let mut piece = piece(LevelVertexLayout::ReachWorld, &[vertex], &[VertexStream::ReachLightmapUv], &[]);
        assert_ne!(piece.view().texcoord(0)[0], 0.1);
        assert_eq!(piece.view().lightmap_texcoord(0)[0], 6553.0 / 65_535.0);
        assert_ne!(piece.view().normal(0), vertex.normal);
        piece.exact = Some(Arc::new(ExactValues {
            texcoord: vec![vertex.texcoord],
            lightmap_texcoord: vec![vertex.lightmap_texcoord],
            normal: vec![vertex.normal],
            tangent: vec![vertex.tangent],
        }));
        let view = piece.view();
        assert_eq!(view.texcoord(0), vertex.texcoord);
        assert_eq!(view.lightmap_texcoord(0), vertex.lightmap_texcoord);
        assert_eq!(view.normal(0), vertex.normal);
        assert_eq!(view.tangent(0), vertex.tangent);
        // cross(normal, tangent) is +y; the vertex says the other side.
        assert!((view.binormal(0)[1] + 1.0).abs() < 1e-6, "{:?}", view.binormal(0));
    }

    #[test]
    fn influences_name_nodes_of_the_model() {
        let vertex = VertexIn { nodes: [1, 0, 2, 0], weights: [0.75, 0.25, 0.0, 0.0], ..VertexIn::default() };
        let unweighted = VertexIn { nodes: [2, 0, 0, 0], weights: [1.0, 0.0, 0.0, 0.0], ..VertexIn::default() };
        let mut piece = piece(LevelVertexLayout::Skinned, &[vertex, unweighted], &[], &[]);
        piece.nodes = Arc::from([40, 7, u16::MAX]);
        assert_eq!(piece.view().influences(0).collect::<Vec<_>>(), [(7, 0.75), (40, 0.25)]);
        assert_eq!(piece.view().influences(1).count(), 0);
        // Past the last vertex.
        assert_eq!(piece.view().influences(2).count(), 0);
    }

    #[test]
    fn a_color_comes_from_the_vertex_or_its_stream() {
        let vertex = VertexIn { color: [0.1, 0.2, 0.3], ..VertexIn::default() };
        let of = |layout, streams: &[VertexStream]| piece(layout, &[vertex], streams, &[]).view().color(0);
        assert_eq!(of(LevelVertexLayout::Halo1Structure, &[]), Some(vertex.color));
        assert_eq!(of(LevelVertexLayout::World, &[VertexStream::Halo2Light]), Some(vertex.color));
        assert_eq!(of(LevelVertexLayout::World, &[VertexStream::LightmapUv, VertexStream::VertexColor]), Some(vertex.color));
        assert_eq!(of(LevelVertexLayout::World, &[VertexStream::LightmapUv]), None);
    }

    #[test]
    fn a_triangle_belongs_to_the_part_that_draws_it() {
        let mut piece = piece(LevelVertexLayout::Plain, &[VertexIn::default(); 3], &[], &[0, 1, 2, 2, 1, 0, 0, 2, 1]);
        piece.parts = Box::new([part(3, 3), part(0, 3)]);
        let parts: Vec<_> = (0..4).map(|triangle| piece.view().part_of(triangle)).collect();
        assert_eq!(parts, [Some(1), Some(0), None, None]);
        assert_eq!(piece.view().triangle(1), [2, 1, 0]);
        assert_eq!(piece.view().triangle(3), [0, 0, 0]);
    }

    #[test]
    fn a_shared_buffer_is_counted_once() {
        let one = piece(LevelVertexLayout::Plain, &[VertexIn::default(); 4], &[], &[0, 1, 2]);
        let of = |pieces: Vec<GeometryPiece>| RenderGeometry {
            meshes: Box::new([GeometryMesh {
                vertex_type: MeshVertexType::default(),
                lighting: MeshLighting::Probe,
                flags: GeometryMeshFlags::default(),
                rigid_node: None,
                bounds: [[0.0; 3]; 2],
                pieces: pieces.into(),
            }]),
        };
        let alone = of(vec![one.clone()]).heap_bytes();
        let twice = of(vec![one.clone(), one]).heap_bytes();
        assert_eq!(twice - alone, size_of::<GeometryPiece>());
    }
}
