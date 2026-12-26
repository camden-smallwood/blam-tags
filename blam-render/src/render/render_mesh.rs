//! Meshes: a range of vertices in a layout, a range of indices, parts and
//! extra streams. A mesh is one definition, uploaded once however many
//! instances place it (Reach m50: 29,482 instances of 3,497 definitions).
//!
//! A [`MeshDesc`] holds no bytes of its own: its ranges lie in shared
//! [`GeometryBuffer`](blam_tags::render_geometry::GeometryBuffer)s. Meshes of
//! one tag lie in the same few buffers, and what differs from placement to
//! placement (lightmap coordinates, light by vertex, transfer) is a stream
//! beside the same vertices, never a second copy of them.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use blam_sim::models::models::BatchSortPosition;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::real_math::BoundingSphere;
use blam_tags::render_geometry::{GeometryPiece, IndexRange, VertexRange};
use blam_tags::render_geometry::render_geometry::SourceVertices;

use crate::rasterizer::VertexLayoutId;
use crate::decorators::decorator_layer::PlacementSpace;
use crate::rasterizer::rasterizer_states::VertexBufferDesc;
use crate::rasterizer::rasterizer_vertex_definitions::{StreamStep, VertexLayout, VertexStream};
use crate::render_methods::render_method_submit::MaterialId;

/// A mesh's index in [`Scene::meshes`](crate::render::render_scene::Scene::meshes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MeshId(pub u32);

/// An extra vertex stream beside the mesh's vertices: draws bind stream `i`
/// at vertex buffer slot `i + 1`, its attributes join the pipeline's (their
/// locations must not repeat the mesh layout's), and it is part of the
/// mesh's layout id ([`MeshDesc::layout_id`]).
///
/// A mesh with a [`StreamStep::Instance`] stream draws each part as that
/// many GPU instances ([`MeshDesc::stream_instances`], or the rows of
/// [`MeshPart::instances`]: the engine's `DrawIndexedInstanced(index count,
/// instances)`), not one per scene instance: its passes must not read the
/// instance rows by `instance_index`, which then counts the stream's
/// elements.
#[derive(Clone, Debug)]
pub struct StreamDesc {
    /// `None`: a stream of the caller's own layout.
    pub kind: Option<VertexStream>,
    pub layout: VertexLayout,
    /// `None`: the shader declares the stream and this mesh has nothing for
    /// it; every element reads zero.
    pub data: Option<VertexRange>,
    pub step: StreamStep,
    /// CPU decoding of the same placement rows used by this decorator block.
    pub(crate) decorator: Option<PlacementSpace>,
}

impl StreamDesc {
    pub fn of(stream: VertexStream, data: Option<VertexRange>) -> Self {
        let step = if stream.is_constant() { StreamStep::Constant } else { StreamStep::Vertex };
        Self { kind: Some(stream), layout: VertexLayout::of_table(stream.table()), data, step, decorator: None }
    }

    /// A stream of the caller's own layout: decorators, imposters, water.
    pub fn own(layout: VertexLayout, data: Option<VertexRange>, step: StreamStep) -> Self {
        Self { kind: None, layout, data, step, decorator: None }
    }
}

/// The id of a mesh layout `layout` with `streams` beside it: the layout's
/// own id without any, else a hash of the layout and each stream's layout
/// and step, in order. A pass names it as its `PassRef::layout`.
pub fn layout_id_with<'a>(layout: &VertexLayout, streams: impl IntoIterator<Item = &'a StreamDesc>) -> VertexLayoutId {
    let mut streams = streams.into_iter().peekable();
    if streams.peek().is_none() {
        return layout.id();
    }
    let mut hasher = std::hash::DefaultHasher::new();
    layout.hash(&mut hasher);
    for stream in streams {
        stream.layout.hash(&mut hasher);
        stream.step.hash(&mut hasher);
    }
    VertexLayoutId(hasher.finish() as u32)
}

/// What a part draws as.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum PartKind {
    #[default]
    Opaque,
    Transparent,
    /// Halo 4-family `render as decal` transparency queue.
    TransparentAsDecal,
    /// Halo 4-family `render with material` transparency queue.
    ShadowedTransparent,
}

/// A part's sorting point, for transparents: the position of the
/// geometry's `part sorting position` record, which 1-h3-level §2.2 hands
/// to `c_transparency_renderer::add_element`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SortPoint {
    pub position: [f32; 3],
    /// How much farther than `position` the part sorts: an object part's
    /// own ([`BatchSortPosition::farther`]), else 0.
    pub farther: f32,
    /// The record's plane and radius, in the mesh's space, where the game
    /// hands them to `add_element` (Halo 3's and ODST's structure cluster
    /// and instance parts, Ares `render_structure.cpp:483, 586`): the plane
    /// split orders the part against the other transparents of its layer
    /// ([`crate::render::render_sort`]). Halo 2's, a BSP's `transparent
    /// planes`, have no radius. `None` sorts as a point.
    pub plane: Option<SortPlane>,
}

impl SortPoint {
    /// An object part's, where `bones` (skinning rows, three a node) pose
    /// it: the same rows its vertices are posed by, or none where they are
    /// drawn from bind space.
    pub fn of_batch(place: BatchSortPosition, bones: Option<&[[f32; 4]]>) -> Self {
        Self { position: place.posed(bones), farther: place.farther, plane: None }
    }
}

/// A transparent's sorting plane: `s_positioning`'s `plane` (`n·p − d`)
/// and `radius`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SortPlane {
    pub plane: [f32; 4],
    pub radius: f32,
}

/// A queued Halo CE model part's authored identity, shared by its pieces and
/// material passes. `next` names a part in the model emission, not a draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CePartLink {
    pub region: u8,
    pub permutation: u16,
    pub geometry: u32,
    pub part: u16,
    pub next: Option<u8>,
}

/// One draw range.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshPart {
    /// Relative to [`MeshDesc::indices`]; the executor adds
    /// `IndexRange::first`.
    pub index_start: u32,
    pub index_count: u32,
    pub material: MaterialId,
    pub kind: PartKind,
    pub sort: Option<SortPoint>,
    /// A Halo CE transparent model group that can link to another group.
    pub ce_link: Option<CePartLink>,
    /// Region of the model for a mesh with `region sort`: its transparent
    /// parts draw region by region. 0: none.
    pub sort_region: u8,
    /// Rows of a [`StreamStep::Instance`] stream that this part draws
    /// (decorators: block, type, level). `None`: every row, or the scene
    /// instance's own without such a stream.
    pub instances: Option<std::ops::Range<u32>>,
}

impl MeshPart {
    /// Opaque, no sorting point, no region.
    pub fn new(index_start: u32, index_count: u32, material: MaterialId) -> Self {
        Self { index_start, index_count, material, kind: PartKind::Opaque, sort: None, ce_link: None, sort_region: 0, instances: None }
    }
}

/// A mesh, on the CPU. Cloning it copies the parts and shares the bytes.
#[derive(Clone, Debug)]
pub struct MeshDesc {
    pub layout: VertexLayout,
    pub vertices: VertexRange,
    pub indices: IndexRange,
    pub parts: Vec<MeshPart>,
    /// In slot order, slot 1 first.
    pub streams: Vec<StreamDesc>,
    pub bounds: Aabb,
    /// Slot -> node of the model; empty: the mesh has no bones.
    pub nodes: Arc<[u16]>,
    /// A Halo 4 mesh whose face can move: its place in the render model.
    pub facial: Option<FacialGeometry>,
}

#[derive(Clone, Debug)]
pub struct FacialGeometry {
    pub mesh_index: usize,
    pub source: SourceVertices,
}

impl MeshDesc {
    pub fn new(
        layout: VertexLayout,
        vertices: impl Into<VertexRange>,
        indices: impl Into<IndexRange>,
        parts: Vec<MeshPart>,
        bounds: Aabb,
    ) -> Self {
        Self {
            layout, vertices: vertices.into(), indices: indices.into(), parts, streams: Vec::new(), bounds,
            nodes: Arc::default(), facial: None,
        }
    }

    /// Layout, vertices, indices, nodes and own streams of a piece of tag
    /// geometry. `parts` count from the piece's first index, as
    /// `GeometryPiece::parts` do.
    pub fn of_piece(piece: &GeometryPiece, bounds: Aabb, parts: Vec<MeshPart>) -> Self {
        let streams = piece.streams.iter().map(|(stream, data)| StreamDesc::of(*stream, Some(data.clone()))).collect();
        Self::new(VertexLayout::of(piece.layout), piece.vertices.clone(), piece.indices.clone(), parts, bounds)
            .with_streams(streams)
            .with_nodes(Arc::clone(&piece.nodes))
    }

    /// In place of the streams it has.
    pub fn with_streams(self, streams: Vec<StreamDesc>) -> Self {
        Self { streams, ..self }
    }

    pub fn with_nodes(self, nodes: Arc<[u16]>) -> Self {
        Self { nodes, ..self }
    }

    /// The layout id its passes must name: [`layout_id_with`] of its layout
    /// and streams. Hashes: a draw takes `GpuMesh::layout_id`.
    pub fn layout_id(&self) -> VertexLayoutId {
        layout_id_with(&self.layout, &self.streams)
    }

    /// [`Self::layout_id`] with the stream of a moving face behind the mesh's
    /// own. `None`: the face can never move.
    pub fn blendshaped_layout_id(&self) -> Option<VertexLayoutId> {
        self.facial.as_ref()?;
        let shapes = StreamDesc::of(VertexStream::Blendshape, None);
        Some(layout_id_with(&self.layout, self.streams.iter().chain([&shapes])))
    }

    /// [`Self::buffer_descs`] of [`Self::blendshaped_layout_id`].
    pub fn blendshaped_buffer_descs(&self) -> Vec<VertexBufferDesc> {
        let mut buffers = self.buffer_descs();
        buffers.push(StreamDesc::of(VertexStream::Blendshape, None).layout.buffer_desc());
        buffers
    }

    /// The pipeline's vertex buffers: the layout's (per vertex), then each
    /// stream's at its step.
    pub fn buffer_descs(&self) -> Vec<VertexBufferDesc> {
        let mut buffers = Vec::with_capacity(1 + self.streams.len());
        buffers.push(self.layout.buffer_desc());
        buffers.extend(self.streams.iter().map(|stream| stream.layout.buffer_desc_stepped(stream.step)));
        buffers
    }

    /// The GPU instances a part without [`MeshPart::instances`] draws when a
    /// per-instance stream is bound: the fewest whole elements any such
    /// stream holds (`None` without one: one GPU instance per scene
    /// instance).
    pub fn stream_instances(&self) -> Option<u32> {
        self.streams
            .iter()
            .filter(|stream| stream.step == StreamStep::Instance)
            .map(|stream| stream.data.as_ref().map_or(0, |data| data.len) / stream.layout.stride.max(1))
            .min()
    }
}

/// A scene's mesh.
#[derive(Debug, Clone)]
pub struct MeshEntry {
    pub desc: MeshDesc,
}

impl MeshEntry {
    /// The local bounding sphere instances cull and fade by: the box's.
    /// (The tags' per-instance `world bounding sphere` is the tool's tighter
    /// fit; a box's sphere is never smaller, so it fades a little later.)
    pub fn local_sphere(&self) -> BoundingSphere {
        self.desc.bounds.sphere()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::rasterizer_vertex_definitions::{VertexAttribute, VertexFormat};

    #[test]
    fn layouts_with_the_same_attributes_share_an_id() {
        let a = VertexLayout::plain();
        let mut b = VertexLayout::plain();
        assert_eq!(a.id(), b.id());
        b.attributes[2].format = VertexFormat::Unorm16x2;
        assert_ne!(a.id(), b.id(), "a different attribute format is a different layout");
        let desc = a.buffer_desc();
        assert_eq!(desc.stride, 32);
        assert_eq!(desc.attributes[2].offset, 24);
        let sum: u32 = a.attributes.iter().map(|x| x.format.size()).sum();
        assert_eq!(sum, a.stride, "the plain layout is packed");
    }

    fn corners_layout() -> VertexLayout {
        let attribute = |location, offset| VertexAttribute { location, format: VertexFormat::Float32x3, offset };
        VertexLayout { stride: 36, attributes: vec![attribute(1, 0), attribute(2, 12), attribute(3, 24)] }
    }

    fn triangle(streams: Vec<StreamDesc>) -> MeshDesc {
        let layout = crate::rasterizer::rasterizer_vertex_definitions::position_layout();
        let bounds = Aabb { min: [0.0; 3], max: [1.0; 3] };
        MeshDesc::new(layout, vec![0u8; 36], vec![0u32, 1, 2], vec![MeshPart::new(0, 3, MaterialId(0))], bounds).with_streams(streams)
    }

    /// A mesh without streams keeps its layout's id and one vertex buffer; a
    /// per-instance stream changes the id, adds a per-instance buffer, and
    /// counts its whole elements. Control: the same stream per vertex is
    /// another id.
    #[test]
    fn streams_join_the_layout_id_and_the_buffers() {
        let plain = triangle(Vec::new());
        assert_eq!(plain.layout_id(), plain.layout.id());
        assert_eq!(plain.buffer_descs().len(), 1);
        assert_eq!(plain.stream_instances(), None);
        // Two whole elements and a rest.
        let stream = |step| StreamDesc::own(corners_layout(), Some(vec![0u8; 76].into()), step);
        let instanced = triangle(vec![stream(StreamStep::Instance)]);
        assert_ne!(instanced.layout_id(), plain.layout_id());
        let empty = StreamDesc::own(corners_layout(), None, StreamStep::Instance);
        assert_eq!(instanced.layout_id(), layout_id_with(&instanced.layout, [&empty]), "the id needs no bytes");
        let buffers = instanced.buffer_descs();
        assert_eq!(buffers.len(), 2);
        assert_eq!((buffers[0].step, buffers[1].step), (wgpu::VertexStepMode::Vertex, wgpu::VertexStepMode::Instance));
        assert_eq!((buffers[1].stride, buffers[1].attributes.len()), (36, 3));
        assert_eq!(instanced.stream_instances(), Some(2));
        let per_vertex = triangle(vec![stream(StreamStep::Vertex)]);
        assert_ne!(per_vertex.layout_id(), instanced.layout_id(), "the step is part of the id");
        assert_eq!(per_vertex.stream_instances(), None);
    }

    /// A pass for a moving face reads one more buffer than the mesh has, and
    /// only a face that can move has a layout for it.
    #[test]
    fn a_moving_face_adds_a_stream_behind_the_mesh_s_own() {
        let uv = || StreamDesc::of(VertexStream::LightmapUv, Some(vec![0u8; 24].into()));
        let mut mesh = triangle(vec![uv()]);
        assert_eq!(mesh.blendshaped_layout_id(), None);
        mesh.facial = Some(FacialGeometry { mesh_index: 0, source: SourceVertices { count: 3, indices: Vec::new().into() } });
        let shapes = StreamDesc::of(VertexStream::Blendshape, None);
        assert_eq!(mesh.blendshaped_layout_id(), Some(layout_id_with(&mesh.layout, [&uv(), &shapes])));
        assert_ne!(mesh.blendshaped_layout_id(), Some(mesh.layout_id()));
        let buffers = mesh.blendshaped_buffer_descs();
        assert_eq!(buffers.len(), mesh.buffer_descs().len() + 1);
        assert_eq!((buffers[2].stride, buffers[2].step), (32, wgpu::VertexStepMode::Vertex));
    }

    /// Two placements of one definition with lightmap coordinates of their
    /// own share the vertices and the layout id.
    #[test]
    fn a_stream_shares_the_vertices_of_the_mesh() {
        let base = triangle(Vec::new());
        let place = |value: u8| base.clone().with_streams(vec![StreamDesc::of(VertexStream::LightmapUv, Some(vec![value; 24].into()))]);
        let (a, b) = (place(0), place(1));
        assert_eq!(a.vertices.buffer.id(), b.vertices.buffer.id());
        assert_eq!(a.indices.buffer.id(), b.indices.buffer.id());
        assert_eq!(a.layout_id(), b.layout_id());
        let of = |mesh: &MeshDesc| mesh.streams[0].data.as_ref().map(|data| data.buffer.id());
        assert_ne!(of(&a), of(&b));
    }
}
