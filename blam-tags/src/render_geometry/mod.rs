//! Render geometry: the drawn meshes of a tag in one form, and the decoding
//! of the resource that holds them.
//!
//! [`RenderGeometry`] is what everything draws, samples and picks from: packed
//! vertices in shared [`GeometryBuffer`]s, 16-bit indices where they fit, and
//! a [`RenderMeshView`] that reads them on the CPU. [`vertex_layout`] is the
//! one table of what lies where in a vertex, [`convert`] writes the bytes.
//!
//! The render-geometry API resource (`render_geometry_api_resource`
//! in the schema) carries the per-mesh vertex and index buffers. On
//! MCC PC tags these buffers are inline under `per mesh temporary[i]`
//! in the author format; on Halo 4 X360 monolithic builds they live
//! in the pageable cache via an xsync resource.
//!
//! [`hydrate`](mod@hydrate) bridges the two: when the author-format
//! data is empty but the pageable resource is present, it decodes the
//! GPU buffers and synthesizes the author-format records, so the
//! JMS / ASS exporters walk them without knowing about the GPU path.
//!
//! [`vertex_type`] names the vertex formats: a stable Rust enum that
//! covers every variant the schema's `mesh_vertex_type_definition`
//! declares. Resolution goes through the schema's option-string
//! table so it's robust to per-build index shuffling.

pub mod buffer;
pub(crate) mod compiled;
pub mod convert;
pub mod decode;
pub mod hydrate;
// Named for what it holds, as the module around it is.
#[allow(clippy::module_inception)]
pub mod render_geometry;
pub mod resource;
pub(crate) mod triangle_tree;
pub mod vertex_layout;
pub mod vertex_type;

pub use buffer::{BufferId, GeometryBuffer, IndexFormat, IndexRange, VertexRange};
pub use compiled::{CompiledMesh, CompiledMeshError};
pub use convert::{
    build_render_geometry, gen3_mesh_reader, halo2_section_reader, halo2_section_reader_with_info, skinned_bytes, MeshFault, MeshPlan, MeshReader,
    MeshWriter, ReadPayload, VertexRepair,
};
pub use decode::{decode_vertex_buffer, VertexDecodeError};
pub use hydrate::{author_geometry_populated, hydrate, HydrateError, API_RESOURCE_FIELD};
pub use render_geometry::{
    GeometryMesh, GeometryMeshFlags, GeometryMeshes, GeometryParams, GeometryPiece, MeshLighting, RenderGeometry,
    RenderMeshView, Transfer, TriangleHit,
};
pub use resource::{IndexBufferDescriptor, RenderGeometryResource, VertexBufferDescriptor};
pub use vertex_layout::{
    LevelVertexLayout, TexcoordRounding, VertexElement, VertexFormat, VertexIn, VertexStream, VertexTable,
};
pub use vertex_type::{MeshPrtVertexType, MeshVertexType};
