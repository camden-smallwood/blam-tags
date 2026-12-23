//! Select one Xenon mesh without reconstructing author blocks.

use std::ops::Range;

use super::hydrate::{MeshFields, decode_indices, decode_vertices, first_vertex_buffer, index_buffer};
use super::{HydrateError, IndexBufferDescriptor, MeshVertexType, RenderGeometryResource, VertexBufferDescriptor, VertexIn};
use crate::monolithic::{FixupAddress, FixupTier, XSyncState};
use crate::{SchemaEnum, TagBytes, TagReadError, TagStruct};

/// A selected mesh decoded with the same codecs as monolithic author
/// hydration. Positions and UVs are still in the tag's stored bounds, and
/// node indices are mesh-local. Indices retain the source topology and
/// restart markers. Use the metadata tag for parts, compression, and node
/// maps before handing this mesh to a renderer.
#[derive(Debug)]
pub struct CompiledMesh {
    pub vertex_type: MeshVertexType,
    pub vertex_buffer: VertexBufferDescriptor,
    pub index_buffer: Option<IndexBufferDescriptor>,
    /// The tag's topology option; the descriptor also carries the Xenon
    /// primitive type.
    pub index_kind: Option<String>,
    pub vertices: Vec<VertexIn>,
    pub indices: Vec<u32>,
}

#[derive(Debug)]
pub enum CompiledMeshError {
    /// The metadata or selected partition bytes could not be read.
    Read(TagReadError),
    /// An unfamiliar layout, address tier or dependency. A caller can try
    /// the full monolithic reader.
    Unsupported(&'static str),
    /// Invalid mesh metadata or a decoder that could not read its bytes.
    Decode(HydrateError),
}

impl std::fmt::Display for CompiledMeshError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Read(error) => write!(f, "{error}"),
            Self::Unsupported(reason) => write!(f, "compiled Xenon mesh: {reason}"),
            Self::Decode(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for CompiledMeshError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Read(error) => Some(error),
            Self::Unsupported(_) => None,
            Self::Decode(error) => Some(error),
        }
    }
}

impl From<TagReadError> for CompiledMeshError {
    fn from(error: TagReadError) -> Self {
        Self::Read(error)
    }
}

impl From<HydrateError> for CompiledMeshError {
    fn from(error: HydrateError) -> Self {
        Self::Decode(error)
    }
}

pub(crate) fn read_mesh(
    geometry: TagStruct<'_>,
    mesh_index: usize,
    state: &XSyncState,
    block_size: u64,
    read: impl FnOnce(Range<u64>, Option<Range<u64>>) -> Result<(TagBytes, Option<TagBytes>), TagReadError>,
) -> Result<Option<CompiledMesh>, CompiledMeshError> {
    let Some(meshes) = geometry.field("meshes").and_then(|f| f.as_block()) else {
        return Ok(None);
    };
    let Some(mesh) = meshes.element(mesh_index) else {
        return Ok(None);
    };
    let fields = meshes.plan::<MeshFields>();
    let Ok(vertex_index) = usize::try_from(first_vertex_buffer(&mesh, &fields)) else {
        return Ok(None);
    };
    let index_index = usize::try_from(index_buffer(&mesh, &fields)).ok();
    if state.control_fixups.iter().any(|fixup| {
        u64::from(fixup.block_offset) + 4 > state.control_data.len() as u64
    }) {
        return Err(CompiledMeshError::Unsupported("control fixup exceeds the control buffer"));
    }
    let fixed = state.apply_control_fixups();
    let root = FixupAddress(state.header.root_address);
    let (vertex_buffer, index_buffer) = RenderGeometryResource::xenon_mesh_buffers(&fixed, root, vertex_index, index_index)
        .ok_or(CompiledMeshError::Unsupported("unreadable mesh buffer descriptors"))?;
    let vertex_name = mesh.planned(&fields, MeshFields::VERTEX_TYPE)
        .and_then(|field| field.enum_option())
        .unwrap_or_default();
    let vertex_type = MeshVertexType::from_schema_name(vertex_name).ok_or_else(|| {
        HydrateError::UnknownVertexType { name: vertex_name.to_owned(), stride: vertex_buffer.stride }
    })?;
    let index_kind = mesh.planned(&fields, MeshFields::INDEX_KIND)
        .and_then(|field| field.enum_option()).map(str::to_owned);

    let vertices = primary_range(state, block_size, vertex_buffer.data_address, vertex_buffer.data_size)?;
    let vertex_len = u64::from(vertex_buffer.vertex_count) * u64::from(vertex_buffer.stride);
    if vertex_len > vertices.end - vertices.start {
        return Err(HydrateError::VertexDecodeFailed {
            vertex_type, stride: vertex_buffer.stride, count: vertex_buffer.vertex_count,
            available: vertex_buffer.data_size as usize,
            reason: format!("vertex rows need {vertex_len} bytes"),
        }.into());
    }
    // The descriptor includes alignment bytes the vertex decoder never sees.
    let vertices = vertices.start..vertices.start + vertex_len;
    let indices = index_buffer.map(|buffer| primary_range(state, block_size, buffer.data_address, buffer.data_size))
        .transpose()?;
    let (vertex_bytes, index_bytes) = read(vertices, indices)?;
    let vertices = decode_vertices(vertex_type, &vertex_buffer, &vertex_bytes)?;
    let indices = index_buffer.zip(index_bytes).map_or_else(Vec::new, |(buffer, bytes)| decode_indices(&buffer, &bytes));
    Ok(Some(CompiledMesh { vertex_type, vertex_buffer, index_buffer, index_kind, vertices, indices }))
}

fn primary_range(
    state: &XSyncState,
    block_size: u64,
    address: FixupAddress,
    size: u32,
) -> Result<Range<u64>, CompiledMeshError> {
    // The author path understands only primary geometry. Keep other tiers
    // and page fixups on the fallback path until their buffers are verified.
    if address.tier() != FixupTier::Primary || !state.pageable_fixups.is_empty() {
        return Err(CompiledMeshError::Unsupported("buffer needs a non-primary tier or pageable fixups"));
    }
    let primary_at = u64::from(state.header.cache_location_offset);
    let primary_size = u64::from(state.header.cache_location_size);
    let start = u64::from(address.offset());
    let end = start + u64::from(size);
    if primary_at + primary_size > block_size {
        return Err(CompiledMeshError::Unsupported("primary region exceeds the cache block"));
    }
    if end > primary_size {
        return Err(HydrateError::OutOfRangeBuffer {
            which: "compiled",
            offset: start as usize,
            size: size as usize,
            available: primary_size as usize,
        }.into());
    }
    Ok((primary_at + start)..(primary_at + end))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TagFieldData, TagFile};

    const CONTROL: u32 = 1 << 29;
    const PRIMARY: u32 = 2 << 29;

    fn state() -> XSyncState {
        let mut state = XSyncState::parse(&[0; 36], 0).unwrap();
        state.header.cache_location_offset = 512;
        state.header.cache_location_size = 1024;
        state.header.root_address = CONTROL;
        // Table at 48 (vertex) and 60 (index), descriptors at 72 and 100.
        let words: [u32; 32] = [
            0, 0, 0, 0, 0, 0, 1, CONTROL | 48, 0, 1, CONTROL | 60, 0,
            CONTROL | 72, 0, 0, CONTROL | 100, 0, 0,
            1, (1 << 16) | 28, 32, 0, 0, PRIMARY | 16, 0,
            5, 0, 6, 0, 0, PRIMARY | 64, 0,
        ];
        state.control_data = words.into_iter().flat_map(u32::to_be_bytes).collect();
        state
    }

    #[test]
    fn one_mesh_reads_only_its_rows_and_preserves_raw_topology() {
        let schema = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../definitions/halo4_mcc/render_model.json");
        let mut tag = TagFile::new(schema).unwrap();
        {
            let mut root = tag.root_mut();
            let mut geometry_field = root.field_mut("render geometry").unwrap();
            let mut geometry = geometry_field.as_struct_mut().unwrap();
            let mut meshes_field = geometry.field_mut("meshes").unwrap();
            let mut meshes = meshes_field.as_block_mut().unwrap();
            let row = meshes.add_element();
            let mut mesh = meshes.element_mut(row).unwrap();
            mesh.field_mut("vertex type").unwrap().set_option("world").unwrap();
            mesh.field_mut("index buffer type").unwrap().set_option("triangle strip").unwrap();
            mesh.field_mut("index buffer index").unwrap().set(TagFieldData::ShortInteger(0)).unwrap();
            let mut field = mesh.field_mut("vertex buffer indices").unwrap();
            let mut indices = field.as_array_mut().unwrap();
            indices.element_mut(0).unwrap().field_mut("vertex buffer index").unwrap()
                .set(TagFieldData::WordInteger(0)).unwrap();
        }
        let geometry = tag.root().field("render geometry").unwrap().as_struct().unwrap();
        let state = state();
        let mut vertices: Vec<u8> = [2.5f32, -1.0, 4.25, 1.0].into_iter().flat_map(f32::to_be_bytes).collect();
        vertices.extend([0x3c, 0x00, 0x38, 0x00]); // half 1 and 0.5
        vertices.extend([0; 8]);
        let mesh = read_mesh(geometry, 0, &state, 2048, |vb, ib| {
            assert_eq!(vb, 528..556);
            assert_eq!(ib, Some(576..582));
            Ok((TagBytes::of(vertices), Some(TagBytes::of(vec![0, 5, 0xff, 0xff, 0, 3]))))
        }).unwrap().unwrap();
        assert_eq!(mesh.vertices[0].position, [2.5, -1.0, 4.25]);
        assert_eq!(mesh.vertices[0].texcoord, [1.0, 0.5]);
        assert_eq!(mesh.index_kind.as_deref(), Some("triangle strip"));
        assert_eq!(mesh.indices, [5, 65535, 3]);
        assert_eq!(mesh.index_buffer.unwrap().primitive_type, 5);
    }

    #[test]
    fn a_buffer_must_be_in_the_named_region_and_tier() {
        let state = state();
        assert_eq!(primary_range(&state, 2048, FixupAddress(PRIMARY | 1016), 8).unwrap(), 1528..1536);
        assert!(matches!(
            primary_range(&state, 2048, FixupAddress(PRIMARY | 1016), 9),
            Err(CompiledMeshError::Decode(HydrateError::OutOfRangeBuffer { .. }))
        ));
        assert!(matches!(primary_range(&state, 1535, FixupAddress(PRIMARY), 4), Err(CompiledMeshError::Unsupported(_))));
        assert!(matches!(primary_range(&state, 2048, FixupAddress(3 << 29), 4), Err(CompiledMeshError::Unsupported(_))));
    }
}
