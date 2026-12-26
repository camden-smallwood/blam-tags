//! Ares `rasterizer/rasterizer_vertex_definitions`: vertex layouts as a
//! pipeline takes them: attributes at the fixed locations
//! (`blam_shade::hlsl::wgpu_layout`, by semantic), interleaved layouts and
//! how a stream steps, plus the layouts several passes share.
//!
//! What a tag's vertices look like (formats, tables, strides) is defined
//! once, in `blam_tags::render_geometry::vertex_layout`, beside the code that
//! writes them. [`VertexLayout::of`] and [`VertexLayout::of_table`] turn such
//! a table into a pipeline's layout; layouts of our own meshes are written
//! out here or where the pass that draws them lives.

use std::hash::{Hash, Hasher};

pub use blam_tags::render_geometry::vertex_layout::{LevelVertexLayout, VertexElement, VertexFormat, VertexStream, VertexTable};

use crate::rasterizer::VertexLayoutId;
use crate::rasterizer::rasterizer_states::VertexBufferDesc;

/// `format` as wgpu names it.
pub const fn wgpu_format(format: VertexFormat) -> wgpu::VertexFormat {
    match format {
        VertexFormat::Float32 => wgpu::VertexFormat::Float32,
        VertexFormat::Float32x2 => wgpu::VertexFormat::Float32x2,
        VertexFormat::Float32x3 => wgpu::VertexFormat::Float32x3,
        VertexFormat::Float32x4 => wgpu::VertexFormat::Float32x4,
        VertexFormat::Float16x2 => wgpu::VertexFormat::Float16x2,
        VertexFormat::Float16x4 => wgpu::VertexFormat::Float16x4,
        VertexFormat::Unorm8x4 => wgpu::VertexFormat::Unorm8x4,
        VertexFormat::Snorm8x4 => wgpu::VertexFormat::Snorm8x4,
        VertexFormat::Snorm16x2 => wgpu::VertexFormat::Snorm16x2,
        VertexFormat::Snorm16x4 => wgpu::VertexFormat::Snorm16x4,
        VertexFormat::Unorm16x2 => wgpu::VertexFormat::Unorm16x2,
        VertexFormat::Unorm16x4 => wgpu::VertexFormat::Unorm16x4,
        VertexFormat::Uint8x4 => wgpu::VertexFormat::Uint8x4,
        VertexFormat::Uint16x4 => wgpu::VertexFormat::Uint16x4,
        VertexFormat::Uint32 => wgpu::VertexFormat::Uint32,
    }
}

/// One attribute of a vertex buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VertexAttribute {
    /// The shader location.
    pub location: u32,
    pub format: VertexFormat,
    /// Byte offset in the vertex.
    pub offset: u32,
}

/// A vertex layout: one interleaved buffer.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct VertexLayout {
    pub stride: u32,
    pub attributes: Vec<VertexAttribute>,
}

impl VertexLayout {
    /// The layout of a level, object or effect mesh of the tags.
    pub fn of(layout: LevelVertexLayout) -> Self {
        Self::of_table(layout.table())
    }

    /// Each element at its semantic's fixed location.
    pub fn of_table(table: &VertexTable) -> Self {
        Self {
            stride: table.stride,
            attributes: table.elements.iter().map(|element| attribute(element.semantic, element.format, element.offset)).collect(),
        }
    }

    /// What `render_plain.rs` draws: position (0), normal (1) and texture
    /// coordinate (2), all floats, 32 bytes, as
    /// [`LevelVertexLayout::Plain`].
    pub fn plain() -> Self {
        let attribute = |location, format, offset| VertexAttribute { location, format, offset };
        Self {
            stride: 32,
            attributes: vec![
                attribute(0, VertexFormat::Float32x3, 0),
                attribute(1, VertexFormat::Float32x3, 12),
                attribute(2, VertexFormat::Float32x2, 24),
            ],
        }
    }

    /// The layout's id: a stable hash of its stride and attributes.
    pub fn id(&self) -> VertexLayoutId {
        let mut hasher = std::hash::DefaultHasher::new();
        self.hash(&mut hasher);
        VertexLayoutId(hasher.finish() as u32)
    }

    /// The layout as a pipeline's vertex buffer.
    pub fn buffer_desc(&self) -> VertexBufferDesc {
        self.buffer_desc_stepped(StreamStep::Vertex)
    }

    /// The layout as a pipeline's vertex buffer read once per `step`. A
    /// stride of 0 gives every vertex the buffer's one element.
    pub fn buffer_desc_stepped(&self, step: StreamStep) -> VertexBufferDesc {
        VertexBufferDesc {
            stride: match step {
                StreamStep::Vertex | StreamStep::Instance => u64::from(self.stride),
                StreamStep::Constant => 0,
            },
            step: match step {
                StreamStep::Vertex | StreamStep::Constant => wgpu::VertexStepMode::Vertex,
                StreamStep::Instance => wgpu::VertexStepMode::Instance,
            },
            attributes: self
                .attributes
                .iter()
                .map(|a| wgpu::VertexAttribute {
                    format: wgpu_format(a.format),
                    offset: u64::from(a.offset),
                    shader_location: a.location,
                })
                .collect(),
        }
    }
}

/// How often a bound stream advances: once a vertex, or once an instance
/// of the draw (`D3DSTREAMSOURCE_INSTANCEDATA`, `D3D11_INPUT_PER_INSTANCE_DATA`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StreamStep {
    Vertex,
    Instance,
    /// One element for the whole draw: stride 0.
    Constant,
}

/// `semantic`'s fixed location (`blam_shade::hlsl::wgpu_layout`'s table, by
/// canonical semantic: `TEXCOORD0`).
pub fn location(semantic: &str) -> u32 {
    blam_shade::hlsl::wgpu_layout::attribute_location(semantic).unwrap_or_else(|| panic!("{semantic} has no fixed location"))
}

/// A vertex attribute at `semantic`'s fixed location.
pub fn attribute(semantic: &str, format: VertexFormat, offset: u32) -> VertexAttribute {
    VertexAttribute { location: location(semantic), format, offset }
}

/// A position-only vertex: three floats at `POSITION0` (location 0), 12
/// bytes (shadow volumes and applies, light volumes, planar fog).
pub fn position_layout() -> VertexLayout {
    VertexLayout { stride: 12, attributes: vec![VertexAttribute { location: 0, format: VertexFormat::Float32x3, offset: 0 }] }
}

/// The screen quad's vertex: the corner, two floats at location 0, 8 bytes
/// (passes that make their corners from the vertex index leave it unread).
pub fn screen_quad_layout() -> VertexLayout {
    VertexLayout { stride: 8, attributes: vec![VertexAttribute { location: 0, format: VertexFormat::Float32x2, offset: 0 }] }
}

/// The placeholder vertex: one float at location 0 that the vertex stage
/// never reads (it reads its corners or a storage buffer by vertex index),
/// 4 bytes (particles, sprites, flares, tracers, Halo 4 water).
pub fn placeholder_layout() -> VertexLayout {
    VertexLayout { stride: 4, attributes: vec![VertexAttribute { location: 0, format: VertexFormat::Float32, offset: 0 }] }
}

/// A position and a texture coordinate in the plain locations: three
/// floats at 0, two at 2 (`TEXCOORD0`'s), 20 bytes (Halo 2 decals, lens
/// flares).
pub fn position_texcoord_layout() -> VertexLayout {
    VertexLayout {
        stride: 20,
        attributes: vec![
            VertexAttribute { location: 0, format: VertexFormat::Float32x3, offset: 0 },
            VertexAttribute { location: 2, format: VertexFormat::Float32x2, offset: 12 },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAYOUTS: [LevelVertexLayout; 8] = [
        LevelVertexLayout::Plain,
        LevelVertexLayout::Halo1Structure,
        LevelVertexLayout::World,
        LevelVertexLayout::ReachWorld,
        LevelVertexLayout::Halo4World,
        LevelVertexLayout::Skinned,
        LevelVertexLayout::ReachSkinned,
        LevelVertexLayout::Halo4Skinned,
    ];

    const STREAMS: [VertexStream; 13] = [
        VertexStream::LightmapUv,
        VertexStream::ReachLightmapUv,
        VertexStream::Halo3Light,
        VertexStream::Halo3LightWide,
        VertexStream::Halo2Light,
        VertexStream::Halo2Bones,
        VertexStream::Halo2Prt,
        VertexStream::PrtAmbient,
        VertexStream::PrtLinear,
        VertexStream::PrtQuadratic,
        VertexStream::VertexColor,
        VertexStream::ReachVertexColor,
        VertexStream::Blendshape,
    ];

    /// Every semantic of the tables has a location, no layout uses one twice,
    /// and both crates agree on the size of a format.
    #[test]
    fn every_table_makes_a_layout() {
        let tables = LAYOUTS.iter().map(|layout| layout.table()).chain(STREAMS.iter().map(|stream| stream.table()));
        for table in tables {
            let layout = VertexLayout::of_table(table);
            let mut locations: Vec<u32> = layout.attributes.iter().map(|a| a.location).collect();
            locations.sort_unstable();
            locations.dedup();
            assert_eq!(locations.len(), table.elements.len(), "{table:?}");
            for a in &layout.attributes {
                assert_eq!(wgpu_format(a.format).size(), u64::from(a.format.size()), "{:?}", a.format);
                // A stream of one element may be written with a stride of 0.
                assert!(layout.stride == 0 || a.offset + a.format.size() <= layout.stride, "{table:?}");
            }
        }
        assert_eq!(VertexLayout::of(LevelVertexLayout::Plain), VertexLayout::plain());
    }

    #[test]
    fn a_constant_stream_has_no_stride() {
        let desc = position_layout().buffer_desc_stepped(StreamStep::Constant);
        assert_eq!((desc.stride, desc.step), (0, wgpu::VertexStepMode::Vertex));
        let desc = position_layout().buffer_desc_stepped(StreamStep::Instance);
        assert_eq!((desc.stride, desc.step), (12, wgpu::VertexStepMode::Instance));
    }
}
