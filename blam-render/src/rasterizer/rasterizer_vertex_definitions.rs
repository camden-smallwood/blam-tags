//! Ares `rasterizer/rasterizer_vertex_definitions`: the GPU vertex
//! vocabulary, defined once: attribute formats, attributes at the fixed
//! locations (`blam_shade::hlsl::wgpu_layout`, by semantic), interleaved
//! layouts and how a stream steps, plus the layouts several passes share.
//! Each game's own vertex records (their layouts differ as the games'
//! vertex types do) are built from these where the pass that draws them
//! lives.

use std::hash::{Hash, Hasher};

use crate::rasterizer::VertexLayoutId;
use crate::rasterizer::rasterizer_states::VertexBufferDesc;

/// A vertex attribute's format. The renderer's own list, so layouts hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VertexFormat {
    Float32,
    Float32x2,
    Float32x3,
    Float32x4,
    Unorm8x4,
    Snorm8x4,
    // Unread outside its Debug report, or kept as the game lays it out
    // (GL removal P5 dead-code sweep).
    #[allow(dead_code)]
    Snorm16x2,
    #[allow(dead_code)]
    Snorm16x4,
    #[allow(dead_code)]
    Unorm16x2,
    #[allow(dead_code)]
    Unorm16x4,
    #[allow(dead_code)]
    Uint8x4,
    #[allow(dead_code)]
    Uint16x4,
    Uint32,
}

impl VertexFormat {
    pub fn wgpu(self) -> wgpu::VertexFormat {
        match self {
            Self::Float32 => wgpu::VertexFormat::Float32,
            Self::Float32x2 => wgpu::VertexFormat::Float32x2,
            Self::Float32x3 => wgpu::VertexFormat::Float32x3,
            Self::Float32x4 => wgpu::VertexFormat::Float32x4,
            Self::Unorm8x4 => wgpu::VertexFormat::Unorm8x4,
            Self::Snorm8x4 => wgpu::VertexFormat::Snorm8x4,
            Self::Snorm16x2 => wgpu::VertexFormat::Snorm16x2,
            Self::Snorm16x4 => wgpu::VertexFormat::Snorm16x4,
            Self::Unorm16x2 => wgpu::VertexFormat::Unorm16x2,
            Self::Unorm16x4 => wgpu::VertexFormat::Unorm16x4,
            Self::Uint8x4 => wgpu::VertexFormat::Uint8x4,
            Self::Uint16x4 => wgpu::VertexFormat::Uint16x4,
            Self::Uint32 => wgpu::VertexFormat::Uint32,
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn size(self) -> u32 {
        self.wgpu().size() as u32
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
    /// The layout every Phase 1 mesh uses and `stages/plain.rs` reads:
    /// position (0), normal (1) and lightmap coordinate (2), all floats,
    /// 32 bytes (the level scene's `LEVEL_VERTEX_STRIDE` records).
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

    /// The layout as a pipeline's vertex buffer read once per `step`.
    pub fn buffer_desc_stepped(&self, step: StreamStep) -> VertexBufferDesc {
        VertexBufferDesc {
            stride: u64::from(self.stride),
            step: step.wgpu(),
            attributes: self
                .attributes
                .iter()
                .map(|a| wgpu::VertexAttribute {
                    format: a.format.wgpu(),
                    offset: u64::from(a.offset),
                    shader_location: a.location,
                })
                .collect(),
        }
    }
}

/// How often a bound stream advances: once a vertex, or once an instance
/// of the draw (`D3DSTREAMSOURCE_INSTANCEDATA`, `D3D11_INPUT_PER_INSTANCE_DATA`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamStep {
    Vertex,
    Instance,
}

impl StreamStep {
    pub fn wgpu(self) -> wgpu::VertexStepMode {
        match self {
            Self::Vertex => wgpu::VertexStepMode::Vertex,
            Self::Instance => wgpu::VertexStepMode::Instance,
        }
    }
}

/// `attribute`'s fixed location (`core::hlsl::wgpu`'s table, by canonical
/// semantic).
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
