//! Ares `rasterizer/rasterizer_vertex_definitions`: the GPU vertex
//! vocabulary, defined once: attribute formats, attributes at the fixed
//! locations (`blam_shade::hlsl::wgpu_layout`, by semantic), interleaved
//! layouts and how a stream steps, plus the layouts several passes share.
//! Each game's own vertex records (their layouts differ as the games'
//! vertex types do) are built from these where the pass that draws them
//! lives.

use std::hash::{Hash, Hasher};

use blam_sim::models::models::RenderModelVertex;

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
    Snorm16x2,
    Snorm16x4,
    Unorm16x2,
    Unorm16x4,
    Uint8x4,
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

/// Value seen by the shader after the PC world vertex writer stores a
/// component of TEXCOORD0 as binary16 (Reach Sapien 0x140B9F560 →
/// 0x1404FDC10). Halfway values round away from zero, including subnormals.
/// Expand back to f32 to keep the renderer's shared world/rigid layout.
pub(crate) fn world_texcoord(value: f32) -> f32 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 255) as i32 - 112;
    let mantissa = bits & 0x7f_ffff;
    let magnitude = match exponent {
        ..=-11 => return 0.0,
        -10..=0 => {
            let denormal = (mantissa | 0x80_0000) >> (1 - exponent);
            (denormal + 0x1000) >> 13
        }
        // Addition also carries a rounded significand into the exponent.
        1..=30 => ((exponent as u32) << 10) + ((mantissa + 0x1000) >> 13),
        143 if mantissa != 0 => 0x7c02 | (bits & 1),
        _ => 0x7c00,
    };
    blam_tags::math::floating_point_tools::half_to_f32(sign | magnitude as u16)
}

#[test]
fn world_uv_rounding_matches_the_mcc_vertex_writer() {
    for sign in [1.0, -1.0] {
        assert_eq!(world_texcoord(sign * (1.0 + 2f32.powi(-11))), sign * (1.0 + 2f32.powi(-10)));
        assert_eq!(world_texcoord(sign * 2f32.powi(-25)), sign * 2f32.powi(-24));
        assert_eq!(world_texcoord(sign * 65519.0), sign * 65504.0);
        assert_eq!(world_texcoord(sign * 65520.0), sign * f32::INFINITY);
    }
    assert_eq!(world_texcoord(-0.0).to_bits(), 0);
    assert_eq!(world_texcoord(-2f32.powi(-26)).to_bits(), 0);
    assert!(world_texcoord(f32::NAN).is_nan());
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

/// The skinned vertex every object part is drawn from, at the attribute
/// locations of `core::hlsl::wgpu` (by semantic): position, texcoord,
/// normal, tangent, binormal, node indices and weights, all floats: the
/// preview's own vertex. `s_skinned_vertex` declares `float4 node_indices`
/// unless `DX_VERSION == 11`, and the translated stages read it as `vec4`
/// (round 1's gate: every pass refused a `uint4` stream). 88 bytes.
pub fn skinned_layout() -> VertexLayout {
    VertexLayout {
        stride: SKINNED_STRIDE,
        attributes: vec![
            attribute("POSITION0", VertexFormat::Float32x3, 0),
            attribute("NORMAL0", VertexFormat::Float32x3, 12),
            attribute("TEXCOORD0", VertexFormat::Float32x2, 24),
            attribute("TANGENT0", VertexFormat::Float32x3, 32),
            attribute("BINORMAL0", VertexFormat::Float32x3, 44),
            attribute("BLENDINDICES0", VertexFormat::Float32x4, 56),
            attribute("BLENDWEIGHT0", VertexFormat::Float32x4, 72),
        ],
    }
}

/// Bytes of one [`skinned_layout`] vertex.
pub const SKINNED_STRIDE: u32 = 88;

/// `vertices` as [`skinned_layout`] records: each `RenderModelVertex`'s
/// fields in order, as floats (a weightless vertex stays where the tag put
/// it).
pub fn skinned_vertex_bytes(vertices: &[RenderModelVertex]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vertices.len() * SKINNED_STRIDE as usize);
    for vertex in vertices {
        let floats = vertex
            .position
            .iter()
            .chain(&vertex.normal)
            .chain(&vertex.texcoord)
            .chain(&vertex.tangent)
            .chain(&vertex.binormal)
            .chain(&vertex.node_indices)
            .chain(&vertex.node_weights);
        for value in floats {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    bytes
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
