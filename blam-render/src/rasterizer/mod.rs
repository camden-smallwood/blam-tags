//! Ares `rasterizer/`: the device the host hands in (Device, Queue, Adapter — no egui here), textures, render targets, one `rasterizer_states` (wgpu folds blend, depth and raster state into the pipeline), samplers, vertex definitions, global shaders, the shader/pipeline cache (compiling material descriptions through blam-shade), stipple and occlusion queries.
//!
//! Clip space follows OpenGL (`FrontFace::Cw`), depth is reversed.

pub mod dx9;
pub mod hlsl_constant_mapping_gen3;
pub mod hlsl_constant_mapping_halo4;
#[allow(clippy::module_inception)] // Ares' own file name inside its folder
pub mod rasterizer;
pub mod rasterizer_constants;
pub mod rasterizer_dynamic_buffer;
pub mod rasterizer_errors;
pub mod rasterizer_occlusion_queries;
pub mod rasterizer_readback;
pub mod rasterizer_render_targets;
pub mod rasterizer_sampler_state_cache;
pub mod rasterizer_shader_definitions;
pub mod rasterizer_shader_definitions_dx9;
pub mod rasterizer_shader_definitions_gen3;
pub mod rasterizer_shader_definitions_halo1;
pub mod rasterizer_shader_definitions_halo2;
pub mod rasterizer_shader_definitions_halo4;
pub mod rasterizer_shader_definitions_odst;
pub mod rasterizer_shader_definitions_reach;
pub mod rasterizer_shader_include;
pub mod rasterizer_states;
pub mod rasterizer_stipple_halo3;
pub mod rasterizer_stipple_odst;
pub mod rasterizer_stipple_reach;
pub mod rasterizer_textures;
pub mod rasterizer_vertex_definitions;

pub use rasterizer::Gpu;
pub use rasterizer_dynamic_buffer::FrameUniforms;
pub use rasterizer_errors::{UploadError, with_error_scope};
#[cfg(any(test, feature = "test-support"))]
pub use rasterizer_readback::{read_back_hdr, read_back_rgba8, read_back_rgba16f, unpack_rg11b10};
#[cfg(any(test, feature = "test-support"))]
pub use rasterizer_render_targets::TargetPool;
pub use rasterizer_render_targets::{DEPTH_CLEAR, DEPTH_COMPARE, DEPTH_FORMAT, SceneTargets};
pub use rasterizer_sampler_state_cache::{Filter, SamplerCache, SamplerState};
#[cfg(any(test, feature = "test-support"))]
pub use rasterizer_states::PolygonKey;
pub use rasterizer_states::{
    BlendKey, CompareKey, CullKey, DepthBiasKey, PassState, PipelineCache, PipelineDesc, PipelineKey, PipelineState,
    ShaderId, StencilKey, TargetSetId, VertexLayoutId,
};
pub use rasterizer_textures::{GpuTexture, TextureKind, TextureUpload, upload_texture};
