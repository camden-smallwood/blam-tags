//! Ares `rasterizer/`: the device the host hands in (Device, Queue, Adapter — no egui here), textures, render targets, one `rasterizer_states` (wgpu folds blend, depth and raster state into the pipeline) with the pipeline cache, the list of pipelines kept from run to run, the bind group layouts of a mesh pass (`rasterizer_constants`), samplers, vertex definitions, stencil modes, stipple and occlusion queries.
//!
//! Clip space follows OpenGL (`FrontFace::Cw`), depth is reversed.

pub mod pipeline_list;
#[allow(clippy::module_inception)] // Ares' own file name inside its folder
pub mod rasterizer;
pub mod rasterizer_constants;
pub mod rasterizer_dynamic_buffer;
pub mod rasterizer_errors;
pub mod rasterizer_occlusion_queries;
pub mod rasterizer_readback;
pub mod rasterizer_render_targets;
pub mod rasterizer_sampler_state_cache;
pub(crate) mod rasterizer_shader_modules;
pub mod rasterizer_states;
pub mod rasterizer_stencil_modes;
pub mod rasterizer_stipple_halo3;
pub mod rasterizer_stipple_odst;
pub mod rasterizer_stipple_reach;
pub mod rasterizer_textures;
pub mod rasterizer_vertex_definitions;
pub mod rasterizer_wgsl;
#[cfg(test)]
mod rasterizer_equal_depth_tests;

pub use rasterizer::Gpu;
pub use rasterizer_errors::{CreateError, create, with_error_scope};
pub use rasterizer_readback::ReadbackRing;
#[cfg(any(test, feature = "test-support"))]
pub use rasterizer_readback::{read_back_hdr, read_back_rgba8, read_back_rgba16f, unpack_rg11b10};
pub use rasterizer_render_targets::{DEPTH_CLEAR, DEPTH_COMPARE, DEPTH_FORMAT, SceneTargets};
pub use rasterizer_sampler_state_cache::{Filter, SamplerCache, SamplerState};
pub use rasterizer_states::{
    BlendKey, CompareKey, CullKey, DepthBiasKey, PassState, PipelineCache, PipelineDesc, PipelineKey, PipelineState, PolygonKey, StencilKey, TargetSetId,
    VertexLayoutId,
};
pub use rasterizer_textures::GpuTexture;
