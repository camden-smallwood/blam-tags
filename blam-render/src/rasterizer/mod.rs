//! Ares `rasterizer/`: the device the host hands in (Device, Queue, Adapter — no egui here), textures, render targets, one `rasterizer_states` (wgpu folds blend, depth and raster state into the pipeline), samplers, vertex definitions, global shaders, the shader/pipeline cache (compiling material descriptions through blam-shade), stipple and occlusion queries.

pub mod dx9;
pub mod rasterizer_occlusion_queries;
