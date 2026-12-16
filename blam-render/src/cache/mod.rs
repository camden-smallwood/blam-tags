//! Ares `cache/texture_cache` and `cache/geometry_cache`: the budgeted texture and mesh caches.
//!
//! GPU resources shared above any one view: textures, meshes, shaders,
//! pipelines and samplers under one budget (an `Arc<Mutex<..>>` in the
//! host's state).

pub mod cache_budget;
pub mod geometry_cache;
pub mod texture_cache;
pub mod texture_cache_burst_tags;

pub use cache_budget::Budget;
pub use geometry_cache::MeshCache;
pub use crate::rasterizer::rasterizer_shader_definitions::ShaderCache;
pub use texture_cache::TextureCache;

use crate::rasterizer::{PipelineCache, SamplerCache};

/// Every cache a frame draws from.
pub struct ResourceCaches {
    pub textures: TextureCache,
    pub meshes: MeshCache,
    pub shaders: ShaderCache,
    pub pipelines: PipelineCache,
    pub samplers: SamplerCache,
    pub budget: Budget,
}
