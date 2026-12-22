//! Ares `cache/texture_cache` and `cache/geometry_cache`: the budgeted texture and mesh caches.
//!
//! GPU resources shared above any one view: textures, meshes, pipelines and
//! samplers under one budget (`ResourceCaches`, one per device, in the
//! host). `texture_table` says where a texture's pixels come from; the
//! caches hold what is on the GPU.

pub mod cache_budget;
pub mod geometry_cache;
pub mod texture_cache;
pub mod texture_table;

pub use cache_budget::{Budget, HeldBytes, Released, ResourceCaches};
pub use geometry_cache::MeshCache;
pub use texture_cache::TextureCache;
