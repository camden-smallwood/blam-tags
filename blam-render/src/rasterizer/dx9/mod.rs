//! The DX9 pipeline Halo CE and Halo 2 draw through: the vertex stages that
//! feed a shader's passes. The passes themselves are
//! `render_methods::render_method_submit_dx9`; the shadow pass
//! `render::render_lightmap_shadows_dx9`; what a frame draws
//! `render::render_objects_dx9`.

pub mod compile_vertex_shaders;
