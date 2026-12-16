//! What the games' tools do around a shader compile (Ares
//! `shader_compiler/`): the entry points and defines a pass compiles with,
//! where its includes come from, and the pass text its translated stages
//! are put together into. Text only: compiling the text for a GPU is the
//! renderer's.

pub mod shader_sources;
pub mod shader_compiler_gen3;
pub mod shader_compile_gen3;
pub mod shader_prewarm_gen3;
pub mod shader_define_gen3;
pub mod shader_include_gen3;
pub mod material_shader_halo4;
pub mod global_shaders_halo4;
pub mod global_shaders_reach;
