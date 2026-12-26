//! Halo shaders as GLSL and WGSL, text only: no GPU, no tag loading.
//!
//! The games' shaders reach the preview three ways, and each has its
//! translator here:
//!
//! - [`hlsl`]: HLSL source (Halo 3, ODST, Reach and Halo 4 kits'
//!   `.hlsl_include` tags and `material_shader` sources) preprocessed,
//!   parsed and emitted as GLSL for one entry point (Ares'
//!   `shader_compiler/shader_compiler.h`, `compile_shader`).
//! - [`translate`]: the classic games' kit source, Halo CE's (MCC) `.fx`
//!   effects ([`translate::translate_halo1`]) and Halo 2's generated pixel
//!   shaders ([`translate::translate_halo2`]).
//! - [`dxbc`]: Halo 2 MCC's compiled shaders, read from the kit's
//!   executables and translated to WGSL.
//!
//! [`shader_library`] is the way in: it is asked for a pass and answers the
//! two stages with their [`interface`], kept in memory and on disk. Every
//! stage, a hand-written one too, is a [`stage::ShaderStage`] with its id.
//! [`vertex_feed`] gives a translated vertex stage its corners from a buffer.
//!
//! [`interface`] is the binding convention every translation reports and a
//! renderer binds by. [`engine_constants`] says which values an engine gives
//! its shaders and how long each stays the same, and [`uniform_writer`] puts
//! values into a block. [`shader_compiler`] holds what the games' tools do
//! around the compile (Ares `shader_compiler/`): which entry points and
//! defines a pass compiles with, where its includes come from, and the
//! pass text the stages are put together into. Kit source is read through
//! [`shader_library::ShaderSources`], which the host implements, so nothing
//! here loads tags.
//!
//! The crate sits on blam-tags alone. blam-sim asks the library for a level's
//! passes while it loads; the renderer hands the stages to the GPU.

pub mod dxbc;
pub mod engine_constants;
pub mod hlsl;
pub mod interface;
pub mod link_dx9;
pub mod shader_compiler;
pub mod shader_library;
pub mod stage;
pub mod translate;
pub mod uniform_writer;
pub mod vertex_feed;

/// Which translator this is: a hash of this crate's sources and manifest,
/// made by `build.rs`. This is independent of the host and its GPU driver.
pub const TRANSLATOR_VERSION: u64 = match u64::from_str_radix(env!("BLAM_SHADE_TRANSLATOR_VERSION"), 10) {
    Ok(version) => version,
    Err(_) => panic!("build.rs writes a decimal number"),
};
