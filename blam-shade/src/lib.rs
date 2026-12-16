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
//!   shaders ([`translate::translate_halo2`]), and the disk cache of
//!   translations.
//! - [`dxbc`]: Halo 2 MCC's compiled shaders, read from the kit's
//!   executables and translated to WGSL.
//!
//! [`interface`] is the binding convention every translation reports and a
//! renderer binds by. [`shader_compiler`] holds what the games' tools do
//! around the compile (Ares `shader_compiler/`): which entry points and
//! defines a pass compiles with, where its includes come from, and the
//! pass text the stages are put together into. Kit source is read through
//! [`ShaderSources`], which the host implements, so nothing here loads tags.
//!
//! The crate sits on blam-tags alone; blam-sim never depends on it (the
//! load produces material descriptions; the renderer compiles them here).

pub mod dxbc;
pub mod hlsl;
pub mod interface;
pub mod link_dx9;
pub mod shader_compiler;
pub mod translate;

pub use shader_compiler::shader_sources::ShaderSources;
