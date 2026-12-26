//! HLSL as GLSL.
//!
//! Halo 3's kit ships its shaders as source in `.hlsl_include` tags. They are
//! read from the user's kit and translated when needed, so no shader source
//! lives in this repo. The source leans on everything a real compiler offers:
//! pasted macros, overloads, implicit truncation and promotion, structs that
//! pair a sampler with a texture, row-major matrices. So this is a small
//! compiler rather than a text rewrite: [`pre`] preprocesses to tokens,
//! [`parse`] builds a tree, and [`emit`] types it and writes GLSL for what one
//! entry point reaches.

pub(crate) mod atomics;
mod early_returns;
pub mod emit;
mod known_indices;
pub mod parse;
pub mod pre;
pub mod wgpu_layout;
#[cfg(any(test, feature = "naga-check"))]
pub mod naga_check;

/// Serde for an `Arc<str>` (the crate's serde has no `rc` feature): as a
/// string. A translation kept on disk (the shader translation cache) holds
/// type names this way.
pub mod serde_arc_str {
    use std::sync::Arc;

    pub fn serialize<S: serde::Serializer>(value: &Arc<str>, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(value)
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Arc<str>, D::Error> {
        let text: String = serde::Deserialize::deserialize(deserializer)?;
        Ok(Arc::from(text))
    }
}

/// Serde for a wgpu stage's textures, `(name, kind, GLSL texture type)`:
/// the type is the kind's ([`wgpu_layout::glsl_texture_type`]) or a stencil's
/// ([`wgpu_layout::STENCIL_TEXTURE`]), so the name, the kind and which of the
/// two are kept.
pub mod serde_binding_textures {
    use super::wgpu_layout::{STENCIL_TEXTURE, glsl_texture_type};
    use crate::interface::TextureKind;

    pub fn serialize<S: serde::Serializer>(value: &[(String, TextureKind, &'static str)], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(value.iter().map(|(name, kind, ty)| (name, kind, *ty == STENCIL_TEXTURE)))
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Vec<(String, TextureKind, &'static str)>, D::Error> {
        let kept: Vec<(String, TextureKind, bool)> = serde::Deserialize::deserialize(deserializer)?;
        Ok(kept.into_iter().map(|(name, kind, is_stencil)| { let ty = if is_stencil { STENCIL_TEXTURE } else { glsl_texture_type(kind) }; (name, kind, ty) }).collect())
    }
}
