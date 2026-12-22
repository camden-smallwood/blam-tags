//! What a constant of a Halo 3 to Halo 2 Anniversary shader can hold, and the
//! names the translated stages give two things of the engine's.

/// A constant's value.
#[derive(Debug, Clone, PartialEq)]
pub enum Gen3Value {
    Floats([f32; 4]),
    Integer(i32),
    /// A `float4[n]` uniform, as Halo 4's `ps_material_shader_transforms`.
    FloatArray(Vec<[f32; 4]>),
}

/// The sampler a pass reads the scene behind it through.
pub const SCENE_LDR_TEXTURE: &str = "GlobalTexture_scene_ldr_texture";

/// The block member a translated pixel stage reads a texture's sampler LOD
/// bias from: `<texture>_lod_bias` (`TranslateOptions::lod_bias`).
pub const LOD_BIAS_SUFFIX: &str = "_lod_bias";
