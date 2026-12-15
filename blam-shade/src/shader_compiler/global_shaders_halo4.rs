//! Halo 4's explicit shaders as passes (Ares
//! `rasterizer/rasterizer_global_shaders.cpp`): explicit shaders 187's and
//! 204's light techniques over a full-screen triangle. Which explicit shader
//! a pass reads is the load's (`rasterizer_globals`).

use crate::hlsl::emit::Stage;
use crate::hlsl::parse::Program;
use crate::shader_compiler::material_shader_halo4::{SCREEN_VERTEX, translate_technique};
use crate::shader_compiler::shader_compiler_gen3::Gen3Pass;

/// A technique's `tiny_position` pixel shader over a full-screen triangle.
pub fn h4_light_pass(
    program: &Program,
    technique: usize,
) -> Result<Gen3Pass, String> {
    let pixel = translate_technique(
        program,
        technique,
        "tiny_position",
        Stage::Pixel,
    )?;
    Ok(Gen3Pass {
        fullscreen: true,
        vertex: SCREEN_VERTEX.to_owned(),
        pixel: pixel.source,
        uniforms: pixel.uniforms,
        textures: pixel.textures,
    })
}
