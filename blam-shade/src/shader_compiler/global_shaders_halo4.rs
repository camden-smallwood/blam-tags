//! Halo 4's explicit shaders as passes (Ares
//! `rasterizer/rasterizer_global_shaders.cpp`): explicit shaders 187's and
//! 204's light techniques over a full-screen triangle, and explicit shader
//! 46's lens flare pass. Which explicit shader a pass reads is the load's
//! (`rasterizer_globals`).

use crate::hlsl::emit::Stage;
use crate::hlsl::parse::Program;
use crate::shader_compiler::material_shader_halo4::{SCREEN_VERTEX, translate_technique};
use crate::shader_compiler::shader_compiler_gen3::{Gen3Pass, pass_of};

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

/// `rasterizer_globals`' explicit shader 46, `lens_flare`, whose one
/// technique's `screen` pass draws every reflection.
pub const LENS_FLARE: usize = 46;

/// The lens flare pass: technique 0's `screen` pass of explicit shader 46's
/// vertex and pixel programs (usually the one effect), skinned up to `bones`.
pub fn h4_flare_pass(vertex_program: &Program, pixel_program: &Program, bones: usize) -> Result<Gen3Pass, String> {
    let vertex = translate_technique(vertex_program, 0, "screen", Stage::Vertex)?;
    let pixel = translate_technique(pixel_program, 0, "screen", Stage::Pixel)?;
    Ok(pass_of(vertex, pixel, bones))
}
