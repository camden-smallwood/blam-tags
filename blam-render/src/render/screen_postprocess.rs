//! Ares `render/screen_postprocess`: the view's tone map and its blit into a host's pass, and the held picture a
//! reloading view keeps painting.

use crate::rasterizer::rasterizer_textures::GpuTexture;

/// The tone map (HDR → sRGB-encoded LDR, GL row order) and the blits into a host's pass (gamma or sRGB
/// surface), on a full-screen triangle; one module with the view's synthetic scene
/// (`views::render_view::SYNTHETIC_WGSL`).
pub const SCREEN_WGSL: &str = r"
struct ScreenOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_screen(@builtin(vertex_index) v: u32) -> ScreenOut {
    let x = f32((v << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(v & 2u) * 2.0 - 1.0;
    var out: ScreenOut;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    // The LDR is in GL row order (every pass of the renderer turns y, so
    // row 0 is the bottom of the picture): the top of the screen reads its
    // last row.
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 + y * 0.5);
    return out;
}

@group(0) @binding(0) var hdr: texture_2d<f32>;

fn srgb_encode(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn srgb_decode(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

@fragment
fn fs_tonemap(in: ScreenOut) -> @location(0) vec4<f32> {
    // The synthetic scene draws unturned; its LDR is written in GL row
    // order like every frame's, for the blit to turn back.
    let size = vec2<i32>(textureDimensions(hdr));
    let at = vec2<i32>(in.position.xy);
    let c = textureLoad(hdr, vec2<i32>(at.x, size.y - 1 - at.y), 0).rgb;
    let mapped = c / (vec3<f32>(1.0) + c);
    return vec4<f32>(srgb_encode(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0))), 1.0);
}

@group(0) @binding(0) var ldr: texture_2d<f32>;
@group(0) @binding(1) var ldr_sampler: sampler;

@fragment
fn fs_blit_gamma(in: ScreenOut) -> @location(0) vec4<f32> {
    return vec4<f32>(textureSample(ldr, ldr_sampler, in.uv).rgb, 1.0);
}

@fragment
fn fs_blit_linear(in: ScreenOut) -> @location(0) vec4<f32> {
    return vec4<f32>(srgb_decode(textureSample(ldr, ldr_sampler, in.uv).rgb), 1.0);
}
";

/// A copy of a view's last shown picture and the bind group that blits it: painted in place of the loading card
/// until a reloaded level's gate opens.
pub struct HeldPicture {
    pub texture: GpuTexture,
    pub group: wgpu::BindGroup,
}
