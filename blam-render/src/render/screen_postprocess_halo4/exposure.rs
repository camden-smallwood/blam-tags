//! Halo 4's and Halo 2 Anniversary multiplayer's exposure surface: the
//! `exposure_downsample` stage over the bloom's mini surface (the game's
//! reading of it, and the meter that moves the exposure, are
//! [`camera_fx_settings_halo4`](blam_sim::render::camera_fx_settings_halo4)).

use std::sync::Arc;

use crate::rasterizer::rasterizer_shader_definitions::{ShaderStage, StageSource};
use crate::render::render_scene::DrawableTags;
use crate::render::render_stages::TargetRef;
use crate::render::{PassFilter, Select, StageDesc, StageKind, TargetSet};

/// Halo 4's and H2AMP's `shaders\default_bitmaps\bitmaps\auto_exposure_
/// weight` (rasterizer globals default bitmap 7 in both kits), 18 × 10,
/// its green channel (grey: r = g = b), rows top first. The two kits' are
/// identical; Halo 3's differs.
pub const H4_EXPOSURE_WEIGHTS: [u8; 180] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 2, 8, 22, 38, 58, 75, 84, 84, 75, 58, 38, 22, 8, 2, 0, 0,
    0, 0, 5, 16, 35, 61, 88, 111, 126, 126, 111, 88, 61, 35, 16, 4, 0, 0,
    0, 2, 10, 25, 51, 85, 125, 157, 176, 176, 157, 125, 85, 51, 25, 8, 2, 0,
    0, 3, 13, 35, 67, 111, 158, 199, 221, 221, 199, 158, 111, 67, 35, 13, 2, 0,
    1, 4, 17, 41, 80, 130, 186, 229, 255, 255, 229, 186, 130, 80, 41, 17, 3, 0,
    1, 5, 17, 43, 83, 135, 192, 239, 255, 255, 239, 192, 135, 83, 43, 17, 4, 0,
    1, 3, 15, 36, 71, 117, 164, 206, 229, 229, 206, 164, 117, 71, 36, 15, 3, 0,
    0, 2, 8, 25, 50, 84, 120, 152, 169, 169, 152, 120, 84, 50, 25, 8, 2, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// The exposure stage's name; the frame holds one, swapped per view for
/// the camera cluster's sensitivity ([`h4_exposure_stage`]).
pub const H4_EXPOSURE_STAGE: &str = "halo4 exposure";


/// The exposure stage (35 `exposure_downsample`, module doc): from the
/// bloom's mini surface `mini` into the 1 × 1 `exposure` target, at the
/// camera fx's `sensitivity`. Our targets hold the picture bottom row
/// first (the renderer's y = −y), so the weight bitmap, whose row 0 is the
/// top of the screen in the game's texture coordinate, is read at
/// `(u, 1 − v)` against the mini's `(u, v)`.
pub fn h4_exposure_stage(sensitivity: f32, mini: TargetRef, exposure: TargetRef) -> (StageDesc, ShaderStage) {
    let shader = exposure_shader(sensitivity);
    let stage = StageDesc {
        name: H4_EXPOSURE_STAGE,
        kind: StageKind::FullScreen(shader.id()),
        targets: TargetSet { color: vec![exposure], depth: None, inputs: vec![mini] },
        select: Select { tags: DrawableTags(0), pass: PassFilter::All },
        ..StageDesc::default()
    };
    (stage, shader)
}

fn wgsl_float(x: f32) -> String {
    if x.is_finite() { format!("{x:?}") } else { "0.0".to_owned() }
}

/// [`h4_exposure_stage`]'s shader.
fn exposure_shader(sensitivity: f32) -> ShaderStage {
    use std::fmt::Write as _;
    let mut weights = String::new();
    for (i, w) in H4_EXPOSURE_WEIGHTS.iter().enumerate() {
        if i > 0 {
            weights.push(',');
        }
        let _ = write!(weights, "{w}.0");
    }
    let source = format!(
        r#"@group(0) @binding(0) var input0: texture_2d<f32>;

// A clamped bilinear read at a D3D texture coordinate.
fn bilinear(t: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {{
    let size = vec2<i32>(textureDimensions(t));
    let p = uv * vec2<f32>(size) - vec2<f32>(0.5);
    let base = floor(p);
    let f = p - base;
    let i0 = vec2<i32>(base);
    let hi = size - vec2<i32>(1);
    let a = textureLoad(t, clamp(i0, vec2<i32>(0), hi), 0);
    let b = textureLoad(t, clamp(i0 + vec2<i32>(1, 0), vec2<i32>(0), hi), 0);
    let c = textureLoad(t, clamp(i0 + vec2<i32>(0, 1), vec2<i32>(0), hi), 0);
    let d = textureLoad(t, clamp(i0 + vec2<i32>(1, 1), vec2<i32>(0), hi), 0);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}}

var<private> weights: array<f32, 180> = array<f32, 180>({weights});
fn weight_texel(i: vec2<i32>) -> f32 {{
    let c = clamp(i, vec2<i32>(0), vec2<i32>(17, 9));
    return weights[c.x + c.y * 18] / 255.0;
}}
// The 18 x 10 weight bitmap read bilinearly at `uv`, clamped.
fn weight_at(uv: vec2<f32>) -> f32 {{
    let b = uv * vec2<f32>(18.0, 10.0) - vec2<f32>(0.5);
    let i = vec2<i32>(floor(b));
    let f = b - floor(b);
    let top = mix(weight_texel(i), weight_texel(i + vec2<i32>(1, 0)), f.x);
    let bottom = mix(weight_texel(i + vec2<i32>(0, 1)), weight_texel(i + vec2<i32>(1, 1)), f.x);
    return mix(top, bottom, f.y);
}}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    var average = vec3<f32>(0.0);
    for (var x = -11; x <= 11; x += 2) {{
        for (var y = -7; y <= 7; y += 2) {{
            let at = vec2<f32>(0.5) + vec2<f32>(f32(x) / 24.0, f32(y) / 16.0);
            let weight = weight_at(vec2<f32>(at.x, 1.0 - at.y));
            let intensity = dot(bilinear(input0, at).rgb, vec3<f32>(0.3086, 0.6094, 0.0820));
            average += weight * vec3<f32>(log2(0.00001 + intensity), intensity, 1.0);
        }}
    }}
    let mean = average.xy / average.z;
    let log_of_mean = log2(0.00001 + mean.y);
    let s = {sensitivity};
    let v = log_of_mean * s + mean.x * (1.0 - s);
    return vec4<f32>(v);
}}
"#,
        sensitivity = wgsl_float(sensitivity),
    );
    ShaderStage { label: "halo4 exposure", source: StageSource::Wgsl(Arc::from(source)), entry: "fs_main".to_owned() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_exposure_shader_validates() {
        let (stage, shader) = h4_exposure_stage(0.0, TargetRef::Frame(5), TargetRef::Frame(9));
        let StageSource::Wgsl(source) = &shader.source else { panic!("wgsl") };
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("valid");
        assert_eq!(stage.name, H4_EXPOSURE_STAGE);
        assert_eq!(stage.targets.inputs, vec![TargetRef::Frame(5)]);
        assert_ne!(exposure_shader(0.3).id(), shader.id());
        assert_eq!(H4_EXPOSURE_WEIGHTS[5 * 18 + 8], 255);
    }

    /// `calculate_new_value`'s movement: relative, the step is `(t − e) ·
    /// blend`, never past `maximum change`; absolute, the whole way up to
    /// it. The must-disagree case: Halo 3's rule (`min(blend, |e − t|·0.05)`
}
