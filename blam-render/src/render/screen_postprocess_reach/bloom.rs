//! Reach's bloom chain (stage 17 of its level frame; Ares `render/screen_postprocess`, Reach): the bloom levels'
//! curve, blurs and adds, and the exposure meter's weights. Halo 4 shares the bloom: this is `_reach` (the
//! earlier game). The level frame that runs it is `render::views::render_player_view_reach`.

use std::sync::Arc;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::render::render_instance::DrawableTags;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::TargetDesc;
use crate::render::render_stages::TargetSet;
use crate::render::views::render_player_view_reach::{BLOOM_MINI, BLOOM_MINI2, BLOOM_MINI_SIZE, BLOOM_SMALL, BLOOM_SMALL2, BLOOM_SMALL_SIZE, BLOOM_TINY, BLOOM_TINY2, BLOOM_TINY_SIZE, EXPOSURE_TARGET};

// ---------------------------------------------------------------------------
// Bloom (stage 17)

/// The level the composite adds: `aux_small2`.
pub const BLOOM_RESULT: TargetRef = BLOOM_SMALL2;

/// What Reach's bloom reads of the camera effects (`sub_140841B00` hands
/// its passes the curve's two scales and each level's colour × the
/// intensity): Reach's `highlight bloom{bloom point}` is the curve's
/// `scale.x`, `inherent bloom` its `scale.y` (1-reach-level.md section 7).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachBloomSettings {
    pub highlight: f32,
    pub inherent: f32,
    pub intensity: f32,
    /// Large, medium, small.
    pub colors: [[f32; 3]; 3],
    /// `m_auto_exposure_sensitivity`, the exposure surface's
    /// `ps_postprocess_scale.x` ([`exposure_shader`]).
    pub exposure_sensitivity: f32,
}

impl ReachBloomSettings {
    /// From the camera effects a view holds (Reach's chain, its palette
    /// bloom override by Reach's rule).
    pub fn from_camera_fx(values: &blam_sim::render::camera_fx_settings::CameraFxValues) -> Self {
        Self { highlight: values.bloom_point, inherent: values.bloom_inherent, intensity: values.bloom_intensity, colors: values.bloom_colors, exposure_sensitivity: values.exposure_sensitivity }
    }

    /// A level's colour × the intensity, as the passes take it.
    pub fn scaled(&self, level: usize) -> [f32; 4] {
        let c = self.colors[level.min(2)];
        [c[0] * self.intensity, c[1] * self.intensity, c[2] * self.intensity, 1.0]
    }
}

impl Default for ReachBloomSettings {
    /// `globals\defaults\default.camera_fx_settings`, as the GL preview's
    /// `reach::bloom` holds it: highlight 0.1, inherent 0, intensity 0.3,
    /// large black, medium 0.2406, small white.
    fn default() -> Self {
        Self { highlight: 0.1, inherent: 0.0, intensity: 0.3, colors: [[0.0; 3], [0.240_627_5; 3], [1.0; 3]], exposure_sensitivity: 0.4 }
    }
}

/// The bloom chain as full-screen stages and the shaders they name.
#[derive(Debug, Clone)]
pub struct ReachBloomChain {
    pub stages: Vec<StageDesc>,
    pub shaders: Vec<ShaderStage>,
}

/// The CPU twin of the curve pass (159 `downsample_2x2_block_bloom`, M
/// `0x14184DBB0`, the GL preview's pass 1): the averaged lit sample
/// saturated, × 8 (the target holds light three stops down), its luma `I`,
/// `c · (highlight · I + inherent)` with `I` in alpha, a quarter, at most 8.
#[cfg(test)]
pub fn bloom_curve(sample: [f32; 4], highlight: f32, inherent: f32) -> [f32; 4] {
    let c = [0, 1, 2].map(|i| sample[i].clamp(0.0, 1.0) * 8.0);
    let intensity = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
    let k = highlight * intensity + inherent;
    [(c[0] * k * 0.25).min(8.0), (c[1] * k * 0.25).min(8.0), (c[2] * k * 0.25).min(8.0), (intensity * 0.25).min(8.0)]
}

/// The passes' shared WGSL: input 0 (and 1) read by texel with clamping, a
/// bilinear sample at a D3D texture coordinate (origin top left, as wgpu's
/// pixels; the game samples every level linear and clamped).
const BLOOM_HEADER: &str = r#"
@group(0) @binding(0) var input0: texture_2d<f32>;

fn bilinear0(uv: vec2<f32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(input0));
    let p = uv * vec2<f32>(size) - vec2<f32>(0.5);
    let base = floor(p);
    let f = p - base;
    let i0 = vec2<i32>(base);
    let hi = size - vec2<i32>(1);
    let a = textureLoad(input0, clamp(i0, vec2<i32>(0), hi), 0);
    let b = textureLoad(input0, clamp(i0 + vec2<i32>(1, 0), vec2<i32>(0), hi), 0);
    let c = textureLoad(input0, clamp(i0 + vec2<i32>(0, 1), vec2<i32>(0), hi), 0);
    let d = textureLoad(input0, clamp(i0 + vec2<i32>(1, 1), vec2<i32>(0), hi), 0);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

fn texel0() -> vec2<f32> {
    return vec2<f32>(1.0) / vec2<f32>(textureDimensions(input0));
}
"#;

const BLOOM_SECOND_INPUT: &str = r#"
@group(0) @binding(1) var input1: texture_2d<f32>;

fn bilinear1(uv: vec2<f32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(input1));
    let p = uv * vec2<f32>(size) - vec2<f32>(0.5);
    let base = floor(p);
    let f = p - base;
    let i0 = vec2<i32>(base);
    let hi = size - vec2<i32>(1);
    let a = textureLoad(input1, clamp(i0, vec2<i32>(0), hi), 0);
    let b = textureLoad(input1, clamp(i0 + vec2<i32>(1, 0), vec2<i32>(0), hi), 0);
    let c = textureLoad(input1, clamp(i0 + vec2<i32>(0, 1), vec2<i32>(0), hi), 0);
    let d = textureLoad(input1, clamp(i0 + vec2<i32>(1, 1), vec2<i32>(0), hi), 0);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
"#;

/// `x` as a WGSL float literal that reads back the same `f32`.
fn wgsl_float(x: f32) -> String {
    if x.is_finite() { format!("{x:?}") } else { "0.0".to_owned() }
}

fn wgsl_vec4(v: [f32; 4]) -> String {
    format!("vec4<f32>({}, {}, {}, {})", wgsl_float(v[0]), wgsl_float(v[1]), wgsl_float(v[2]), wgsl_float(v[3]))
}

/// One pass of the chain into a target of `size`: its fragment body after
/// the header (`uv` is the pixel's texture coordinate in the target).
fn bloom_shader(label: &'static str, size: [u32; 2], second: bool, body: &str) -> ShaderStage {
    let source = format!(
        "{BLOOM_HEADER}{second}\n@fragment\nfn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{\n    let uv = frag.xy / vec2<f32>({w}, {h});\n{body}\n}}\n",
        second = if second { BLOOM_SECOND_INPUT } else { "" },
        w = wgsl_float(size[0] as f32),
        h = wgsl_float(size[1] as f32),
    );
    ShaderStage { label, source: StageSource::Wgsl(Arc::from(source)), entry: "fs_main".to_owned() }
}

/// 29 `downsample_2x2` into `accum_LDR_temp`, 159's curve into
/// `aux_bloom_tmp` (¼) and 51 `copy` into `aux_small`, folded into one
/// pass: the quarter-size level's texel `q` is the curve of the 4×4 block
/// of the lit target its two bilinear halvings average, and `aux_small`
/// samples that level bilinearly at its own texture coordinate.
fn curve_shader(settings: &ReachBloomSettings) -> ShaderStage {
    let body = format!(
        r#"    let size = vec2<i32>(textureDimensions(input0));
    let quarter = max(size / vec2<i32>(4), vec2<i32>(1));
    let p = uv * vec2<f32>(quarter) - vec2<f32>(0.5);
    let base = floor(p);
    let f = p - base;
    let q = vec2<i32>(base);
    let a = curve_at(q, quarter, size);
    let b = curve_at(q + vec2<i32>(1, 0), quarter, size);
    let c = curve_at(q + vec2<i32>(0, 1), quarter, size);
    let d = curve_at(q + vec2<i32>(1, 1), quarter, size);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}}

fn curve_at(q: vec2<i32>, quarter: vec2<i32>, size: vec2<i32>) -> vec4<f32> {{
    let at = clamp(q, vec2<i32>(0), quarter - vec2<i32>(1)) * 4;
    var sum = vec4<f32>(0.0);
    for (var y = 0; y < 4; y++) {{
        for (var x = 0; x < 4; x++) {{
            sum += textureLoad(input0, clamp(at + vec2<i32>(x, y), vec2<i32>(0), size - vec2<i32>(1)), 0);
        }}
    }}
    let s = clamp(sum / 16.0, vec4<f32>(0.0), vec4<f32>(1.0));
    let c = s.rgb * 8.0;
    let intensity = dot(c, vec3<f32>(0.299, 0.587, 0.114));
    let bloom = c * ({highlight} * intensity + {inherent});
    return min(vec4<f32>(bloom, intensity) * 0.25, vec4<f32>(8.0));"#,
        highlight = wgsl_float(settings.highlight),
        inherent = wgsl_float(settings.inherent),
    );
    bloom_shader("reach bloom curve", BLOOM_SMALL_SIZE, false, &body)
}

/// 49 `downsample_4x4_gaussian`: sixteen bilinear taps at ±1 and ±3
/// source texels (an 8×8 box), × 8, `min(a/4, 8)/32`.
fn gaussian_shader(size: [u32; 2]) -> ShaderStage {
    let body = r#"    let t = texel0();
    var a = vec4<f32>(1e-8);
    for (var y = -3; y <= 3; y += 2) {
        for (var x = -3; x <= 3; x += 2) {
            a += bilinear0(uv + vec2<f32>(f32(x), f32(y)) * t) * 8.0;
        }
    }
    return min(a * 0.25, vec4<f32>(8.0)) * 0.03125;"#;
    bloom_shader("reach bloom gaussian", size, false, body)
}

/// 11 `blur_11_horizontal` (`gaussian_blur_fixed`'s first pass): five
/// bilinear taps across at −4.1, −2.3, −0.5, 1.3, 3.1 texels and half a
/// texel down (the kit's `offset[5]`, D3D's y), weights 10, 120, 252, 120,
/// 10 over 512, × 8, `min(4c, 8)/32`.
fn horizontal_shader(size: [u32; 2]) -> ShaderStage {
    let body = r#"    let t = texel0();
    let a = 80.0 * bilinear0(uv + vec2<f32>(-4.1, 0.5) * t) + 960.0 * bilinear0(uv + vec2<f32>(-2.3, 0.5) * t)
        + 2016.0 * bilinear0(uv + vec2<f32>(-0.5, 0.5) * t) + 960.0 * bilinear0(uv + vec2<f32>(1.3, 0.5) * t)
        + 80.0 * bilinear0(uv + vec2<f32>(3.1, 0.5) * t);
    return min(a * 0.0078125, vec4<f32>(8.0)) * 0.03125;"#;
    bloom_shader("reach bloom across", size, false, body)
}

/// 34 `kernel_5` (the second pass): five bilinear taps down at −4.1, −2.3,
/// −0.5, 1.3, 3.1 texels and half a texel right, the same weights, × 8,
/// × `scale`, `min(4c, 8)/32`.
fn kernel5_shader(size: [u32; 2], scale: [f32; 4]) -> ShaderStage {
    let body = format!(
        r#"    let t = texel0();
    let a = 8.0 * (0.01953125 * bilinear0(uv + vec2<f32>(0.5, -4.1) * t) + 0.234375 * bilinear0(uv + vec2<f32>(0.5, -2.3) * t)
        + 0.4921875 * bilinear0(uv + vec2<f32>(0.5, -0.5) * t) + 0.234375 * bilinear0(uv + vec2<f32>(0.5, 1.3) * t)
        + 0.01953125 * bilinear0(uv + vec2<f32>(0.5, 3.1) * t));
    return min(a * {scale} * 4.0, vec4<f32>(8.0)) * 0.03125;"#,
        scale = wgsl_vec4(scale),
    );
    bloom_shader("reach bloom down", size, false, &body)
}

/// 66 `bloom_add_alpha1`: `scale · 8·original + 8·added`, alpha 1,
/// `min(4c, 8)/32`.
fn add_alpha1_shader(size: [u32; 2], scale: [f32; 4]) -> ShaderStage {
    let body = format!(
        r#"    let rgb = {scale}.rgb * 8.0 * bilinear0(uv).rgb + 8.0 * bilinear1(uv).rgb;
    return min(vec4<f32>(rgb, 1.0) * 4.0, vec4<f32>(8.0)) / 32.0;"#,
        scale = wgsl_vec4(scale),
    );
    bloom_shader("reach bloom add alpha1", size, true, &body)
}

/// 10 `add` as MCC runs it (the GL preview's pass 7): `scale · 8·original
/// · 8·added.a + 8·added`, alpha `32·added.a`, `min(·, 8)/32`.
fn add_shader(size: [u32; 2], scale: [f32; 4]) -> ShaderStage {
    let body = format!(
        r#"    let b = bilinear1(uv);
    let rgb = {scale}.rgb * 8.0 * bilinear0(uv).rgb * (8.0 * b.a) + 8.0 * b.rgb;
    return min(vec4<f32>(rgb * 4.0, b.a * 32.0), vec4<f32>(8.0)) * 0.03125;"#,
        scale = wgsl_vec4(scale),
    );
    bloom_shader("reach bloom add", size, true, &body)
}

/// Reach's `shaders\default_bitmaps\bitmaps\auto_exposure_weight` (18 × 10,
/// green, rows top down): rasterizer_globals default bitmap 7, which MCC
/// Reach binds as the exposure surface's weights (Sapien `sub_140B4FE10`).
/// Halo 3's bitmap of the same name differs by a few levels, most in its
/// outer columns.
#[rustfmt::skip]
pub const REACH_EXPOSURE_WEIGHTS: [u8; 180] = [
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

/// 35 `exposure_downsample` (`c_screen_postprocess::downsample_generate`,
/// X360 0x82696240: right after the two 49 downsamples into `aux_tiny` and
/// `aux_mini`, before the mini is blurred), into the 1 × 1 exposure
/// surface at the mini's centre: the kit's `exposure_downsample.hlsl`, 4 × 8
/// bilinear taps at odd texel offsets x −3…3, y −7…7, each weighted by the
/// `auto_exposure_weight` bitmap's green at the same coordinate
/// ([`REACH_EXPOSURE_WEIGHTS`]: MCC Reach Sapien `sub_140B4FE10` binds
/// rasterizer_globals default bitmap 7, Reach's own, on sampler 1, clamped,
/// bilinear; it is not Halo 3's); each
/// tap's intensity is its alpha × 32/4 ("to match Xenon tex2D data", the
/// one difference from Halo 3's); the weighted mean of `log2(0.00001 + i)`
/// and `log2(0.00001 +` the weighted mean of `i)` mixed by `sensitivity`
/// (`ps_postprocess_scale.x`, `c_camera_fx_values` +268). The meter reads
/// red back ([`blam_sim::render::camera_fx_settings::ExposureMeter`], the same
/// `calculate_new_value`: X360 0x82732F20).
///
/// The scene's targets hold the picture bottom row first (the renderer's
/// y = −y), so the mini's row 0 is the screen's bottom, where D3D's
/// texture coordinate 0 (and the weight bitmap's row 0) is the top: the
/// weights are read at `1 − v`, pairing each bitmap row with the screen
/// row MCC pairs it with.
pub fn exposure_shader(sensitivity: f32) -> ShaderStage {
    use std::fmt::Write as _;
    let mut weights = String::new();
    for (i, w) in REACH_EXPOSURE_WEIGHTS.iter().enumerate() {
        if i > 0 {
            weights.push(',');
        }
        let _ = write!(weights, "{w}.0");
    }
    let body = format!(
        r#"    let n = vec2<f32>({w}, {h});
    var average = vec3<f32>(0.0);
    for (var x = -3; x <= 3; x += 2) {{
        for (var y = -7; y <= 7; y += 2) {{
            let at = vec2<f32>(0.5) + vec2<f32>(f32(x), f32(y)) / n;
            // The bitmap's rows run top down, the mini's bottom up.
            let weight = weight_at(vec2<f32>(at.x, 1.0 - at.y));
            let intensity = bilinear0(at).a * (32.0 / 4.0);
            average += weight * vec3<f32>(log2(0.00001 + intensity), intensity, 1.0);
        }}
    }}
    let mean = average.xy / average.z;
    let log_of_mean = log2(0.00001 + mean.y);
    let s = {sensitivity};
    return vec4<f32>(log_of_mean * s + mean.x * (1.0 - s), 0.0, 0.0, 1.0);
}}

var<private> weights: array<f32, 180> = array<f32, 180>({weights});
fn weight_texel(i: vec2<i32>) -> f32 {{
    let c = clamp(i, vec2<i32>(0), vec2<i32>(17, 9));
    return weights[c.x + c.y * 18] / 255.0;
}}
// The 18 x 10 weight texture read bilinearly at `uv`, clamped.
fn weight_at(uv: vec2<f32>) -> f32 {{
    let b = uv * vec2<f32>(18.0, 10.0) - vec2<f32>(0.5);
    let i = vec2<i32>(floor(b));
    let f = b - floor(b);
    let top = mix(weight_texel(i), weight_texel(i + vec2<i32>(1, 0)), f.x);
    let bottom = mix(weight_texel(i + vec2<i32>(0, 1)), weight_texel(i + vec2<i32>(1, 1)), f.x);
    return mix(top, bottom, f.y);"#,
        w = wgsl_float(BLOOM_MINI_SIZE[0] as f32),
        h = wgsl_float(BLOOM_MINI_SIZE[1] as f32),
        sensitivity = wgsl_float(sensitivity),
    );
    bloom_shader("reach exposure", [1, 1], false, &body)
}

/// Reach's bloom (`postprocess_player_view` M `0x1408428C0`, `sub_140841B00`,
/// as the GL preview's `reach::bloom::ReachBloom::build` orders it, on the
/// high resolution path): the curve into `aux_small`; two 4×4 gaussians
/// down to `aux_tiny` and `aux_mini`; `mini` blurred (`gaussian_blur_fixed`
/// through `mini2`) scaled by the large colour; `tiny2` = `tiny` × the
/// medium colour + `mini` (66); `tiny2` blurred through `tiny`; `small2` =
/// `small` × the small colour × `tiny2` + `tiny2` (10); `small2` blurred
/// through `small`. The composite adds `small2` ([`BLOOM_RESULT`]).
pub fn reach_bloom_chain(settings: &ReachBloomSettings) -> ReachBloomChain {
    high_resolution_chain(settings, true)
}

fn high_resolution_chain(settings: &ReachBloomSettings, meter_level: bool) -> ReachBloomChain {
    let ones = [1.0; 4];
    let mut passes: Vec<(&'static str, ShaderStage, TargetRef, Vec<TargetRef>)> = vec![
        ("reach bloom curve", curve_shader(settings), BLOOM_SMALL, vec![TargetRef::Hdr]),
        ("reach bloom tiny", gaussian_shader(BLOOM_TINY_SIZE), BLOOM_TINY, vec![BLOOM_SMALL]),
        ("reach bloom mini", gaussian_shader(BLOOM_MINI_SIZE), BLOOM_MINI, vec![BLOOM_TINY]),
        ("reach bloom large across", horizontal_shader(BLOOM_MINI_SIZE), BLOOM_MINI2, vec![BLOOM_MINI]),
        ("reach bloom large down", kernel5_shader(BLOOM_MINI_SIZE, settings.scaled(0)), BLOOM_MINI, vec![BLOOM_MINI2]),
        ("reach bloom medium add", add_alpha1_shader(BLOOM_TINY_SIZE, settings.scaled(1)), BLOOM_TINY2, vec![BLOOM_TINY, BLOOM_MINI]),
        ("reach bloom medium across", horizontal_shader(BLOOM_TINY_SIZE), BLOOM_TINY, vec![BLOOM_TINY2]),
        ("reach bloom medium down", kernel5_shader(BLOOM_TINY_SIZE, ones), BLOOM_TINY2, vec![BLOOM_TINY]),
        ("reach bloom small add", add_shader(BLOOM_SMALL_SIZE, settings.scaled(2)), BLOOM_SMALL2, vec![BLOOM_SMALL, BLOOM_TINY2]),
        ("reach bloom small across", horizontal_shader(BLOOM_SMALL_SIZE), BLOOM_SMALL, vec![BLOOM_SMALL2]),
        ("reach bloom small down", kernel5_shader(BLOOM_SMALL_SIZE, ones), BLOOM_SMALL2, vec![BLOOM_SMALL]),
    ];
    if meter_level {
        passes.insert(3, ("reach exposure", exposure_shader(settings.exposure_sensitivity), EXPOSURE_TARGET, vec![BLOOM_MINI]));
    }
    let mut chain = ReachBloomChain { stages: Vec::with_capacity(passes.len()), shaders: Vec::new() };
    for (name, shader, color, inputs) in passes {
        chain.stages.push(StageDesc {
            name,
            kind: StageKind::FullScreen(shader.id()),
            targets: TargetSet { color: vec![color], depth: None, inputs },
            select: Select { tags: DrawableTags(0), pass: PassFilter::All },
            ..StageDesc::default()
        });
        if !chain.shaders.iter().any(|known| known.id() == shader.id()) {
            chain.shaders.push(shader);
        }
    }
    chain
}

/// `sub_1407C4D90 || sub_1407C4E10` (the GL preview's
/// `reach::bloom::high_resolution`): a frame large enough that the small
/// surfaces take their fixed sizes — above 720 lines in landscape, above
/// 1152 columns in portrait.
pub fn bloom_high_resolution([width, height]: [u32; 2]) -> bool {
    if width > height { height > 720 } else { width > 1152 }
}

/// The GL preview's `divided`: `floor(side / divisor + 0.5)`, at least 1 (as
/// [`TargetDesc::divided`] rounds).
fn bloom_divided(frame: [u32; 2], divisor: f32) -> [u32; 2] {
    frame.map(|side| ((side as f32 / divisor + 0.5).floor() as u32).max(1))
}

/// `sub_140848A60`'s sizes at `frame` (`reach::bloom::surface_sizes`;
/// Reach's own, beside Halo 4's divisors, `screen_postprocess_halo4::
/// BLOOM_DIVISORS`, which have no fixed sizes, `ida_q_halo4.md` §3):
/// `accum_LDR_temp` (½), then `aux_small`, `aux_tiny` and `aux_mini` — fixed
/// on the high resolution path, else ¼, 1/16 and 1/64 of the frame.
pub fn bloom_surface_sizes(frame: [u32; 2]) -> [[u32; 2]; 4] {
    let temp = bloom_divided(frame, 2.0);
    if bloom_high_resolution(frame) {
        [temp, BLOOM_SMALL_SIZE, BLOOM_TINY_SIZE, BLOOM_MINI_SIZE]
    } else {
        [temp, bloom_divided(frame, 4.0), bloom_divided(frame, 16.0), bloom_divided(frame, 64.0)]
    }
}

/// 29 `downsample_2x2` into `accum_LDR_temp` (the GL preview's pass 0): the
/// lit target sampled bilinearly at the temp texel's centre, alpha 1.
fn downsample_shader(size: [u32; 2]) -> ShaderStage {
    bloom_shader("reach bloom downsample", size, false, "    return vec4<f32>(bilinear0(uv).rgb, 1.0);")
}

/// 159 `downsample_2x2_block_bloom` straight into `aux_small` (the low
/// resolution path, the GL preview's pass 1 over `accum_LDR_temp`): the temp
/// sampled bilinearly at the small texel's centre, saturated, then
/// [`bloom_curve`].
fn low_curve_shader(size: [u32; 2], settings: &ReachBloomSettings) -> ShaderStage {
    let body = format!(
        r#"    let s = clamp(bilinear0(uv), vec4<f32>(0.0), vec4<f32>(1.0));
    let c = s.rgb * 8.0;
    let intensity = dot(c, vec3<f32>(0.299, 0.587, 0.114));
    let bloom = c * ({highlight} * intensity + {inherent});
    return min(vec4<f32>(bloom, intensity) * 0.25, vec4<f32>(8.0));"#,
        highlight = wgsl_float(settings.highlight),
        inherent = wgsl_float(settings.inherent),
    );
    bloom_shader("reach bloom low curve", size, false, &body)
}

/// The bloom levels' targets for a frame of `frame` ([`bloom_surface_sizes`]),
/// in [`BLOOM_SMALL`]..=[`BLOOM_MINI2`] order, then `accum_LDR_temp` (which
/// only the low resolution path draws into; a 1×1 stand-in on the high).
pub fn bloom_targets_at(frame: [u32; 2]) -> Vec<TargetDesc> {
    let bloom = |name, size| TargetDesc { name, format: wgpu::TextureFormat::Rgba16Float, size: Some(size) };
    let [temp, small, tiny, mini] = bloom_surface_sizes(frame);
    let temp = if bloom_high_resolution(frame) { [1, 1] } else { temp };
    vec![
        bloom("aux_small", small),
        bloom("aux_small2", small),
        bloom("aux_tiny", tiny),
        bloom("aux_tiny2", tiny),
        bloom("aux_mini", mini),
        bloom("aux_mini2", mini),
        bloom("accum_LDR_temp", temp),
    ]
}

/// [`reach_bloom_chain`] for a frame of `frame`: on the high resolution path
/// that chain itself; below it, the GL preview's low path
/// (`ReachBloom::build`'s `else`): the lit target halved into `temp`
/// (`accum_LDR_temp`), the curve from there straight into `aux_small` (no
/// `aux_bloom_tmp`, no copy), then the same gaussians, blurs and adds at the
/// levels' divided sizes.
pub fn reach_bloom_chain_at(settings: &ReachBloomSettings, frame: [u32; 2], temp: TargetRef) -> ReachBloomChain {
    if bloom_high_resolution(frame) {
        return reach_bloom_chain(settings);
    }
    let ones = [1.0; 4];
    let [temp_size, small, tiny, mini] = bloom_surface_sizes(frame);
    let passes: Vec<(&'static str, ShaderStage, TargetRef, Vec<TargetRef>)> = vec![
        ("reach bloom downsample", downsample_shader(temp_size), temp, vec![TargetRef::Hdr]),
        ("reach bloom curve", low_curve_shader(small, settings), BLOOM_SMALL, vec![temp]),
        ("reach bloom tiny", gaussian_shader(tiny), BLOOM_TINY, vec![BLOOM_SMALL]),
        ("reach bloom mini", gaussian_shader(mini), BLOOM_MINI, vec![BLOOM_TINY]),
        ("reach bloom large across", horizontal_shader(mini), BLOOM_MINI2, vec![BLOOM_MINI]),
        ("reach bloom large down", kernel5_shader(mini, settings.scaled(0)), BLOOM_MINI, vec![BLOOM_MINI2]),
        ("reach bloom medium add", add_alpha1_shader(tiny, settings.scaled(1)), BLOOM_TINY2, vec![BLOOM_TINY, BLOOM_MINI]),
        ("reach bloom medium across", horizontal_shader(tiny), BLOOM_TINY, vec![BLOOM_TINY2]),
        ("reach bloom medium down", kernel5_shader(tiny, ones), BLOOM_TINY2, vec![BLOOM_TINY]),
        ("reach bloom small add", add_shader(small, settings.scaled(2)), BLOOM_SMALL2, vec![BLOOM_SMALL, BLOOM_TINY2]),
        ("reach bloom small across", horizontal_shader(small), BLOOM_SMALL, vec![BLOOM_SMALL2]),
        ("reach bloom small down", kernel5_shader(small, ones), BLOOM_SMALL2, vec![BLOOM_SMALL]),
    ];
    let mut chain = ReachBloomChain { stages: Vec::with_capacity(passes.len()), shaders: Vec::new() };
    for (name, shader, color, inputs) in passes {
        chain.stages.push(StageDesc {
            name,
            kind: StageKind::FullScreen(shader.id()),
            targets: TargetSet { color: vec![color], depth: None, inputs },
            select: Select { tags: DrawableTags(0), pass: PassFilter::All },
            ..StageDesc::default()
        });
        if !chain.shaders.iter().any(|known| known.id() == shader.id()) {
            chain.shaders.push(shader);
        }
    }
    chain
}

/// Only a level owns the 1×1 exposure meter. The object uses fixed or
/// effect-driven exposure, and slot 13 can be its full-size blur copy.
/// Running the meter there shaded the entire surface with a 32-tap shader
/// before the real copy overwrote it. All bloom levels remain unchanged.
pub(crate) fn object_bloom_chain_at(settings: &ReachBloomSettings, frame: [u32; 2], temp: TargetRef) -> ReachBloomChain {
    if bloom_high_resolution(frame) && !crate::render::render::frame_caches_off("campaign_object_meter") {
        high_resolution_chain(settings, false)
    } else {
        reach_bloom_chain_at(settings, frame, temp)
    }
}

/// The names of the bloom chain's stages (a gate's probe removes them).
pub fn is_bloom_stage(name: &str) -> bool {
    name.starts_with("reach bloom ")
}
