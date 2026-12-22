//! Halo 3's camera effects for a still view: which `camera_fx_settings`
//! each parameter comes from, the exposure the lit passes multiply by, and
//! the post chain (bloom threshold, three bloom levels, composite, tone
//! curve) as full-screen stages. Owned by B-6.
//!
//! Sources (1-h3-level.md part C):
//! - Selection: `c_camera_fx_values::update` with `choose_valid_parameter`
//!   per parameter struct (MCC `sub_1802877EC`, `sub_180287798`; Ares
//!   `camera_fx_settings.cpp:585-614`): script → cluster palette entry →
//!   scenario `camera effects` → `globals\default`, each level skipped while
//!   the struct says `use default`; the last level reached wins. The script
//!   level never wins in the shipped game (C.2.1), so it is left out.
//! - Palette overrides (C.2.2): force exposure, force auto-exposure (whose
//!   brightness is the entry's `forced exposure`), exposure bounds, inherent
//!   bloom with bloom intensity.
//! - Exposure (C.2.6): `g_exposure.x = 2^stops / 1.4938016` (white point 1,
//!   so 0.66943 × 2^stops); `g_exposure.y = 2^g_HDR_target_stops = 128`;
//!   `g_alt_exposure = (illum, illum × exposure, 0, 0)` with
//!   `illum = 2^((S − preferred)·scale + preferred − S)`
//!   (`setup_render_target_globals_with_exposure`, MCC `sub_180278EE0`).
//! - Post chain (C.4, C.6): threshold `C × max(I·inherent, I − T)/I` with
//!   `T = max(2^(S·anti_bloom), 1) × bloom_point / 1.4938016`; bloom
//!   `G(I′·S·B0 + up(G(I′·M·B1 + up(G(I·L·B2)))))` with the 11-tap binomial
//!   blur; composite `c = min(LDR + bloom, 1)`, `1.5c − 0.5c³`, × 15/16 (the
//!   identity grading LUT), sRGB.
//!
//! A still view has no metering: an auto-exposure level is held at the
//! exposure the engine approaches from its initial 0 stops, the target
//! clamped into the tag's `[min, max]` (C.3.1: "the engine can only ever be
//! in that range") [inferred: the metered target is not computed].
//!
//! The frame's targets are all the scene's size (B-2's `TargetDesc`), so
//! each quarter-, sixteenth- and sixty-fourth-resolution bloom level is kept
//! block-constant in a full-size target: texel `i` of a level `s` pixels a
//! texel is the `s`×`s` block from pixel `i·s`. Every pass reads the levels
//! bilinearly at level coordinates, as the game reads its smaller surfaces,
//! and each level is blurred in its own texels ([`BloomChain`]).
//!
//! W4 adds the three parameter structs MCC's tag carries past self-illum
//! (the kit's HLSL under `tags/shaders/*_hlsl.hlsl_include` is the source of
//! each pass; Ares `render/screen_postprocess.cpp`, `render/color_grading.cpp`;
//! MCC `halo3.dll` read where it differs):
//!
//! - **SSAO** (`c_screen_postprocess::render_ssao`, MCC `sub_18029B650`):
//!   after the albedo pass, `ssao` (depth + normal) → `ssao_blur` → `ssao_blur`
//!   multiplied into the albedo target. MCC gates it on the console global
//!   `ssao_enable` (`dword_1846BBA18`), which starts at 0 (zero-filled
//!   `.data`; only the `ssao_enable` script function writes it), so the tag's
//!   `enable` bit is read only after `ssao_enable -1`: [`SsaoConsole`]
//!   defaults to [`SsaoConsole::Off`]. MCC writes all three normal rows to
//!   the one register `k_ps_ssao_mv_1` (5177346), so only the last row (the
//!   negated camera up) survives; the other two are taken as zero
//!   [inferred: never written]. This frame's lit passes compute their own
//!   albedo, so the multiplied albedo target is not read back (module doc of
//!   `level_frame`): the pass runs, the picture does not change.
//! - **Colour grading** (`update_color_grading`, Ares `color_grading.cpp:681`):
//!   a 16³ LUT built on the CPU from the chosen struct (curves, brightness and
//!   contrast, colour balance, HSL + vibrance, colorize, selective colour),
//!   stored as truncated bytes, sampled trilinearly by the composite at
//!   `c·15/16 + 1/32` ([`grading_lut`], `grade`). A still view's blend
//!   factor has reached 1, so the new LUT alone is read. MCC leaves
//!   `color_grading_enable` on (`byte_1808AD092` = 1).
//! - **Lightshafts** (`render_lightshafts`, MCC `sub_18029BA94`): after the
//!   composite (which then writes the albedo target instead of the screen),
//!   `lightshafts` (colour + depth) → `downsample_4x4_gaussian` → two
//!   `radial_blur`s → added to the composite. MCC leaves
//!   `lightshafts_enable` on (`byte_1808AD02C` = 1). The pass reads the
//!   depth target itself (surface 3, `depth_stencil`, as `render_water`
//!   binds it): the device depth, at most 1, against `depth clamp`, so its
//!   mask `saturate(2·depth/clamp − 2)` is zero for every clamp of at least
//!   1, which every kit tag has. That is the game's arithmetic, ported as is.
//!   The frame's targets are full size, so the quarter-resolution steps run at
//!   full resolution [inferred: equal in extent, not in sampling].
//!
//! Ares `render/screen_postprocess`: the view's tone map and its blit into a host's pass, and the held picture a
//! reloading view keeps painting.

use std::fmt::Write as _;
use std::sync::Arc;

use blam_sim::render::camera_fx_settings::*;
use blam_sim::render::color_grading::*;

use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
#[cfg(test)]
use blam_sim::render::render_view::View;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::render::render_stages::StageKind;

/// The post chain's shaders for a view's camera FX values: the threshold,
/// the bloom and the composite, constants written into the source; the SSAO
/// and lightshaft passes when they run ([`CameraFxValues::runs_ssao`],
/// [`CameraFxValues::runs_lightshafts`]).
pub trait PostChainOf {
    fn post_chain(&self) -> PostChain;
}

impl PostChainOf for CameraFxValues {
    fn post_chain(&self) -> PostChain {
        PostChain::new(self)
    }
}

/// One post stage's fragment shader.
#[derive(Debug, Clone)]
pub struct PostShader {
    pub name: &'static str,
    pub stage: ShaderStage,
    /// The values the shader reads from its constants block
    /// ([`constants_block`]), rows of four: what moves between frames (the
    /// metered exposure, the sun's place on screen, the view's axes, the
    /// screen effects' colour), as the game sets its shader constants each
    /// frame. Written into the source they made a new shader, and a new
    /// pipeline still being built, each frame they moved (H3-ORBS).
    pub constants: Option<Arc<[[f32; 4]]>>,
}

impl PostShader {
    pub fn id(&self) -> ShaderId {
        self.stage.id()
    }

    /// The stage kind that draws it: full screen, with its constants.
    pub fn kind(&self) -> StageKind {
        match &self.constants {
            Some(constants) => StageKind::FullScreenWith { fragment: self.id(), constants: Arc::clone(constants) },
            None => StageKind::FullScreen(self.id()),
        }
    }

    fn with_constants(mut self, rows: Vec<[f32; 4]>) -> Self {
        self.constants = Some(Arc::from(rows));
        self
    }
}

/// The WGSL of a post shader's constants block, `rows` rows of four, at
/// group 0 binding `binding` (the stage's input count: the executor binds
/// it after the inputs, `StageKind::FullScreenWith`), read as
/// `constants.rows[i]`.
fn constants_block(binding: u32, rows: usize) -> String {
    format!("\nstruct PostConstants {{\n    rows: array<vec4<f32>, {rows}>,\n}};\n@group(0) @binding({binding}) var<uniform> constants: PostConstants;\n")
}

/// The post chain's fragment shaders, in order: the threshold over the dark
/// target and then over the main one, the bloom
/// ([`BloomChain`]: two gaussian reductions, each level blurred in its own
/// texels, the coarser added bilinearly), the composite.
///
/// With colour grading on, the composite reads the tag's LUT instead of the
/// identity; with lightshafts on, it writes the albedo target (linear) and
/// [`LightshaftChain`] ends the frame on the screen. [`SsaoChain`] runs
/// after the albedo pass.
#[derive(Debug, Clone)]
pub struct PostChain {
    /// Over the dark target ([`threshold_stage`]).
    pub threshold: PostShader,
    /// Over the main target, with the first's ([`threshold_ldr_stage`]).
    pub threshold_ldr: PostShader,
    pub bloom: BloomChain,
    /// The exposure surface, from the mini level ([`exposure_stage`]).
    pub exposure: PostShader,
    pub composite: PostShader,
    pub ssao: Option<SsaoChain>,
    pub lightshafts: Option<LightshaftChain>,
}

/// `x` as a WGSL float literal.
fn lit(x: f32) -> String {
    let x = if x.is_finite() { x } else { 0.0 };
    format!("{x:?}")
}

fn post_stage(name: &'static str, body: &str) -> PostShader {
    let source = format!("{POST_HEADER}\n{body}");
    PostShader {
        name,
        stage: ShaderStage { label: name, source: StageSource::Wgsl(Arc::from(source)), entry: "fs_main".to_owned() },
        constants: None,
    }
}

/// Inputs as the executor binds a full-screen stage's: group 0, bindings
/// 0.., read with `textureLoad`.
pub const POST_HEADER: &str = r#"
@group(0) @binding(0) var input0: texture_2d<f32>;
fn load0(p: vec2<i32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(input0));
    return textureLoad(input0, clamp(p, vec2<i32>(0), size - vec2<i32>(1)), 0);
}
"#;

pub const SECOND_INPUT: &str = r#"
@group(0) @binding(1) var input1: texture_2d<f32>;
fn load1(p: vec2<i32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(input1));
    return textureLoad(input1, clamp(p, vec2<i32>(0), size - vec2<i32>(1)), 0);
}
"#;

/// Reads of a bloom level kept block-constant in a full-size frame target:
/// texel `i` of a level `s` pixels a texel is the `s`×`s` block from pixel
/// `i·s`, every pixel of it holding the texel. `level0(q, s)` is the
/// hardware's bilinear read at level coordinate `q` (texel centres at
/// `i + 0.5`, clamped at the edges), as the game reads its smaller surfaces.
const LEVEL0: &str = r#"
fn texel0(i: vec2<i32>, s: i32) -> vec4<f32> {
    let n = (vec2<i32>(textureDimensions(input0)) + vec2<i32>(s - 1)) / s;
    return load0(clamp(i, vec2<i32>(0), n - vec2<i32>(1)) * s);
}
fn level0(q: vec2<f32>, s: i32) -> vec4<f32> {
    let b = q - vec2<f32>(0.5);
    let i = vec2<i32>(floor(b));
    let f = b - floor(b);
    let top = mix(texel0(i, s), texel0(i + vec2<i32>(1, 0), s), f.x);
    let bottom = mix(texel0(i + vec2<i32>(0, 1), s), texel0(i + vec2<i32>(1, 1), s), f.x);
    return mix(top, bottom, f.y);
}
"#;

/// [`LEVEL0`] for the second input.
const LEVEL1: &str = r#"
fn texel1(i: vec2<i32>, s: i32) -> vec4<f32> {
    let n = (vec2<i32>(textureDimensions(input1)) + vec2<i32>(s - 1)) / s;
    return load1(clamp(i, vec2<i32>(0), n - vec2<i32>(1)) * s);
}
fn level1(q: vec2<f32>, s: i32) -> vec4<f32> {
    let b = q - vec2<f32>(0.5);
    let i = vec2<i32>(floor(b));
    let f = b - floor(b);
    let top = mix(texel1(i, s), texel1(i + vec2<i32>(1, 0), s), f.x);
    let bottom = mix(texel1(i + vec2<i32>(0, 1), s), texel1(i + vec2<i32>(1, 1), s), f.x);
    return mix(top, bottom, f.y);
}
"#;

/// Pixels a texel of the small, tiny and mini levels (`aux_small`,
/// `aux_tiny`, `aux_mini`: a quarter, a sixteenth, a sixty-fourth).
pub const BLOOM_LEVELS: [i32; 3] = [4, 16, 64];

/// Whether the bloom levels, the exposure surface's source and the
/// composite's bloom read targets of each level's own size (FRAME-PERF:
/// they were full-size, every level's work done once a pixel: about 15 ms a
/// frame at 2460×1568). Off only under FRAME-PERF's test switch (`bloom`).
pub fn bloom_levels_own_size() -> bool {
    !crate::render::render::frame_caches_off("bloom")
}

/// The bloom (1-h3 C.4 steps 5–8; MCC `sub_18029C058`, `gaussian_blur_fixed`
/// `sub_180299CB4`): the threshold's small level reduced twice by
/// `downsample_4x4_gaussian` (tiny, mini); the mini level blurred × I·L; the
/// tiny level × I′·M plus the mini read bilinearly, blurred; the small level
/// × I′·S plus the tiny, blurred: `G(I′·S·B0 + up(G(I′·M·B1 + up(G(I·L·B2)))))`.
/// Each level is blurred in its own texels ([`LEVEL0`]); 11 taps of the
/// small level 64 pixels apart instead tile a bright sun into a grid of
/// copies (F11-SUN, riverworld).
#[derive(Debug, Clone)]
pub struct BloomChain {
    /// Each level in a target of its own size (`aux_small`, `aux_tiny`,
    /// `aux_mini`: `TargetDesc::divided_up` 4, 16, 64), as the game keeps
    /// them; else block-constant in full-size targets (the old form, kept
    /// for FRAME-PERF's picture test under its `bloom` switch). The same
    /// texels either way: a level's texel `i` is the block from pixel `i·s`.
    pub small: bool,
    pub tiny: PostShader,
    pub mini: PostShader,
    pub mini_across: PostShader,
    pub mini_down: PostShader,
    pub tiny_add: PostShader,
    pub tiny_across: PostShader,
    pub tiny_down: PostShader,
    pub small_add: PostShader,
    pub small_across: PostShader,
    pub small_down: PostShader,
}

impl BloomChain {
    fn new(values: &CameraFxValues) -> Self {
        // `hdr_bloom_intensity` scaling is off unless scripted, so I′ = I.
        let intensity = values.bloom_intensity;
        let [large, medium, small] = values.bloom_colors;
        let tint = |c: [f32; 3]| c.map(|v| v * intensity);
        let [s, t, m] = BLOOM_LEVELS;
        let own = bloom_levels_own_size();
        // A level's pixels a texel in the target holding it.
        let b = |level: i32| if own { 1 } else { level };
        Self {
            small: own,
            tiny: reduce_stage("halo3 bloom tiny", b(s), b(t)),
            mini: reduce_stage("halo3 bloom mini", b(t), b(m)),
            mini_across: across_stage("halo3 bloom mini across", b(m)),
            mini_down: down_stage("halo3 bloom mini down", b(m), Some(tint(large))),
            tiny_add: add_stage("halo3 bloom tiny add", b(t), b(m), tint(medium)),
            tiny_across: across_stage("halo3 bloom tiny across", b(t)),
            tiny_down: down_stage("halo3 bloom tiny down", b(t), None),
            small_add: add_stage("halo3 bloom small add", b(s), b(t), tint(small)),
            small_across: across_stage("halo3 bloom small across", b(s)),
            small_down: down_stage("halo3 bloom small down", b(s), None),
        }
    }

    /// The ten shaders, in the order they run.
    pub fn shaders(&self) -> [&PostShader; 10] {
        [
            &self.tiny,
            &self.mini,
            &self.mini_across,
            &self.mini_down,
            &self.tiny_add,
            &self.tiny_across,
            &self.tiny_down,
            &self.small_add,
            &self.small_across,
            &self.small_down,
        ]
    }
}

/// `downsample_4x4_gaussian` from the level `from` pixels a texel to the one
/// four times coarser: nine bilinear reads two of the finer level's texels
/// apart about the coarse texel's centre, weights ¼, ½, ¼ each way, of all
/// four channels (the kit's shader filters the `float4`): the threshold's
/// alpha, the source intensity, reaches the mini level, which the exposure
/// surface meters ([`exposure_stage`]).
///
/// `from` and `to`: the pixels a texel of each level in the targets that
/// hold them (the level four times coarser either way).
fn reduce_stage(name: &'static str, from: i32, to: i32) -> PostShader {
    post_stage(
        name,
        &format!(
            r#"{LEVEL0}
fn at(q: vec2<f32>, x: f32, y: f32) -> vec4<f32> {{
    return level0(q + vec2<f32>(x, y), {from});
}}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let c = vec2<i32>(frag.xy) / {to};
    let q = (vec2<f32>(c) + vec2<f32>(0.5)) * 4.0;
    return 0.0625 * (at(q, -2.0, -2.0) + at(q, 2.0, -2.0) + at(q, -2.0, 2.0) + at(q, 2.0, 2.0))
        + 0.125 * (at(q, 0.0, -2.0) + at(q, -2.0, 0.0) + at(q, 2.0, 0.0) + at(q, 0.0, 2.0))
        + 0.25 * at(q, 0.0, 0.0);
}}
"#
        ),
    )
}

/// `blur_11_horizontal` at the level `s` pixels a texel: five bilinear reads
/// at x −4.1, −2.3, −0.5, 1.3, 3.1 texels and y +0.5 (D3D's top-origin
/// texture space, as wgpu's), weights (10, 120, 252, 120, 10)/512.
fn across_stage(name: &'static str, s: i32) -> PostShader {
    post_stage(
        name,
        &format!(
            r#"{LEVEL0}
fn at(q: vec2<f32>, x: f32, y: f32) -> vec3<f32> {{
    return level0(q + vec2<f32>(x, y), {s}).rgb;
}}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let q = vec2<f32>(vec2<i32>(frag.xy) / {s}) + vec2<f32>(0.5);
    let r = (10.0 * at(q, -4.1, 0.5) + 120.0 * at(q, -2.3, 0.5) + 252.0 * at(q, -0.5, 0.5) + 120.0 * at(q, 1.3, 0.5)
        + 10.0 * at(q, 3.1, 0.5)) / 512.0;
    return vec4<f32>(r, 1.0);
}}
"#
        ),
    )
}

/// `kernel_5` with `gaussian_blur_fixed`'s kernel at the level `s` pixels a
/// texel: x +0.5, y −4.1 … 3.1, then × `tint` (the level's colour × I, a
/// constant), or × 1 with none.
fn down_stage(name: &'static str, s: i32, tint: Option<[f32; 3]>) -> PostShader {
    let (block, times) = match tint {
        Some(_) => (constants_block(1, 1), "constants.rows[0].rgb"),
        None => (String::new(), "vec3<f32>(1.0)"),
    };
    let shader = post_stage(
        name,
        &format!(
            r#"{LEVEL0}{block}
fn at(q: vec2<f32>, x: f32, y: f32) -> vec3<f32> {{
    return level0(q + vec2<f32>(x, y), {s}).rgb;
}}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let q = vec2<f32>(vec2<i32>(frag.xy) / {s}) + vec2<f32>(0.5);
    let r = at(q, 0.5, -4.1) * 0.01953125 + at(q, 0.5, -2.3) * 0.234375 + at(q, 0.5, -0.5) * 0.4921875
        + at(q, 0.5, 1.3) * 0.234375 + at(q, 0.5, 3.1) * 0.01953125;
    return vec4<f32>(r * {times}, 1.0);
}}
"#
        ),
    );
    match tint {
        Some(c) => shader.with_constants(vec![[c[0], c[1], c[2], 0.0]]),
        None => shader,
    }
}

/// `bloom_add_alpha1` / `add` at the level `s` pixels a texel: its own texel
/// (input 0) × `tint` plus the level four times coarser (input 1) read
/// bilinearly at the texel's centre (the alpha the game multiplies by is 1).
///
/// `coarse`: the pixels a texel of the coarser level in its target.
fn add_stage(name: &'static str, s: i32, coarse: i32, tint: [f32; 3]) -> PostShader {
    let block = constants_block(2, 1);
    post_stage(
        name,
        &format!(
            r#"{SECOND_INPUT}{LEVEL0}{LEVEL1}{block}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let c = vec2<i32>(frag.xy) / {s};
    let q = (vec2<f32>(c) + vec2<f32>(0.5)) / 4.0;
    let r = texel0(c, {s}).rgb * constants.rows[0].rgb + level1(q, {coarse}).rgb;
    return vec4<f32>(r, 1.0);
}}
"#
        ),
    )
    .with_constants(vec![[tint[0], tint[1], tint[2], 0.0]])
}

/// `shaders\default_bitmaps\bitmaps\auto_exposure_weight`'s green channel
/// (18 × 10, `a8r8g8b8`, linear curve, rows top first): the exposure
/// surface's centre weighting (`rasterizer_globals` default 2D texture
/// `_default_2d_texture_auto_exposure_weight`, sampler 1, bilinear, clamp;
/// Ares `screen_postprocess.cpp:1100-1118`). The kit test
/// `the_exposure_weights_are_the_kits_bitmap` reads the tag.
pub const EXPOSURE_WEIGHTS: [u8; 180] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 3, 6, 13, 25, 40, 58, 73, 82, 82, 73, 58, 40, 25, 13, 6, 2, 1,
    2, 4, 10, 20, 37, 60, 86, 108, 122, 122, 108, 86, 60, 37, 20, 9, 4, 1,
    3, 6, 14, 29, 52, 84, 121, 153, 172, 172, 153, 121, 84, 52, 29, 13, 6, 2,
    4, 8, 17, 37, 67, 108, 155, 196, 221, 221, 196, 155, 108, 67, 37, 17, 7, 3,
    5, 9, 21, 43, 79, 127, 181, 229, 255, 255, 229, 181, 127, 79, 43, 21, 8, 3,
    5, 10, 21, 45, 81, 131, 188, 238, 255, 255, 238, 188, 131, 81, 45, 21, 9, 4,
    5, 8, 19, 38, 70, 113, 161, 204, 229, 229, 204, 161, 113, 70, 38, 19, 8, 3,
    3, 6, 13, 28, 51, 82, 117, 148, 166, 166, 148, 117, 82, 51, 28, 13, 6, 3,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// The exposure surface (`exposure_downsample`, the kit's
/// `exposure_downsample_hlsl`; `downsample_generate`, Ares
/// `screen_postprocess.cpp:1095-1134`): drawn into a 1 × 1 `R16G16B16A16F`
/// surface from the mini level (`aux_mini`, a sixty-fourth of the screen,
/// input 0, still unblurred), its texture coordinate the centre (0.5, 0.5),
/// `PIXEL_SIZE` one mini texel. 4 × 8 bilinear taps at odd texel offsets
/// x −3…3, y −7…7, each weighted by [`EXPOSURE_WEIGHTS`] read bilinearly at
/// the same coordinate; of each tap's alpha (the threshold's intensity)
/// it keeps the weighted mean of `log2(0.00001 + i)` and `log2(0.00001 +`
/// the weighted mean of `i)`, mixed by `sensitivity`
/// (`ps_postprocess_scale.x` = `m_auto_exposure_sensitivity`): the value
/// written to red, which the meter reads back ([`ExposureMeter`]).
///
/// The scene's targets hold the picture bottom row first (the renderer's
/// y = −y), so the mini's row 0 is the screen's bottom, where D3D's
/// texture coordinate 0 (the weight bitmap's row 0) is the top: the
/// weights are read at `1 − v`, so the bitmap's heavy lower rows weight the
/// lower screen, as in the game (CAVE-SUN).
pub fn exposure_stage(sensitivity: f32) -> PostShader {
    // The mini level's texels and the pixels each takes in its target.
    let (count, mini_block) = if bloom_levels_own_size() {
        ("vec2<f32>(textureDimensions(input0))", 1)
    } else {
        ("vec2<f32>((vec2<i32>(textureDimensions(input0)) + vec2<i32>(63)) / 64)", 64)
    };
    let mut weights = String::with_capacity(EXPOSURE_WEIGHTS.len() * 4);
    for (i, w) in EXPOSURE_WEIGHTS.iter().enumerate() {
        if i > 0 {
            weights.push(',');
        }
        let _ = write!(weights, "{w}.0");
    }
    let block = constants_block(1, 1);
    post_stage(
        "halo3 exposure",
        &format!(
            r#"{LEVEL0}{block}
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
    return mix(top, bottom, f.y);
}}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    // The mini level's texels (`level0`'s count).
    let n = {count};
    var average = vec3<f32>(0.0);
    for (var x = -3; x <= 3; x += 2) {{
        for (var y = -7; y <= 7; y += 2) {{
            let uv = vec2<f32>(0.5) + vec2<f32>(f32(x), f32(y)) / n;
            // The bitmap's rows run top down, the mini's bottom up.
            let weight = weight_at(vec2<f32>(uv.x, 1.0 - uv.y));
            let intensity = level0(uv * n, {mini_block}).a;
            average += weight * vec3<f32>(log2(0.00001 + intensity), intensity, 1.0);
        }}
    }}
    let mean = average.xy / average.z;
    let log_of_mean = log2(0.00001 + mean.y);
    let s = constants.rows[0].x;
    return vec4<f32>(log_of_mean * s + mean.x * (1.0 - s), 0.0, 0.0, 1.0);
}}
"#,
        ),
    )
    .with_constants(vec![[sensitivity, 0.0, 0.0, 0.0]])
}

/// The curve both threshold passes end in, on `color` (never black: the kit's
/// 1e-8 start keeps the divide finite): the bloom's color, and in alpha the
/// intensity, which the exposure surface meters. The constants are the
/// threshold, which moves with the metered exposure every frame, and the
/// inherent share.
const THRESHOLD_CURVE: &str = r#"
fn threshold(color: vec3<f32>) -> vec4<f32> {
    let i = dot(color, vec3<f32>(0.299, 0.587, 0.114));
    let luma = max(i * constants.rows[0].y, i - constants.rows[0].x);
    return vec4<f32>(color * (luma / i), i);
}
"#;

/// The bloom threshold's first pass (48 `downsample_4x4_block_bloom`)
/// without its constants: the dark target (`accum_HDR`), which holds what
/// the lit passes wrote 128 times down, up to 128, as its 8 or 10 bits keep
/// it. Halo 3's, or with `odst` ODST's compiled shader's decode of the four
/// taps' sum (`ODST_THRESHOLD_DECODE`). [`threshold_ldr_stage`] follows it
/// (`postprocess_player_view`, Halo 3 Sapien 0x1408449A0, ODST Sapien
/// 0x1408CCA80).
pub fn threshold_stage(odst: bool) -> PostShader {
    post_stage(
        "halo3 bloom threshold",
        &format!(
            r#"{block}{THRESHOLD_CURVE}{odst_fn}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    // The 4x4 block the pixel's quarter-resolution texel covers. The game's
    // four bilinear taps average four pixels each: their sum is a quarter of
    // the block's.
    let base = {base};
    var total = vec3<f32>(0.0);
    for (var y = 0; y < 4; y++) {{
        for (var x = 0; x < 4; x++) {{
            total += load0(base + vec2<i32>(x, y)).rgb;
        }}
    }}
    let sum = total * 0.25 + vec3<f32>(1e-8);
    return threshold({color});
}}
"#,
            block = constants_block(1, 1),
            odst_fn = if odst { ODST_THRESHOLD_DECODE } else { "" },
            color = if odst {
                format!("vec3<f32>(odst_decode(sum.x), odst_decode(sum.y), odst_decode(sum.z)) * {}", lit(DARK_COLOR_MULTIPLIER))
            } else {
                format!("sum * {}", lit(DARK_COLOR_MULTIPLIER / 4.0))
            },
            // The texel: the target's own pixel (`aux_small`), else the
            // pixel's 4×4 block in a full-size target.
            base = if bloom_levels_own_size() { "vec2<i32>(frag.xy) * vec2<i32>(4)" } else { "(vec2<i32>(frag.xy) / vec2<i32>(4)) * vec2<i32>(4)" },
        ),
    )
}

/// The threshold's second pass (67 `downsample_4x4_block_bloom_LDR`, the same
/// compiled shader in both games) without its constants, from the first's
/// level (input 0) and the main target (input 1): the same curve over the
/// main target, which holds light up to 1 finely, and of the two levels the
/// brighter in each channel.
///
/// Both reads are the shader's own. Its `PIXEL_SIZE` is a texel of the level,
/// not a pixel of the main target, so the four taps stand a whole level
/// texel from the center; and it reads the level at `(SV_Position + 0.5) ·
/// PIXEL_SIZE`, the corner between four texels. The targets hold the
/// picture's bottom row first, so the corner's second row is the one below.
pub fn threshold_ldr_stage() -> PostShader {
    // The level's pixels a texel in the target holding it.
    let s = if bloom_levels_own_size() { 1 } else { BLOOM_LEVELS[0] };
    post_stage(
        "halo3 bloom threshold LDR",
        &format!(
            r#"{SECOND_INPUT}{LEVEL0}{block}{THRESHOLD_CURVE}
// A channel as the 8-bit main target stores it: a write clamps to 0..1 and
// turns a NaN into 0. Only a float stand-in for that target holds more, and
// one non-finite pixel there would spread over the blurs (H3-RECT).
fn stored(x: f32) -> f32 {{
    if ((bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u) {{
        return 0.0;
    }}
    return clamp(x, 0.0, 1.0);
}}
fn main_texel(i: vec2<i32>) -> vec3<f32> {{
    let v = load1(i).rgb;
    return vec3<f32>(stored(v.x), stored(v.y), stored(v.z));
}}
// The main target read bilinearly at `q`, in its own pixels.
fn main_at(q: vec2<f32>) -> vec3<f32> {{
    let b = q - vec2<f32>(0.5);
    let i = vec2<i32>(floor(b));
    let f = b - floor(b);
    let top = mix(main_texel(i), main_texel(i + vec2<i32>(1, 0)), f.x);
    let bottom = mix(main_texel(i + vec2<i32>(0, 1)), main_texel(i + vec2<i32>(1, 1)), f.x);
    return mix(top, bottom, f.y);
}}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let c = vec2<i32>(frag.xy) / {s};
    let texels = (vec2<i32>(textureDimensions(input0)) + vec2<i32>({s} - 1)) / {s};
    let pixel_size = vec2<f32>(textureDimensions(input1)) / vec2<f32>(texels);
    let q = (vec2<f32>(c) + vec2<f32>(0.5)) * pixel_size;
    let sum = vec3<f32>(1e-8) + main_at(q - pixel_size) + main_at(q + pixel_size)
        + main_at(q + vec2<f32>(1.0, -1.0) * pixel_size) + main_at(q + vec2<f32>(-1.0, 1.0) * pixel_size);
    return max(threshold(sum * 0.25), level0(vec2<f32>(f32(c.x) + 1.0, f32(c.y)), {s}));
}}
"#,
            block = constants_block(2, 1),
        ),
    )
}

/// ODST's threshold, from its compiled shader (MCC kit
/// `rasterizer\shaders\downsample_4x4_block_bloom.pixel_shader`, both SM5
/// blobs): the four bilinear taps' sum `S` (each the dark target's stored
/// `[0, 1]`, so `S = 4 · mean`), per channel through a piecewise-linear map
/// `f` (slopes 1023/1020 · 1, ½, ¼, ⅛ split at 256, 512 and 1024 / 1023,
/// offsets 32, 64, 128 / 255), squared, × `DARK_COLOR_MULTIPLIER`, with no
/// ¼; then Halo 3's intensity and curve. Halo 3's compiled shader (and the
/// ODST kit's HLSL, which squares each tap instead) differ; Halo 3's takes
/// `S · DARK_COLOR_MULTIPLIER / 4`. The dark target holds `E·L/128` in both
/// (ODST's compiled `transparent` writes `color / DARK_COLOR_MULTIPLIER`,
/// no gamma).
const ODST_THRESHOLD_DECODE: &str = r#"
fn odst_decode(s: f32) -> f32 {
    var f = 0.12536764 * s + 0.5019608;
    if (s < 1.0009775) {
        f = 0.25073528 * s + 0.2509804;
    }
    if (s < 0.50048876) {
        f = 0.50147057 * s + 0.1254902;
    }
    if (s < 0.25024438) {
        f = 1.0029411 * s;
    }
    return f * f;
}
"#;

/// ODST's threshold with `halo3`'s constants (the same threshold and
/// inherent share): what `odst::frame::odst_frame` draws in Halo 3's place.
pub fn odst_threshold(halo3: &PostShader) -> PostShader {
    PostShader { constants: halo3.constants.clone(), ..threshold_stage(true) }
}

/// The CPU twin of ODST's per-channel decode ([`ODST_THRESHOLD_DECODE`]).
#[cfg(test)]
pub fn odst_threshold_decode(s: f32) -> f32 {
    let f = if s < 0.250_244_38 {
        1.002_941_1 * s
    } else if s < 0.500_488_76 {
        0.501_470_57 * s + 0.125_490_2
    } else if s < 1.000_977_5 {
        0.250_735_28 * s + 0.250_980_4
    } else {
        0.125_367_64 * s + 0.501_960_8
    };
    f * f
}

impl PostChain {
    fn new(values: &CameraFxValues) -> Self {
        let threshold = threshold_stage(false).with_constants(vec![[values.bloom_threshold(), values.bloom_inherent, 0.0, 0.0]]);
        let threshold_ldr = PostShader { constants: threshold.constants.clone(), ..threshold_ldr_stage() };
        let bloom = BloomChain::new(values);
        let exposure = exposure_stage(values.exposure_sensitivity);
        let shafts = values.view.as_ref().filter(|_| values.runs_lightshafts()).map(|v| LightshaftChain::new(&v.lightshafts));
        let ssao = values.view.as_ref().filter(|_| values.runs_ssao()).map(|v| SsaoChain::new(&v.ssao));
        let graded = values.grading.enabled.then(|| grading_lut(&values.grading));
        let composite = composite_stage(graded.as_deref(), shafts.is_none(), &values.screen);
        Self { threshold, threshold_ldr, bloom, exposure, composite, ssao, lightshafts: shafts }
    }

    /// Every stage, for the frame's shader list.
    pub fn stages(&self) -> Vec<ShaderStage> {
        let mut out = vec![self.threshold.stage.clone(), self.threshold_ldr.stage.clone()];
        out.extend(self.bloom.shaders().into_iter().map(|b| b.stage.clone()));
        out.push(self.exposure.stage.clone());
        out.push(self.composite.stage.clone());
        if let Some(ssao) = &self.ssao {
            out.extend([ssao.ssao.stage.clone(), ssao.blur.stage.clone()]);
        }
        if let Some(shafts) = &self.lightshafts {
            out.extend(shafts.shaders().iter().map(|s| s.stage.clone()));
        }
        out
    }
}

/// sRGB encode of `toned`, the composite's last step (WGSL).
const ENCODE: &str = r#"
fn encode(toned: vec3<f32>) -> vec3<f32> {
    let lo = toned * 12.92;
    let hi = 1.055 * pow(toned, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, toned <= vec3<f32>(0.0031308));
}
"#;

/// The composite (`final_composite_base`): `c = min(LDR + bloom, 1)`, the
/// tone curve, then the grading LUT (`lut`, else the identity's 15/16), then
/// the sRGB encode when `encode` (the screen), else linear (the albedo
/// target the lightshafts read). With `screen` colouring
/// ([`ScreenFx::colours`]), `default_ps`' hue and saturation matrix and
/// contrast between the add and the tone curve ([`screen_colour`]).
///
/// The LUT goes in as constants after the colouring's rows, four entries a
/// row, each its three bytes packed (`r | g << 8 | b << 16`, below 2^24 so
/// exact as a float). FRAME-PERF: it was a `var<private>` array written
/// into the source, which every fragment invocation initialised in full
/// (16 KB a pixel): s3d_reactor's composite took 580 ms a frame at
/// 2460×1568.
fn composite_stage(lut: Option<&[[u8; 3]]>, encode: bool, screen: &ScreenFx) -> PostShader {
    // The small level's pixels a texel in the target holding it.
    let bloom_block = if bloom_levels_own_size() { 1 } else { 4 };
    // The colouring's rows (the matrix's columns, then the contrast) first.
    let colour_rows = if screen.colours() { 5 } else { 0 };
    let lut_rows: Vec<[f32; 4]> = lut.map_or_else(Vec::new, |lut| {
        lut.chunks(4)
            .map(|four| std::array::from_fn(|k| four.get(k).map_or(0.0, |e| (u32::from(e[0]) | u32::from(e[1]) << 8 | u32::from(e[2]) << 16) as f32)))
            .collect()
    });
    let (lut_source, grade_call) = match lut {
        Some(_) => {
            (
                format!(
                    r#"
fn lut_at(i: vec3<i32>) -> vec3<f32> {{
    let k = i.x + i.y * 16 + i.z * 256;
    let v = u32(constants.rows[{colour_rows} + k / 4][k % 4]);
    return vec3<f32>(f32(v & 255u), f32((v >> 8u) & 255u), f32((v >> 16u) & 255u)) / 255.0;
}}
// The 16^3 texture read bilinearly at c*15/16 + 1/32: lattice coordinate c*15.
fn grade(c: vec3<f32>) -> vec3<f32> {{
    let t = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)) * 15.0;
    let i0 = vec3<i32>(floor(t));
    let i1 = min(i0 + vec3<i32>(1), vec3<i32>(15));
    let f = t - floor(t);
    let x00 = mix(lut_at(vec3<i32>(i0.x, i0.y, i0.z)), lut_at(vec3<i32>(i1.x, i0.y, i0.z)), f.x);
    let x10 = mix(lut_at(vec3<i32>(i0.x, i1.y, i0.z)), lut_at(vec3<i32>(i1.x, i1.y, i0.z)), f.x);
    let x01 = mix(lut_at(vec3<i32>(i0.x, i0.y, i1.z)), lut_at(vec3<i32>(i1.x, i0.y, i1.z)), f.x);
    let x11 = mix(lut_at(vec3<i32>(i0.x, i1.y, i1.z)), lut_at(vec3<i32>(i1.x, i1.y, i1.z)), f.x);
    return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
}}
"#
                ),
                "grade(curve)",
            )
        }
        None => (String::new(), "curve * (15.0 / 16.0)"),
    };
    let out = if encode { "encode(toned)" } else { "toned" };
    // The screen effects' colour moves as the camera nears an area screen
    // effect: constants (the matrix's columns, then the contrast).
    let colours = screen.colours().then(|| {
        let m = screen.hue_saturation;
        let mut rows: Vec<[f32; 4]> = (0..4).map(|c| [m[0][c], m[1][c], m[2][c], m[3][c]]).collect();
        rows.push([screen.contrast, 0.0, 0.0, 0.0]);
        rows
    });
    let rows = colour_rows + lut_rows.len();
    let block = if rows > 0 { constants_block(2, rows) } else { String::new() };
    let added = if colours.is_some() {
        r#"
    // `default_ps`: `mul(float4(blend, 1), ps_postprocess_hue_saturation_matrix)`,
    // then the contrast about the mean (DX11's `luminance > 0` guard).
    let hue_saturation = mat4x4<f32>(constants.rows[0], constants.rows[1], constants.rows[2], constants.rows[3]);
    var blend = (vec4<f32>(ldr + max(bloom, vec3<f32>(0.0)), 1.0) * hue_saturation).xyz;
    let luminance = dot(blend, vec3<f32>(0.333));
    if (luminance > 0.0) {
        blend = blend * (pow(luminance, constants.rows[4].x) / luminance);
    }
    // `min(blend, 1)`; below 0 the tone curve is below 0 too, which the LUT's
    // clamped read (and the UNORM write) takes as 0.
    let c = clamp(blend, vec3<f32>(0.0), vec3<f32>(1.0));"#.to_string()
    } else {
        "\n    let c = min(ldr + max(bloom, vec3<f32>(0.0)), vec3<f32>(1.0));".to_owned()
    };
    let shader = post_stage(
        if encode { "halo3 composite" } else { "halo3 composite (linear)" },
        &format!(
            r#"{SECOND_INPUT}{LEVEL1}{ENCODE}{lut_source}{block}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let p = vec2<i32>(frag.xy);
    let ldr = clamp(load0(p).rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    // `aux_small` read bilinearly at the pixel (`bloom_xform` = (1, 1, 0, 0)).
    let bloom = level1((vec2<f32>(p) + vec2<f32>(0.5)) / 4.0, {bloom_block}).rgb;{added}
    let curve = 1.5 * c - 0.5 * c * c * c;
    let toned = {grade_call};
    return vec4<f32>({out}, 1.0);
}}
"#
        ),
    );
    let mut constants = colours.unwrap_or_default();
    constants.extend(lut_rows);
    if constants.is_empty() { shader } else { shader.with_constants(constants) }
}

/// `InitTextureSSAONoise` (Ares `screen_postprocess.cpp:2004`): the 4×4
/// rotation texture, RGBA8 as the game stores it (B, G, R, A bytes of
/// `(cos, sin, −sin, cos)·0.5 + 0.5`, truncated).
pub fn ssao_noise() -> [[f32; 4]; 16] {
    const TABLE: [u8; 16] = [0, 8, 1, 9, 4, 12, 5, 13, 11, 3, 15, 7, 6, 14, 10, 2];
    std::array::from_fn(|i| {
        let v = f32::from(TABLE[i]) / 16.0 * std::f32::consts::TAU - std::f32::consts::PI;
        let (s, c) = v.sin_cos();
        let byte = |x: f32| ((x * 255.0) as i32) as f32 / 255.0;
        let (v0, v1, v2) = (byte(c * 0.5 + 0.5), byte(s * 0.5 + 0.5), byte(0.5 - s * 0.5));
        [v2, v1, v0, v0]
    })
}

fn vec4_lit(v: [f32; 4]) -> String {
    format!("vec4<f32>({}, {}, {}, {})", lit(v[0]), lit(v[1]), lit(v[2]), lit(v[3]))
}

fn vec3_lit(v: [f32; 3]) -> String {
    format!("vec3<f32>({}, {}, {})", lit(v[0]), lit(v[1]), lit(v[2]))
}

/// A bilinear, clamped read of input 0 at texture position `uv`.
const BILINEAR0: &str = r#"
fn bilinear0(uv: vec2<f32>) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(input0));
    let t = uv * size - vec2<f32>(0.5);
    let i = vec2<i32>(floor(t));
    let f = t - floor(t);
    let a = mix(load0(i), load0(i + vec2<i32>(1, 0)), f.x);
    let b = mix(load0(i + vec2<i32>(0, 1)), load0(i + vec2<i32>(1, 1)), f.x);
    return mix(a, b, f.y);
}
"#;

/// The lightshaft passes (module doc), in order: `lightshafts` (albedo
/// colour, depth → bloom source), `downsample_4x4_gaussian` (→ bloom a), the
/// tinted radial blur (→ the scene copy), the plain one (→ bloom source),
/// then the screen: `min(composite + shafts, 1)` (the additive copy into the
/// 8-bit albedo target), encoded.
#[derive(Debug, Clone)]
pub struct LightshaftChain {
    pub mask: PostShader,
    pub downsample: PostShader,
    pub blurs: [PostShader; 2],
    pub add: PostShader,
    /// The downsample and both blurs write the quarter-size `aux_small`
    /// and `aux_small2` (Ares `render_lightshafts`; `rasterizer_render_
    /// targets.cpp`: 1/4 each way, `R16G16B16A16F`), and the add reads
    /// `aux_small` bilinearly, as the game does. FRAME-PERF: they ran at
    /// full size (12 ms a frame at 2460×1568). Off only under FRAME-PERF's
    /// test switch (`lightshafts`), for the picture test.
    pub small: bool,
}

impl LightshaftChain {
    pub fn new(c: &LightshaftConstants) -> Self {
        // The sun's place on screen and the frustum's: constants, moving as
        // the camera turns.
        let mask = post_stage(
            "halo3 lightshafts",
            &format!(
                r#"{SECOND_INPUT}{block}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let p = vec2<i32>(frag.xy);
    let size = vec2<f32>(textureDimensions(input0));
    let uv = frag.xy / size;
    let sun = constants.rows[0];
    let inner_size = constants.rows[1];
    var color = load0(p).rgb;
    let depth = load1(p).r;
    var offs = uv - sun.xy;
    let inner = offs * inner_size.xy;
    offs = offs * sun.zw;
    let f = clamp(1.0 - dot(offs, offs), 0.0, 1.0);
    let falloff = f * f;
    let g = clamp(dot(inner, inner), 0.0, 1.0);
    let inner_falloff = clamp(g * g, 0.0, 1.0);
    let lum = dot(color, vec3<f32>(0.299, 0.587, 0.114));
    color = color * clamp((lum - constants.rows[2].x) * 10.0, 0.0, 1.0);
    color = color * clamp(depth * inner_size.z + inner_size.w, 0.0, 1.0);
    color = color * falloff * inner_falloff;
    return vec4<f32>(color, 0.0);
}}
"#,
                block = constants_block(2, 3),
            ),
        )
        .with_constants(vec![c.sun_pos, c.inner_size, [c.intensity_clamp, 0.0, 0.0, 0.0]]);
        let small = !crate::render::render::frame_caches_off("lightshafts");
        // `downsample_4x4_gaussian`'s nine `tex2D_offset` taps, 2 source
        // texels apart, bilinear, at the quarter texel's centre.
        let downsample_small = post_stage(
            "halo3 lightshafts downsample",
            &format!(
                r#"{BILINEAR0}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let uv = frag.xy / (vec2<f32>(textureDimensions(input0)) / 4.0);
    let texel = 1.0 / vec2<f32>(textureDimensions(input0));
    var c = vec4<f32>(0.00000001);
    c += 0.0625 * bilinear0(uv + vec2<f32>(-2.0, -2.0) * texel);
    c += 0.125 * bilinear0(uv + vec2<f32>(0.0, -2.0) * texel);
    c += 0.0625 * bilinear0(uv + vec2<f32>(2.0, -2.0) * texel);
    c += 0.125 * bilinear0(uv + vec2<f32>(-2.0, 0.0) * texel);
    c += 0.25 * bilinear0(uv);
    c += 0.125 * bilinear0(uv + vec2<f32>(2.0, 0.0) * texel);
    c += 0.0625 * bilinear0(uv + vec2<f32>(-2.0, 2.0) * texel);
    c += 0.125 * bilinear0(uv + vec2<f32>(0.0, 2.0) * texel);
    c += 0.0625 * bilinear0(uv + vec2<f32>(2.0, 2.0) * texel);
    return c;
}}
"#
            ),
        );
        let downsample = post_stage(
            "halo3 lightshafts downsample",
            r#"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(frag.xy);
    var c = vec4<f32>(0.00000001);
    c += 0.0625 * load0(p + vec2<i32>(-2, -2));
    c += 0.125 * load0(p + vec2<i32>(0, -2));
    c += 0.0625 * load0(p + vec2<i32>(2, -2));
    c += 0.125 * load0(p + vec2<i32>(-2, 0));
    c += 0.25 * load0(p);
    c += 0.125 * load0(p + vec2<i32>(2, 0));
    c += 0.0625 * load0(p + vec2<i32>(-2, 2));
    c += 0.125 * load0(p + vec2<i32>(0, 2));
    c += 0.0625 * load0(p + vec2<i32>(2, 2));
    return c;
}
"#,
        );
        let sum: f32 = (1..=16).map(|i| (i * i) as f32).sum();
        let squares: [f32; 16] = std::array::from_fn(|i| ((i + 1) * (i + 1)) as f32 / sum);
        let radial = |name: &'static str, scale: f32, weights: [f32; 16], tint: [f32; 3]| {
            let weights = weights.map(lit).join(", ");
            // The centre (the sun on screen) and the tint (its depth's
            // share): constants, moving as the camera turns.
            let center = [c.blur_center_scale[0], c.blur_center_scale[1], scale, scale];
            let block = constants_block(1, 2);
            post_stage(
                name,
                &format!(
                    r#"{BILINEAR0}{block}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let size = vec2<f32>(textureDimensions(input0));
    let uv = frag.xy / size;
    let center_scale = constants.rows[0];
    let center = center_scale.xy;
    let scale = center_scale.zw;
    var weights = array<f32, 16>({weights});
    let v = uv - center;
    var blurred = vec3<f32>(0.0);
    for (var i = 0; i < 16; i++) {{
        let e = (f32(i) - 15.0) / 16.0;
        let at = center + v * pow(vec2<f32>(1.0) + scale, vec2<f32>(e));
        let mask = clamp(12.0 * at.x * (1.0 - at.x) + 1.0, 0.0, 1.0) * clamp(12.0 * at.y * (1.0 - at.y) + 1.0, 0.0, 1.0);
        blurred += bilinear0(at).rgb * weights[i] * mask;
    }}
    return vec4<f32>(blurred * constants.rows[1].rgb, 0.0);
}}
"#,
                ),
            )
            .with_constants(vec![center, [tint[0], tint[1], tint[2], 0.0]])
        };
        let blurs = [
            radial("halo3 lightshafts radial blur", c.blur_center_scale[2], squares, c.tint),
            radial("halo3 lightshafts radial blur 2", c.second_scale, [1.0 / 16.0; 16], [1.0; 3]),
        ];
        let add = post_stage(
            "halo3 lightshafts add",
            &format!(
                r#"{SECOND_INPUT}{ENCODE}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let p = vec2<i32>(frag.xy);
    let c = min(clamp(load0(p).rgb, vec3<f32>(0.0), vec3<f32>(1.0)) + max(load1(p).rgb, vec3<f32>(0.0)), vec3<f32>(1.0));
    return vec4<f32>(encode(c), 1.0);
}}
"#
            ),
        );
        // The additive `copy` of `aux_small` into the screen, read
        // bilinearly at the pixel.
        let add_small = post_stage(
            "halo3 lightshafts add",
            &format!(
                r#"{SECOND_INPUT}{ENCODE}
fn bilinear1(uv: vec2<f32>) -> vec4<f32> {{
    let size = vec2<f32>(textureDimensions(input1));
    let t = uv * size - vec2<f32>(0.5);
    let i = vec2<i32>(floor(t));
    let f = t - floor(t);
    let a = mix(load1(i), load1(i + vec2<i32>(1, 0)), f.x);
    let b = mix(load1(i + vec2<i32>(0, 1)), load1(i + vec2<i32>(1, 1)), f.x);
    return mix(a, b, f.y);
}}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let p = vec2<i32>(frag.xy);
    let uv = frag.xy / vec2<f32>(textureDimensions(input0));
    let c = min(clamp(load0(p).rgb, vec3<f32>(0.0), vec3<f32>(1.0)) + max(bilinear1(uv).rgb, vec3<f32>(0.0)), vec3<f32>(1.0));
    return vec4<f32>(encode(c), 1.0);
}}
"#
            ),
        );
        if small {
            return Self { mask, downsample: downsample_small, blurs, add: add_small, small };
        }
        Self { mask, downsample, blurs, add, small }
    }

    /// The five shaders, in order.
    pub fn shaders(&self) -> [&PostShader; 5] {
        [&self.mask, &self.downsample, &self.blurs[0], &self.blurs[1], &self.add]
    }
}

/// The SSAO passes (module doc): `ssao` (depth, normal) and `ssao_blur`
/// (depth, ssao), the blur run twice, the second multiplied into the
/// albedo target.
#[derive(Debug, Clone)]
pub struct SsaoChain {
    pub ssao: PostShader,
    pub blur: PostShader,
}

impl SsaoChain {
    pub fn new(c: &SsaoConstants) -> Self {
        let kernel: [[f32; 3]; 8] = {
            let k = |v: [f32; 3], s: f32| {
                let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                v.map(|x| x / l * s)
            };
            [
                k([1.0, -1.0, 0.5], 0.1),
                k([-1.0, -1.0, 0.5], 0.09),
                k([1.0, 1.0, 0.5], 0.08),
                k([-1.0, 1.0, 0.5], 0.07),
                k([-1.0, 0.0, 1.0], 0.06),
                k([1.0, 0.0, 1.0], 0.05),
                k([0.0, -1.0, 1.0], 0.045),
                k([0.0, 1.0, 1.0], 0.04),
            ]
        };
        let kernel = kernel.map(vec3_lit).join(", ");
        let noise = ssao_noise().map(vec4_lit).join(", ");
        // The frustum, the view's up axis and the tag's parameters:
        // constants, the axis moving as the camera turns.
        let ssao = post_stage(
            "halo3 ssao",
            &format!(
                r#"{SECOND_INPUT}{block}
fn depth_at(uv: vec2<f32>) -> f32 {{
    let size = vec2<f32>(textureDimensions(input0));
    return load0(vec2<i32>(floor(uv * size))).r;
}}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let p = vec2<i32>(frag.xy);
    let size = vec2<f32>(textureDimensions(input0));
    let uv = frag.xy / size;
    let params = constants.rows[0];
    let frustum = constants.rows[1];
    // The depth surface read as the shader reads it (module doc).
    let lin_depth = load0(p).r;
    if (lin_depth > 2000.0) {{
        return vec4<f32>(1.0);
    }}
    var kernel_const = array<vec3<f32>, 8>({kernel});
    var noise = array<vec4<f32>, 16>({noise});
    let n2 = load1(p).rgb * 2.0 - 1.0;
    let n = vec3<f32>(dot(n2, constants.rows[2].xyz), 0.0, 0.0);
    let rot = noise[(p.x & 3) + (p.y & 3) * 4];
    var kernel: array<vec3<f32>, 8>;
    let axis = normalize(n + vec3<f32>(0.0, 0.0, -1.0));
    for (var i = 0; i < 8; i++) {{
        let k = kernel_const[i];
        kernel[i] = reflect(vec3<f32>(dot(k.xy, rot.xy), dot(k.xy, rot.zw), k.z), axis);
    }}
    var sample_scale = vec3<f32>(params.x);
    sample_scale = sample_scale * (1.4 + lin_depth / 10.0);
    sample_scale = sample_scale * clamp(lin_depth * 0.5, 0.0, 1.0);
    let range_scale = params.z / sample_scale.z;
    let softness = 64.0 / sample_scale.z;
    let view_vec = (vec3<f32>(uv, 1.0) - vec3<f32>(0.5, 0.5, 0.0)) * vec3<f32>(frustum.xy, 1.0);
    let eye = lin_depth * view_vec / view_vec.z;
    var sky = vec4<f32>(0.0);
    var sum = 0.0;
    for (var i = 0; i < 2; i++) {{
        var d = vec4<f32>(0.0);
        for (var j = 0; j < 4; j++) {{
            let s = kernel[i * 4 + j] * sample_scale + eye;
            let st = s.xy / s.z * frustum.zw + vec2<f32>(0.5);
            d[j] = depth_at(st) - s.z;
        }}
        let scaled = d * range_scale;
        let valid = vec4<f32>(1.0) - (clamp(-scaled, vec4<f32>(0.0), vec4<f32>(1.0)) + clamp(abs(scaled), vec4<f32>(0.0), vec4<f32>(1.0))) * 0.5;
        let w = max(valid, vec4<f32>(0.5));
        sky += mix(vec4<f32>(1.0), clamp(d * softness + 1.0, vec4<f32>(0.0), vec4<f32>(1.0)), clamp(valid * 2.0, vec4<f32>(0.0), vec4<f32>(1.0))) * w;
        sum += dot(w, vec4<f32>(1.0));
    }}
    let color = clamp(dot(sky, vec4<f32>(1.0 / sum)), 0.0, 1.0);
    let intensity = params.w * clamp(2.0 - lin_depth / 1000.0, 0.0, 1.0);
    return vec4<f32>(mix(1.0, color * color, intensity));
}}
"#,
                block = constants_block(2, 3),
            ),
        )
        .with_constants(vec![c.params, c.frustum, [c.mv1[0], c.mv1[1], c.mv1[2], 0.0]]);
        let blur = post_stage(
            "halo3 ssao blur",
            &format!(
                r#"{SECOND_INPUT}
fn sample_diag(sm: f32, depth: f32, p: vec2<i32>, o0: vec2<i32>, o1: vec2<i32>) -> f32 {{
    let dx0 = load0(p + o0).r - depth;
    let dx1 = depth - load0(p + o1).r;
    let s0 = load1(p + o0).r;
    let s1 = load1(p + o1).r;
    if (abs(1.0 - dx1 / dx0) < 0.5) {{
        return (s0 + s1 + sm * 0.5) / 2.5;
    }} else if (abs(dx0) < abs(dx1)) {{
        return (s0 + sm) / 2.0;
    }}
    return (s1 + sm) / 2.0;
}}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let p = vec2<i32>(frag.xy);
    let ssao = load1(p).r;
    let depth = load0(p).r;
    let a = sample_diag(ssao, depth, p, vec2<i32>(-1, -1), vec2<i32>(1, 1));
    let b = sample_diag(ssao, depth, p, vec2<i32>(-1, 1), vec2<i32>(1, -1));
    return vec4<f32>((a + b) * 0.5);
}}
"#
            ),
        );
        Self { ssao, blur }
    }
}

/// Tests (CAVE-SUN): an exposure surface stage's fragment `fs` run over a
/// `size` mini level whose alpha is `alpha(row)` in the target's storage
/// rows (row 0 the screen's bottom, the renderer's y = −y), with
/// `constants` bound after the input where the stage takes them; the
/// surface's red.
#[cfg(test)]
pub fn meter_mini(gpu: &crate::rasterizer::rasterizer::Gpu, fs: &str, constants: Option<&[[f32; 4]]>, size: [u32; 2], alpha: impl Fn(u32) -> f32) -> f32 {
    use crate::rasterizer::rasterizer_readback::read_back;
    let source = format!(
        "{fs}\n@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n    return vec4<f32>(p * 2.0 - 1.0, 0.5, 1.0);\n}}\n"
    );
    let [w, h] = size;
    let texture = |format, usage, width: u32, height: u32| {
        gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("meter test"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    };
    let input = texture(wgpu::TextureFormat::Rgba32Float, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, w, h);
    let bytes: Vec<u8> = (0..h).flat_map(|row| [0.0f32, 0.0, 0.0, alpha(row)].repeat(w as usize)).flat_map(f32::to_le_bytes).collect();
    gpu.queue.write_texture(
        input.as_image_copy(),
        &bytes,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 16), rows_per_image: None },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    let output = texture(wgpu::TextureFormat::Rgba32Float, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, 1, 1);
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("meter"), source: wgpu::ShaderSource::Wgsl(source.into()) });
    let pipeline = gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("meter"),
        layout: None,
        vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba32Float, blend: None, write_mask: wgpu::ColorWrites::ALL })],
        }),
        multiview_mask: None,
        cache: None,
    });
    let input_view = input.create_view(&wgpu::TextureViewDescriptor::default());
    let block: Vec<u8> = constants.unwrap_or(&[]).iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    let buffer = constants.map(|_| gpu.buffer_with_contents("meter constants", &block, wgpu::BufferUsages::UNIFORM));
    let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&input_view) }];
    if let Some(buffer) = &buffer {
        entries.push(wgpu::BindGroupEntry { binding: 1, resource: buffer.as_entire_binding() });
    }
    let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("meter"), layout: &pipeline.get_bind_group_layout(0), entries: &entries });
    let output_view = output.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("meter") });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("meter"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &output_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
    }
    gpu.queue.submit([encoder.finish()]);
    let out = read_back(gpu, &output, wgpu::TextureAspect::All, 0, 0).expect("the texture reads back");
    f32::from_le_bytes(out[0..4].try_into().expect("a texel"))
}

#[cfg(test)]
mod tests {

    use super::*;

    /// A `size` texture the threshold tests draw into, read and fill.
    fn threshold_texture(gpu: &crate::rasterizer::rasterizer::Gpu, format: wgpu::TextureFormat, [width, height]: [u32; 2]) -> wgpu::Texture {
        gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("threshold test"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    /// A `size` float texture holding `value(x, y)` in all four channels.
    fn filled_texture(gpu: &crate::rasterizer::rasterizer::Gpu, size: [u32; 2], value: impl Fn(u32, u32) -> f32) -> wgpu::Texture {
        let [width, height] = size;
        let texture = threshold_texture(gpu, wgpu::TextureFormat::Rgba32Float, size);
        let bytes: Vec<u8> = (0..height).flat_map(|y| (0..width).map(move |x| (x, y))).flat_map(|(x, y)| [value(x, y); 4]).flat_map(f32::to_le_bytes).collect();
        gpu.queue.write_texture(
            texture.as_image_copy(),
            &bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 16), rows_per_image: None },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        texture
    }

    /// Draw `fragment` over all of `outputs`, its inputs from binding 0 and
    /// then its constants, as the executor binds a full-screen stage.
    fn draw_over(gpu: &crate::rasterizer::rasterizer::Gpu, fragment: &str, inputs: &[&wgpu::Texture], constants: Option<&[[f32; 4]]>, outputs: &[&wgpu::Texture]) {
        let source = format!(
            "{fragment}\n@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n    return vec4<f32>(p * 2.0 - 1.0, 0.5, 1.0);\n}}\n"
        );
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("threshold"), source: wgpu::ShaderSource::Wgsl(source.into()) });
        let targets: Vec<_> = outputs.iter().map(|t| Some(wgpu::ColorTargetState { format: t.format(), blend: None, write_mask: wgpu::ColorWrites::ALL })).collect();
        let pipeline = gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("threshold"),
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs_main"), compilation_options: Default::default(), targets: &targets }),
            multiview_mask: None,
            cache: None,
        });
        let view = |texture: &wgpu::Texture| texture.create_view(&wgpu::TextureViewDescriptor::default());
        let views: Vec<_> = inputs.iter().map(|t| view(t)).collect();
        let block: Vec<u8> = constants.unwrap_or(&[]).iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        let buffer = constants.map(|_| gpu.buffer_with_contents("threshold constants", &block, wgpu::BufferUsages::UNIFORM));
        let resources = views.iter().map(wgpu::BindingResource::TextureView).chain(buffer.iter().map(|b| b.as_entire_binding()));
        let entries: Vec<_> = resources.enumerate().map(|(at, resource)| wgpu::BindGroupEntry { binding: at as u32, resource }).collect();
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("threshold"), layout: &pipeline.get_bind_group_layout(0), entries: &entries });
        let drawn: Vec<_> = outputs.iter().map(|t| view(t)).collect();
        let attachments: Vec<_> = drawn
            .iter()
            .map(|view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })
            })
            .collect();
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("threshold") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("threshold"),
                color_attachments: &attachments,
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([encoder.finish()]);
    }

    /// A float texture's texels, row by row.
    fn float_texels(gpu: &crate::rasterizer::rasterizer::Gpu, texture: &wgpu::Texture) -> Vec<[f32; 4]> {
        let bytes = crate::rasterizer::rasterizer_readback::read_back(gpu, texture, wgpu::TextureAspect::All, 0, 0).expect("the texture reads back");
        let floats: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        floats.as_chunks::<4>().0.to_vec()
    }

    fn wgsl(stage: &ShaderStage) -> String {
        let StageSource::Wgsl(source) = &stage.source else { panic!("{}: wgsl", stage.label) };
        source.to_string()
    }

    /// Each game's bloom and exposure of a light drawn into the frame's own
    /// two lit targets and through its own two thresholds: up to 1 the 8-bit
    /// main target's value, above it the dark target's 128 times as much, in
    /// its steps. A light past the dark target's range is held at its end,
    /// an infinity too, and a NaN is black (H3-RECT, 010_jungle: one
    /// non-finite pixel turned its block NaN, which the blurs spread).
    #[test]
    fn both_games_meter_what_the_two_lit_targets_hold() {
        use crate::render::views::render_player_view::{DARK_TARGET, halo3_frame};
        use crate::render::views::render_player_view_odst::{OdstFrameExtras, odst_frame};
        use blam_tags::math::color_math::{linear_to_srgb, srgb_to_linear};

        const LIT_PASS: &str = r"
@group(0) @binding(0) var light: texture_2d<f32>;
struct Lit {
    @location(0) color: vec4<f32>,
    @location(1) dark_color: vec4<f32>,
}
@fragment fn fs_main(@builtin(position) frag: vec4<f32>) -> Lit {
    let c = textureLoad(light, vec2<i32>(frag.xy), 0);
    return Lit(c, c / 128.0);
}
";
        let Some(gpu) = crate::harness::device::gpu_for("both_games_meter_what_the_two_lit_targets_hold") else { return };
        let values = CameraFxValues::default();
        let chain = values.post_chain();
        // What each target gives back of a value it was written.
        let srgb8 = |v: f32| srgb_to_linear((linear_to_srgb(v) * 255.0).round() / 255.0);
        let unorm10 = |v: f32| (v.min(1.0) * 1023.0).round() / 1023.0;
        // A GPU may give an sRGB texel back in 12-bit linear steps.
        let step = 0.5 / 4096.0 * DARK_COLOR_MULTIPLIER;
        let halo3_dark = |light: f32| srgb8(light / DARK_COLOR_MULTIPLIER) * DARK_COLOR_MULTIPLIER;
        let odst_dark = |light: f32| odst_threshold_decode(4.0 * unorm10(light / DARK_COLOR_MULTIPLIER)) * DARK_COLOR_MULTIPLIER;
        type Stored<'a> = &'a dyn Fn(f32) -> f32;
        let games: [(&str, FrameDesc, Stored); 2] = [
            ("Halo 3", halo3_frame(&chain, &[], &[]), &halo3_dark),
            ("ODST", odst_frame(&chain, &[], &[], &OdstFrameExtras::default()).0, &odst_dark),
        ];
        let TargetRef::Frame(dark_target) = DARK_TARGET else { panic!("a frame target") };
        let (scene, level) = ([16, 16], [4, 4]);
        for (game, frame, dark) in games {
            let lit = [frame.hdr_format(gpu), frame.targets[dark_target as usize].format];
            let [first, second] = ["halo3 bloom threshold", "halo3 bloom threshold LDR"].map(|name| {
                let stage = frame.stages.iter().find(|s| s.name == name).unwrap_or_else(|| panic!("{game}: {name}"));
                let shader = frame.shaders.iter().find(|s| Some(s.id()) == stage.kind.full_screen_shader()).expect("the stage's shader");
                (wgsl(shader), stage.kind.full_screen_constants().expect("the threshold's constants"))
            });
            for light in [0.25, 0.4, 1.0, 5.0, 100.0, 200.0, f32::INFINITY, f32::NAN] {
                let source = filled_texture(gpu, scene, |_, _| light);
                let [main, dark_texture] = lit.map(|format| threshold_texture(gpu, format, scene));
                draw_over(gpu, LIT_PASS, &[&source], None, &[&main, &dark_texture]);
                let [small, out] = [(); 2].map(|()| threshold_texture(gpu, wgpu::TextureFormat::Rgba32Float, level));
                draw_over(gpu, &first.0, &[&dark_texture], Some(first.1), &[&small]);
                draw_over(gpu, &second.0, &[&small, &main], Some(second.1), &[&out]);
                let held = if light.is_nan() { 0.0 } else { light };
                let intensity = srgb8(held).max(dark(held));
                let bloom = bloom_threshold([intensity; 3], values.bloom_threshold(), values.bloom_inherent)[0];
                for got in float_texels(gpu, &out) {
                    assert!(got.iter().all(|v| v.is_finite()), "{game}, {light}: {got:?}");
                    assert!((got[0] - bloom).abs() < 2e-3 * bloom.max(1.0) + step, "{game}, {light}: bloom {} vs {bloom}", got[0]);
                    assert!((got[3] - intensity).abs() < 2e-3 * intensity.max(1.0) + step, "{game}, {light}: intensity {} vs {intensity}", got[3]);
                    // An ordinary scene's light is metered as it is, but for
                    // the targets' steps.
                    assert!(light > 1.0 || light.is_nan() || (got[3] - light).abs() < 0.04, "{game}, {light}: {}", got[3]);
                }
            }
        }
    }

    /// Where the second threshold reads, with the curve switched off (no
    /// threshold, everything inherent): its taps stand a texel of the level
    /// from the center each way, so a lit pixel in one texel's middle shows
    /// in the four diagonal ones, and the first threshold's level is read at
    /// a corner between four texels, the row below in the picture (the
    /// targets' row before).
    #[test]
    fn the_second_threshold_reads_a_level_texel_apart_and_at_the_corner() {
        let Some(gpu) = crate::harness::device::gpu_for("the_second_threshold_reads_a_level_texel_apart_and_at_the_corner") else { return };
        let shader = wgsl(&threshold_ldr_stage().stage);
        let (scene, level) = ([16, 16], [4, 4]);
        let read = |main: &dyn Fn(u32, u32) -> f32, dark: &dyn Fn(u32, u32) -> f32| {
            let out = threshold_texture(gpu, wgpu::TextureFormat::Rgba32Float, level);
            draw_over(gpu, &shader, &[&filled_texture(gpu, level, dark), &filled_texture(gpu, scene, main)], Some(&[[0.0, 1.0, 0.0, 0.0]]), &[&out]);
            float_texels(gpu, &out)
        };
        let lit = |at: [u32; 2]| move |x: u32, y: u32| if [x, y] == at { 1.0 } else { 0.0 };
        let black = |_: u32, _: u32| 0.0;
        let main = read(&lit([6, 6]), &black);
        let dark = read(&black, &lit([1, 1]));
        for (at, (main, dark)) in main.iter().zip(&dark).enumerate() {
            let (x, y) = (at % 4, at / 4);
            // A quarter of the pixel in a tap, one of four taps.
            let from_main = if [0, 2].contains(&x) && [0, 2].contains(&y) { 1.0 / 16.0 } else { 0.0 };
            let from_dark = if [0, 1].contains(&x) && [1, 2].contains(&y) { 1.0 / 4.0 } else { 0.0 };
            assert!((main[0] - from_main).abs() < 1e-5 && (main[3] - from_main).abs() < 1e-5, "main at {x}, {y}: {main:?}");
            assert!((dark[0] - from_dark).abs() < 1e-5 && (dark[3] - from_dark).abs() < 1e-5, "dark at {x}, {y}: {dark:?}");
        }
    }

    /// H3-ORBS: a live view's post chain, frame after frame, as the camera
    /// turns and the meter moves the exposure, with SSAO and lightshafts on:
    /// every frame's shaders are the first frame's (so no new pipeline is
    /// asked for), and the values that moved are in the constants. The
    /// control: the threshold's, the lightshaft mask's and the SSAO's
    /// constants are another value each frame, so written into the source,
    /// as they were, each frame was that many new shaders.
    #[test]
    fn a_turning_live_view_with_a_moving_exposure_keeps_its_post_shaders() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        use std::collections::HashSet;
        const FRAMES: usize = 12;
        let base = CameraFxValues {
            exposure: Exposure { auto: true, ..CameraFxValues::default().exposure },
            lightshafts: Lightshafts::defaults(true),
            ssao: Ssao::filled(true),
            // MCC starts `ssao_enable` at 0 (off); the console's 1 runs it.
            ssao_console: SsaoConsole::On,
            // 040_voi's `voi_camera` (anti-bloom 0.2): above 0 stops the
            // threshold follows the exposure.
            anti_bloom: 0.2,
            ..CameraFxValues::default()
        };
        let chains: Vec<PostChain> = (0..FRAMES)
            .map(|k| {
                let camera = FlyingCamera { yaw: 0.3 * k as f32, pitch: 0.4 - 0.05 * k as f32, ..FlyingCamera::default() };
                let values = CameraFxValues { metered: Some(3.0 - 0.013 * k as f32), ..base };
                values.with_view(&camera.view([1280, 720])).post_chain()
            })
            .collect();
        assert!(chains.iter().all(|c| c.lightshafts.is_some() && c.ssao.is_some()), "SSAO and lightshafts run");
        let ids = |c: &PostChain| c.stages().iter().map(ShaderStage::id).collect::<Vec<_>>();
        let first = ids(&chains[0]);
        let every: HashSet<ShaderId> = chains.iter().flat_map(ids).collect();
        println!("{FRAMES} frames: {} shaders in all, {} in the first", every.len(), first.len());
        assert_eq!(every, first.iter().copied().collect::<HashSet<_>>(), "every frame draws the first frame's shaders");
        #[allow(clippy::type_complexity, reason = "a one-off type, spelled where it is used")]
        let distinct = |f: &dyn Fn(&PostChain) -> Option<Arc<[[f32; 4]]>>| chains.iter().map(|c| format!("{:?}", f(c))).collect::<HashSet<_>>().len();
        let thresholds = distinct(&|c| c.threshold.constants.clone());
        let masks = distinct(&|c| c.lightshafts.as_ref().and_then(|l| l.mask.constants.clone()));
        let ssao = distinct(&|c| c.ssao.as_ref().and_then(|s| s.ssao.constants.clone()));
        println!("distinct constants over the frames: threshold {thresholds}, lightshaft mask {masks}, ssao {ssao}");
        assert_eq!((thresholds, masks, ssao), (FRAMES, FRAMES, FRAMES), "control: each frame's values moved");
    }

    /// The post chain's shaders parse as WGSL, and another set of values is
    /// the same shaders with other constants: another bloom point is another
    /// threshold constant, not another threshold shader (H3-ORBS).
    #[test]
    fn the_post_chain_is_valid_wgsl_and_takes_its_values_as_constants() {
        let a = CameraFxValues::default().post_chain();
        let other = CameraFxValues { bloom_point: 3.0, ..CameraFxValues::default() };
        let b = other.post_chain();
        assert_eq!(a.threshold.id(), b.threshold.id(), "another threshold is the same shader");
        assert_ne!(a.threshold.constants, b.threshold.constants, "with another threshold constant");
        assert_eq!(a.composite.id(), b.composite.id(), "the composite reads no value");
        for stage in a.stages() {
            let StageSource::Wgsl(source) = &stage.source else { panic!("wgsl") };
            let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}: {e}", stage.label));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}: {e:?}", stage.label));
        }
        // Two threshold passes, ten bloom passes, the exposure surface, the
        // composite.
        assert_eq!(a.stages().len(), 14);
    }

    /// F11-SUN: the coarse bloom levels are blurred in their own texels. A
    /// 1D model of the chain, each pass as its shader reads (bilinear level
    /// reads, the gaussian reduce, the five-tap blurs, the bilinear add), on
    /// an 8-pixel sun of 50: its bloom falls away from the sun on both sides
    /// and still reaches 200 px. The control, the old rule (11 taps of the
    /// small level 4, 16 and 64 pixels apart), rises again 64 pixels out:
    /// the grid of copies around riverworld's sun.
    #[test]
    fn the_coarse_bloom_levels_do_not_tile_a_bright_sun() {
        const W: usize = 1024;
        fn bilinear(t: &[f32], q: f32) -> f32 {
            let b = q - 0.5;
            let i = b.floor();
            let f = b - i;
            let at = |k: f32| t[(k.max(0.0) as usize).min(t.len() - 1)];
            at(i) * (1.0 - f) + at(i + 1.0) * f
        }
        fn reduce(t: &[f32], len: usize) -> Vec<f32> {
            (0..len).map(|c| {
                let q = (c as f32 + 0.5) * 4.0;
                0.25 * bilinear(t, q - 2.0) + 0.5 * bilinear(t, q) + 0.25 * bilinear(t, q + 2.0)
            }).collect()
        }
        fn blur(t: &[f32]) -> Vec<f32> {
            let taps = [(-4.1f32, 10.0f32), (-2.3, 120.0), (-0.5, 252.0), (1.3, 120.0), (3.1, 10.0)];
            let pass = |t: &[f32], shift: f32| -> Vec<f32> {
                (0..t.len()).map(|c| taps.iter().map(|(o, w)| w * bilinear(t, c as f32 + shift + o)).sum::<f32>() / 512.0).collect()
            };
            // Across at y + 0.5 then down at x + 0.5: along x, the second is
            // the same kernel half a texel over.
            let across = pass(t, 0.5);
            pass(&across, 1.0)
        }
        fn add(fine: &[f32], coarse: &[f32]) -> Vec<f32> {
            (0..fine.len()).map(|c| fine[c] + bilinear(coarse, (c as f32 + 0.5) / 4.0)).collect()
        }
        let mut hdr = vec![0.0f32; W];
        hdr[508..516].fill(50.0);
        let n = |s: usize| W.div_ceil(s);
        let small: Vec<f32> = (0..n(4)).map(|i| hdr[i * 4..(i * 4 + 4).min(W)].iter().sum::<f32>() / 4.0).collect();
        let tiny = reduce(&small, n(16));
        let mini = blur(&reduce(&tiny, n(64)));
        let tiny2 = blur(&add(&tiny, &mini));
        let small2 = blur(&add(&small, &tiny2));
        let game: Vec<f32> = (0..W).map(|p| bilinear(&small2, (p as f32 + 0.5) / 4.0)).collect();
        let weights = BLUR_WEIGHTS.map(|w| w / 1024.0);
        let sparse = |step: i64| -> Vec<f32> {
            (0..W as i64)
                .map(|p| (0..11).map(|k| weights[k] * small[((p + (k as i64 - 5) * step).clamp(0, W as i64 - 1) as usize) / 4]).sum())
                .collect()
        };
        let (s4, s16, s64) = (sparse(4), sparse(16), sparse(64));
        let old: Vec<f32> = (0..W).map(|p| s4[p] + s16[p] + s64[p]).collect();
        let falls_away = |v: &[f32]| {
            let peak = (0..W).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap_or(0);
            let tolerance = v[peak] * 1e-4;
            (peak..W - 1).all(|p| v[p + 1] <= v[p] + tolerance) && (1..=peak).all(|p| v[p - 1] <= v[p] + tolerance)
        };
        println!("game: {:?}; old: {:?}", [0, 32, 64, 128, 200].map(|d| game[512 + d]), [0, 32, 40, 64, 128].map(|d| old[512 + d]));
        assert!(falls_away(&game), "the game's chain falls away from the sun");
        assert!(game[712] > 0.1, "and the mini level still spreads it 200 px");
        assert!(!falls_away(&old), "the control: the old taps rise again 64 px out");
        assert!(old[576] > old[552]);
    }

    /// The composite's colouring (`default_ps`): the identity and contrast 1
    /// write the composite's source as before, bit for bit (the control);
    /// a contrast of 2 makes the colouring stage, which validates, and its
    /// CPU twin keeps a colour through the identity and scales grey by
    /// `pow(l, γ)/l` about its mean.
    #[test]
    fn the_composite_colours_by_the_screen_only_when_it_has_one() {
        use blam_sim::effects::screen_effect::Gen3ScreenSettings;
        let plain = CameraFxValues::default().post_chain();
        let StageSource::Wgsl(source) = &plain.composite.stage.source else { panic!("wgsl") };
        assert!(!source.contains("hue_saturation"), "no screen effect: the composite unchanged");
        assert!(source.contains("let c = min(ldr + max(bloom, vec3<f32>(0.0)), vec3<f32>(1.0));"));
        assert!(!ScreenFx::from_settings(&Gen3ScreenSettings::default()).colours());
        assert_eq!(ScreenFx::from_settings(&Gen3ScreenSettings::default()), ScreenFx::default());

        // The identity matrix with contrast 2.
        let identity = Gen3ScreenSettings::default().color_matrix();
        let screen = ScreenFx { exposure_boost: 0.0, hue_saturation: identity, contrast: 2.0 };
        let values = CameraFxValues { screen, ..CameraFxValues::default() };
        let chain = values.post_chain();
        validate(&chain.composite.stage);
        let StageSource::Wgsl(source) = &chain.composite.stage.source else { panic!("wgsl") };
        assert!(source.contains("hue_saturation"));
        let out = screen_colour(&ScreenFx { contrast: 1.0, ..screen }, [0.2, 0.4, 0.6]);
        assert!((out[0] - 0.2).abs() < 1e-5 && (out[2] - 0.6).abs() < 1e-5, "the identity matrix keeps the colour: {out:?}");
        let mean = screen_colour(&screen, [0.5; 3]);
        let l = 0.5f32 * 3.0 * 0.333;
        assert!((mean[0] - 0.5 * l.powf(2.0) / l).abs() < 1e-5, "contrast 2 about the mean: {mean:?}");
    }

    fn validate(stage: &ShaderStage) {
        let StageSource::Wgsl(source) = &stage.source else { panic!("wgsl") };
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}: {e}", stage.label));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}: {e:?}", stage.label));
    }

    /// A free camera at the origin looking along +x, 640×360.
    fn view_along_x() -> View {
        let camera = blam_sim::camera::flying_camera::FlyingCamera {
            position: blam_tags::math::RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
            yaw: 0.0,
            pitch: 0.0,
            fov_y: 1.2,
            speed: 1.0,
        };
        camera.view([640, 360])
    }

    /// The LUT `update_color_grading` stores: grading off is the lattice
    /// `i/16` truncated (entry 15 is 239, not 255); enabled with no block is
    /// the same through the HSL round trip; brightness 0.5 lifts the middle
    /// grey (8/16) to 0.75 (byte 191), contrast 0.5 spreads it; the control,
    /// the same struct with `enable` clear, stays at 127.
    /// FRAME-PERF: the graded composite reads its LUT from its constants,
    /// after the screen colouring's rows, every entry exact; its source
    /// holds no per-invocation array (s3d_reactor's composite initialised
    /// 16 KB a pixel and took 580 ms a frame). The control: the ungraded
    /// composite takes no LUT rows.
    #[test]
    fn the_graded_composite_reads_its_lut_from_constants() {
        let grading = ColorGrading { enabled: true, brightness_contrast: Some([0.3, 0.2]), ..ColorGrading::OFF };
        let lut = grading_lut(&grading);
        let unpack = |rows: &[[f32; 4]]| -> Vec<[u8; 3]> {
            rows.iter().flatten().map(|&v| {
                let v = v as u32;
                [(v & 255) as u8, (v >> 8 & 255) as u8, (v >> 16 & 255) as u8]
            }).collect()
        };
        for (screen, base) in [(ScreenFx::default(), 0), (ScreenFx { contrast: 1.5, ..ScreenFx::default() }, 5)] {
            let shader = composite_stage(Some(&lut), true, &screen);
            let StageSource::Wgsl(source) = &shader.stage.source else { panic!("wgsl") };
            assert!(!source.contains("var<private>"), "no per-invocation array");
            let rows = shader.constants.as_deref().expect("constants");
            assert_eq!(rows.len(), base + 1024);
            assert_eq!(unpack(&rows[base..]), lut, "every entry exact after {base} colour rows");
            validate(&shader.stage);
        }
        let plain = composite_stage(None, true, &ScreenFx::default());
        assert!(plain.constants.is_none(), "control: no grading, no rows");
    }

    /// The passes are made only when they run: lightshafts with the tag's
    /// `enable` and a view; SSAO only when the console says so (MCC: never
    /// by default), even with the tag's `enable` set (the default tag's
    /// fill). Every new shader is valid WGSL, the graded composite included,
    /// and the linear composite differs from the screen one.
    #[test]
    fn the_extra_passes_are_made_only_when_they_run() {
        let view = view_along_x();
        let base = CameraFxValues::default().with_view(&view);
        assert!(base.ssao.enabled, "the default tag's fill enables SSAO");
        let chain = base.post_chain();
        assert!(chain.ssao.is_none(), "the console's 0 keeps it off");
        assert!(chain.lightshafts.is_none());
        let tag = CameraFxValues { ssao_console: SsaoConsole::Tag, ..base };
        assert!(tag.post_chain().ssao.is_some());
        let off = CameraFxValues { ssao_console: SsaoConsole::Tag, ssao: Ssao::filled(false), ..base };
        assert!(off.post_chain().ssao.is_none(), "−1 reads the tag's bit");
        let shafts = CameraFxValues { lightshafts: Lightshafts::defaults(true), ..base };
        let with = shafts.post_chain();
        let lightshafts = with.lightshafts.as_ref().expect("enabled with a view");
        assert!(CameraFxValues { view: None, ..shafts }.post_chain().lightshafts.is_none(), "no view, no pass");
        assert_ne!(with.composite.id(), chain.composite.id(), "the composite then writes linear colour");
        let graded = CameraFxValues { grading: ColorGrading { enabled: true, brightness_contrast: Some([0.3, 0.2]), ..ColorGrading::OFF }, ..base };
        let graded_chain = graded.post_chain();
        assert_ne!(graded_chain.composite.id(), chain.composite.id());
        validate(&graded_chain.composite.stage);
        for shader in lightshafts.shaders() {
            validate(&shader.stage);
        }
        let ssao = tag.post_chain().ssao.expect("on");
        validate(&ssao.ssao.stage);
        validate(&ssao.blur.stage);
        assert_eq!(with.stages().len(), 19);
        assert_eq!(tag.post_chain().stages().len(), 16);
        validate(&chain.exposure.stage);
        validate(&chain.bloom.mini.stage);
    }

    /// `render_ssao`'s constants, with MCC's single normal row (the camera's
    /// up, negated) and the noise texture's truncated bytes.
    #[test]
    fn ssao_constants_follow_render_ssao() {
        let view = view_along_x();
        let c = SsaoConstants::new(&Ssao::filled(true), &view);
        assert_eq!(c.texcoord_scale, [160.0, 90.0]);
        assert_eq!(c.params, [0.75, 16.0, 2.0, 1.0]);
        assert!((c.frustum[1] - 2.0 * (0.6f32).tan()).abs() < 1e-4, "{:?}", c.frustum);
        assert!((c.frustum[0] - c.frustum[1] * 640.0 / 360.0).abs() < 1e-4);
        assert!((c.mv1[2] + 1.0).abs() < 1e-5 && c.mv1[0].abs() < 1e-5, "−up: {:?}", c.mv1);
        let noise = ssao_noise();
        // Entry 0: rndTab 0 → angle −π: cos −1, sin 0 → (0.5, 0.5, 0, 0) bytes 127, 127, 0, 0.
        assert_eq!(noise[0].map(|v| (v * 255.0).round() as u8), [127, 127, 0, 0]);
        assert_ne!(noise[0], noise[1]);
    }

    /// CAVE-SUN: the exposure surface weights the lower screen as the game
    /// does. The bitmap's heavy rows (5–8 of 10) are the lower screen in
    /// D3D (texture coordinate 0 the top), and the scene's targets hold the
    /// bottom row first, so a mini bright in its bottom half meters
    /// brighter than one bright in its top half. Read the other way (the
    /// weights at `v`), the order flipped. The control: the bitmap's lower
    /// rows outweigh its upper rows, the direction the game takes.
    #[test]
    fn the_exposure_surface_weights_the_lower_screen() {
        let lower: u32 = EXPOSURE_WEIGHTS[90..].iter().map(|&w| u32::from(w)).sum();
        let upper: u32 = EXPOSURE_WEIGHTS[..90].iter().map(|&w| u32::from(w)).sum();
        assert!(lower > upper, "control: the bitmap's lower rows weigh more ({lower} against {upper})");
        if !bloom_levels_own_size() {
            return;
        }
        let Some(gpu) = crate::harness::device::gpu_for("the_exposure_surface_weights_the_lower_screen") else { return };
        let stage = exposure_stage(0.4);
        let StageSource::Wgsl(fs) = &stage.stage.source else { panic!("wgsl") };
        let constants = stage.constants.clone().expect("the sensitivity");
        let size = [18, 10];
        let bottom = meter_mini(gpu, fs, Some(&constants), size, |row| if row < 5 { 1.0 } else { 0.01 });
        let top = meter_mini(gpu, fs, Some(&constants), size, |row| if row >= 5 { 1.0 } else { 0.01 });
        println!("bottom bright {bottom}, top bright {top}");
        assert!(bottom > top + 0.1, "the lower screen weighs more: bottom-bright {bottom} against top-bright {top}");
    }

    /// The exposure surface's weights are the kit's
    /// `auto_exposure_weight` bitmap (green).
    #[test]
    fn the_exposure_weights_are_the_kits_bitmap() {
        use blam_tags::game::GameId;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo3).unwrap_or_default();
        let file = tags.join("shaders/default_bitmaps/bitmaps/auto_exposure_weight.bitmap");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let tag = blam_tags::TagFile::read(&file).expect("the bitmap reads");
        let bitmap = blam_tags::bitmap::Bitmap::new(&tag).expect("a bitmap");
        let image = bitmap.image(0).expect("one image");
        assert_eq!((image.width(), image.height()), (18, 10));
        let rgba = blam_tags::bitmap::decode::decode_to_rgba8(image.format().expect("a format"), 18, 10, image.pixel_bytes().expect("pixels"), bitmap.p8_palette())
            .expect("decodes");
        let green: Vec<u8> = rgba.as_chunks::<4>().0.iter().map(|p| p[1]).collect();
        assert_eq!(green, EXPOSURE_WEIGHTS.to_vec());
    }
}

// ---- from Baboon app/model_preview/next/games/halo3/object_screen.rs

// Halo 3's (and ODST's) object screen effects on the wgpu renderer
// (OF-H3): the GL preview's `screen_effect_sample` ahead of the scene
// (`gen3/pipeline/stages.rs`) and the frame's end, `finish_picture`
// (`gen3/pipeline/finish.rs`: `render_screen_shaders`, then the blur).
//
// - **Sample.** [`Halo3ScreenEffects::sample`] runs the GL preview's own
//   `gen3_screen_settings` over the object's `gen3.screen_effects` from the
//   frame's camera, with the object's function values and pose and an
//   [`EffectOnsets`] kept across frames (the GL slot's `effect_onsets`).
//   Its settings feed the composite (`H3Game::draw_composite`'s exposure,
//   gamma, hue and saturation, view scale: [`CompositeSettings::from_screen`]),
//   and its blur and `shader_screen` list feed the frame's end.
// - **Blur** (`c_player_view::render_postprocess_blur`; ODST's
//   `horizontal blur` and `vertical blur`, which Halo 3's definitions do
//   not have): the finished picture copied upright, then `blur.frag` over
//   it, a 17 × 17 Gaussian of taps `spread · 8 / 4` texels apart, mixed
//   over the picture by its cover. Halo 3 and ODST blur light
//   (`Gen3BlurSpace::Light`: the GL's `SRGB8_ALPHA8` copy decodes on its
//   filtered reads and the blend runs with `FRAMEBUFFER_SRGB` on). The LDR
//   target here holds the encoded picture in `Rgba8Unorm`, so the pass
//   decodes each texel before its bilinear read (a full-screen input is
//   read by `textureLoad`), mixes in light against the picture's own pixel
//   (read from the copy, which is the picture), and writes the encoded
//   result with the alpha kept (`color_mask(.., false)`): the GL's blend,
//   done in the shader. The kernel is symmetric, so the GL's bottom-up rows
//   read the same taps.
// - **Screen shaders** (S4-SCREEN, [`super::object_screen_shaders`]): each
//   `shader_screen` at the frame's end (ODST's; Halo 3's definitions name
//   none) draws its material's `default` pass over the picture, before the
//   blur, at the definition's falloff as the material's `alpha`, over a
//   fresh copy of the picture: [`Halo3ScreenEffects::with_shaders`] carries
//   them, [`Halo3ScreenEffects::bake_shaders`] places them each bake, and
//   [`Halo3ScreenEffects::add_shader_stages`] puts their slots after the
//   composite ([`add_screen_stages`] then puts the blur after them).
use std::sync::{Mutex, PoisonError};

use crate::render::views::object_view::CompositeSettings;

use blam_sim::render::render_view::camera_view_frame;
use blam_sim::effects::effects::EffectOnsets;
use crate::render::render::ModelGpuFrame;
use blam_sim::effects::screen_effect::Gen3ScreenSettings;
use blam_sim::effects::screen_effect::Gen3ScreenShader;
use blam_sim::effects::screen_effect::gen3_screen_settings;
use crate::render::render_stages::FrameDesc;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::TargetDesc;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::TargetSet;

/// The copy of the finished picture the frame's end reads.
pub const SCREEN_COPY: &str = "screen copy";
/// The blur's stages.
pub const SCREEN_BLUR_COPY: &str = "screen blur copy";
pub const SCREEN_BLUR: &str = "screen blur";

#[derive(Default)]
struct Sampled {
    onsets: EffectOnsets,
    settings: Option<Gen3ScreenSettings>,
    shaders: Vec<Gen3ScreenShader>,
}

/// The object's screen effects as last sampled (module doc), with its
/// screen shaders when it has any.
#[derive(Default)]
pub struct Halo3ScreenEffects {
    state: Mutex<Sampled>,
    shaders: Option<Halo3ScreenShaders>,
}

impl Halo3ScreenEffects {
    /// Effects drawing `shaders` at the frame's end
    /// ([`Halo3ScreenShaders::attach`]; none: no screen shader drawn).
    pub fn with_shaders(shaders: Option<Halo3ScreenShaders>) -> Self {
        Self { state: Mutex::default(), shaders }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Sampled> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `screen_effect_sample` for `frame` (module doc).
    pub fn sample(&self, frame: &ModelGpuFrame) {
        let view = camera_view_frame(&frame.camera);
        let bones = frame.bones.as_ref().map(|bones| bones.as_slice());
        let values = |object: u8| frame.function_values_of_object(object);
        let mut state = self.lock();
        let (settings, shaders) = gen3_screen_settings(&frame.preview.gen3.screen_effects, values, &mut state.onsets, bones, &view, frame.time);
        state.settings = Some(settings);
        state.shaders = shaders;
    }

    /// The settings last sampled (the defaults before the first).
    pub fn settings(&self) -> Gen3ScreenSettings {
        self.lock().settings.unwrap_or_default()
    }

    /// What the composite reads of them.
    pub fn composite_settings(&self) -> CompositeSettings {
        CompositeSettings::from_screen(&self.settings())
    }

    /// The blur's spread by axis and cover, if any.
    pub fn blur(&self) -> Option<([f32; 2], f32)> {
        self.settings().blur()
    }

    /// The `shader_screen`s drawing at the frame's end that the last bake
    /// left undrawn: every one without screen shader materials, else those
    /// [`Self::bake_shaders`] placed none for.
    #[cfg(any(test, feature = "test-support"))]
    pub fn screen_shaders(&self) -> usize {
        let ends = self.lock().shaders.iter().filter(|shader| shader.at_frame_end()).count();
        self.shaders.as_ref().map_or(ends, |own| own.shaders.undrawn())
    }

    /// The screen shaders placed for the last sample's list, with the
    /// engine's globals at `size` (call after [`Self::sample`]).
    pub fn bake_shaders(&self, frame: &ModelGpuFrame, size: [u32; 2]) {
        if let Some(own) = &self.shaders {
            let shaders = self.lock().shaders.clone();
            own.bake(frame, &shaders, size);
        }
    }

    /// The screen shaders' triangles the last bake draws.
    pub fn shader_instances(&self) -> Vec<(u32, f32)> {
        self.shaders.as_ref().map(|own| own.shaders.instances()).unwrap_or_default()
    }

    /// The screen shaders' slots after the composite of `desc` (before
    /// [`add_screen_stages`], which puts the blur after them).
    pub fn add_shader_stages(&self, desc: &mut FrameDesc) {
        if let Some(own) = &self.shaders {
            own.insert_stages(desc);
        }
    }
}

fn literal(value: f32) -> String {
    if value.is_finite() { format!("{value:?}") } else { "0.0".to_owned() }
}

/// `blur.frag` in light, blended in the shader (module doc), at `spread`
/// and `cover`.
pub fn blur_wgsl(spread: [f32; 2], cover: f32) -> String {
    format!(
        r#"@group(0) @binding(0) var picture: texture_2d<f32>;

const SPREAD: vec2<f32> = vec2<f32>({sx}, {sy});
const COVER: f32 = {cover};

fn decode(c: vec3<f32>) -> vec3<f32> {{
    let low = c / 12.92;
    let high = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}}

fn encode(light: vec3<f32>) -> vec3<f32> {{
    let l = clamp(light, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = l * 12.92;
    let high = 1.055 * pow(l, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(high, low, l <= vec3<f32>(0.0031308));
}}

fn texel(at: vec2<i32>, size: vec2<i32>) -> vec3<f32> {{
    return decode(textureLoad(picture, clamp(at, vec2<i32>(0), size - vec2<i32>(1)), 0).rgb);
}}

// An sRGB texture's LINEAR, CLAMP_TO_EDGE read: each texel decoded, then
// filtered.
fn bilinear(uv: vec2<f32>, size: vec2<i32>) -> vec3<f32> {{
    let q = uv * vec2<f32>(size) - vec2<f32>(0.5);
    let base = floor(q);
    let f = q - base;
    let i = vec2<i32>(base);
    let a = texel(i, size);
    let b = texel(i + vec2<i32>(1, 0), size);
    let c = texel(i + vec2<i32>(0, 1), size);
    let d = texel(i + vec2<i32>(1, 1), size);
    return mix(mix(a, b, vec3<f32>(f.x)), mix(c, d, vec3<f32>(f.x)), vec3<f32>(f.y));
}}

@fragment
fn fs_halo3_screen_blur(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let size = vec2<i32>(textureDimensions(picture));
    let pixel = vec2<f32>(1.0) / vec2<f32>(size);
    let place = frag.xy * pixel;
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    for (var y = -8; y <= 8; y++) {{
        for (var x = -8; x <= 8; x++) {{
            let at = vec2<f32>(f32(x), f32(y)) / 4.0;
            let weight = exp(-0.5 * dot(at, at));
            sum += bilinear(place + at * SPREAD * pixel * 8.0, size) * weight;
            total += weight;
        }}
    }}
    let here = textureLoad(picture, vec2<i32>(frag.xy), 0);
    let light = mix(decode(here.rgb), sum / total, vec3<f32>(COVER));
    return vec4<f32>(encode(light), here.a);
}}
"#,
        sx = literal(spread[0]),
        sy = literal(spread[1]),
        cover = literal(cover),
    )
}

/// The blur's program at `spread` and `cover`.
pub fn blur_shader(spread: [f32; 2], cover: f32) -> ShaderStage {
    ShaderStage { label: "halo3 screen blur", source: StageSource::Wgsl(Arc::from(blur_wgsl(spread, cover))), entry: "fs_halo3_screen_blur".to_owned() }
}

/// The frame's end into `desc` (module doc): with a blur, the picture's
/// copy target after the frame's own, then after the composite (and the
/// screen shaders' slots) the copy and the blur over the LDR target.
/// Nothing without one.
pub fn add_screen_stages(desc: &mut FrameDesc, blur: Option<([f32; 2], f32)>) {
    let Some((spread, cover)) = blur else { return };
    let copy = TargetRef::Frame(desc.targets.len() as u32);
    desc.targets.push(TargetDesc { name: SCREEN_COPY, format: wgpu::TextureFormat::Rgba8Unorm, size: None });
    let shader = blur_shader(spread, cover);
    // After the composite, and after the screen shaders' slots
    // (`render_screen_shaders` before `render_postprocess_blur`).
    let at = desc
        .stages
        .iter()
        .rposition(|stage| is_screen_shader_stage(stage.name))
        .or_else(|| desc.stages.iter().position(|stage| stage.name == "composite"))
        .map_or(desc.stages.len(), |at| at + 1);
    let stages = [
        StageDesc { name: SCREEN_BLUR_COPY, kind: StageKind::Copy { from: TargetRef::Ldr.index(), to: copy.index() }, ..StageDesc::default() },
        StageDesc { name: SCREEN_BLUR, kind: StageKind::FullScreen(shader.id()), targets: TargetSet { color: vec![TargetRef::Ldr], depth: None, inputs: vec![copy] }, ..StageDesc::default() },
    ];
    for (offset, stage) in stages.into_iter().enumerate() {
        desc.stages.insert(at + offset, stage);
    }
    desc.shaders.push(shader);
}

/// The blur on the CPU, at one pixel of a picture of encoded bytes (`at`
/// reads a clamped texel), as `blur.frag` in light and the GL's blend give
/// it: the shader's twin, for the tests.
#[cfg(test)]
pub fn blur_pixel(at: impl Fn([i32; 2]) -> [f32; 3], size: [u32; 2], pixel: [i32; 2], spread: [f32; 2], cover: f32) -> [f32; 3] {
    let decode = |c: f32| if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
    let encode = |l: f32| {
        let l = l.clamp(0.0, 1.0);
        if l <= 0.003_130_8 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 }
    };
    let texel = |x: i32, y: i32| {
        let c = at([x.clamp(0, size[0] as i32 - 1), y.clamp(0, size[1] as i32 - 1)]);
        c.map(decode)
    };
    let bilinear = |u: f32, v: f32| {
        let (qx, qy) = (u * size[0] as f32 - 0.5, v * size[1] as f32 - 0.5);
        let (bx, by) = (qx.floor(), qy.floor());
        let (fx, fy) = (qx - bx, qy - by);
        let (ix, iy) = (bx as i32, by as i32);
        let (a, b, c, d) = (texel(ix, iy), texel(ix + 1, iy), texel(ix, iy + 1), texel(ix + 1, iy + 1));
        std::array::from_fn::<f32, 3, _>(|k| {
            let top = a[k] + (b[k] - a[k]) * fx;
            let bottom = c[k] + (d[k] - c[k]) * fx;
            top + (bottom - top) * fy
        })
    };
    let step = [1.0 / size[0] as f32, 1.0 / size[1] as f32];
    let place = [(pixel[0] as f32 + 0.5) * step[0], (pixel[1] as f32 + 0.5) * step[1]];
    let (mut sum, mut total) = ([0.0f32; 3], 0.0f32);
    for y in -8..=8 {
        for x in -8..=8 {
            let tap = [x as f32 / 4.0, y as f32 / 4.0];
            let weight = (-0.5 * (tap[0] * tap[0] + tap[1] * tap[1])).exp();
            let read = bilinear(place[0] + tap[0] * spread[0] * step[0] * 8.0, place[1] + tap[1] * spread[1] * step[1] * 8.0);
            for k in 0..3 {
                sum[k] += read[k] * weight;
            }
            total += weight;
        }
    }
    let here = texel(pixel[0], pixel[1]);
    std::array::from_fn(|k| encode(here[k] + (sum[k] / total - here[k]) * cover))
}

#[cfg(test)]
mod tests_object_screen {
    use super::*;
    use crate::render::views::object_view::features::Halo3ObjectFeatures;
    use crate::render::views::object_view::features::halo3_featured_object_frame;

    /// The program validates with its constants written in.
    #[test]
    fn the_blur_validates() {
        let source = blur_wgsl([0.5, 1.25], 0.75);
        let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}\n{source}", e.emit_to_string(&source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("the blur validates");
    }

    /// The copy and the blur go right after the composite, reading the copy
    /// into the LDR target; no blur adds nothing (the control).
    #[test]
    fn the_blur_follows_the_composite() {
        let plain = halo3_featured_object_frame(&Halo3ObjectFeatures::default(), &CompositeSettings::default(), [0.0; 3], [64, 64]);
        let mut frame = plain.clone();
        add_screen_stages(&mut frame, Some(([0.5, 0.5], 1.0)));
        let names: Vec<_> = frame.stages.iter().map(|stage| stage.name).collect();
        assert_eq!(names, ["albedo", "static lighting", "transparents", "composite", SCREEN_BLUR_COPY, SCREEN_BLUR]);
        let copy = frame.target_named(SCREEN_COPY).unwrap();
        assert_eq!(frame.stages[5].targets.inputs, [copy]);
        assert_eq!(frame.stages[5].targets.color, [TargetRef::Ldr]);
        let StageKind::FullScreen(id) = frame.stages[5].kind else { panic!("full screen") };
        assert!(frame.shaders.iter().any(|shader| shader.id() == id));
        let mut unblurred = plain.clone();
        add_screen_stages(&mut unblurred, None);
        assert_eq!(unblurred.stages.len(), plain.stages.len());
        assert_eq!(unblurred.targets.len(), plain.targets.len());
    }

    /// With screen shader slots after the composite, the blur goes after
    /// them (`render_screen_shaders`, then the blur). The control: without
    /// slots it follows the composite.
    #[test]
    fn the_blur_follows_the_screen_shaders() {
        use crate::render::screen_postprocess::ENCODE_STAGES;
        use crate::render::screen_postprocess::ScreenShaderTargets;
        use crate::render::screen_postprocess::insert_slot_stages;
        let mut frame = halo3_featured_object_frame(&Halo3ObjectFeatures::default(), &CompositeSettings::default(), [0.0; 3], [64, 64]);
        let composite = frame.stages.iter().position(|stage| stage.name == "composite").unwrap();
        let targets = ScreenShaderTargets { copy: TargetRef::Frame(frame.targets.len() as u32), light: TargetRef::Frame(frame.targets.len() as u32 + 1) };
        let end = insert_slot_stages(&mut frame, composite + 1, 1, targets);
        add_screen_stages(&mut frame, Some(([0.5, 0.5], 1.0)));
        assert_eq!(frame.stages[end - 1].name, ENCODE_STAGES[0]);
        assert_eq!(frame.stages[end].name, SCREEN_BLUR_COPY);
        assert_eq!(frame.stages[end + 1].name, SCREEN_BLUR);
    }

    /// Over stripes of stored 0 and 1 (white at even columns), a blur a
    /// texel apart in light: the kernel's share of white encoded, near 188 in
    /// bytes, as `finish.rs`'s GL test measures for the light space; half
    /// covering a white column mixes light. The control: the encoded mean
    /// (near 128) is far off.
    #[test]
    fn the_blur_works_in_light() {
        let stripes = |at: [i32; 2]| if at[0] % 2 == 0 { [1.0; 3] } else { [0.0; 3] };
        let size = [32, 4];
        let whole = blur_pixel(stripes, size, [16, 2], [0.5, 0.5], 1.0)[0];
        let byte = (whole * 255.0).round() as i32;
        assert!((byte - 188).abs() <= 3, "{byte}");
        assert!((byte - 128).abs() > 40, "the control: the encoded mean");
        let half = blur_pixel(stripes, size, [16, 2], [0.5, 0.5], 0.5)[0];
        assert!(half > whole && half < 1.0, "half cover over white: {half}");
        let none = blur_pixel(stripes, size, [17, 2], [0.5, 0.5], 0.0)[0];
        assert_eq!(none, 0.0, "no cover leaves the picture");
    }

    /// Before any sample, the defaults: no blur, the default composite.
    #[test]
    fn unsampled_is_the_default() {
        let effects = Halo3ScreenEffects::default();
        assert_eq!(effects.blur(), None);
        assert_eq!(effects.composite_settings(), CompositeSettings::default());
        assert_eq!(effects.screen_shaders(), 0);
    }
}

// ---- from Baboon app/model_preview/next/games/halo3/object_screen_shaders.rs

// The frame-end screen shaders (`shader_screen`, S4-SCREEN) on the wgpu
// renderer, shared by Halo 3/ODST (this module's [`Halo3ScreenShaders`])
// and Reach (`reach::object_screen_shaders`): the GL preview's
// `finish_picture` loop (`gen3/pipeline/finish.rs`), `render_screen_shaders`
// in the games.
//
// The GL preview, for each `shader_screen` the sampled screen effects
// return at the frame's end (`Gen3ScreenShader::at_frame_end`, in their
// `(render layer, sort order)` order, at most eight:
// `s_screen_effect_shader_sample_result`):
//
// 1. copies the picture into `behind`, turned over (`screen_copy(gl,
//    false)`: the game's texcoords run top down);
// 2. sets the material's blend (`gen3_set_blend`: colour, and alpha unless
//    the blend adds light);
// 3. draws the material's lit pass over the whole picture
//    (`Gen3Sources::screen_pass`: the `default` entry's pixel stage), with
//    the definition's falloff overlaid on the material's function values
//    as `alpha` (`screen_overlay`), `scene_ldr_texture` and the method's
//    screen-extern maps (`Gen3Material::screen_maps`, extern mode 6)
//    reading `behind`, `NEAREST` and wrapping (`Gen3Targets`).
//
// **The picture's sampler (F6-RESS).** The game samples a parameter whose
// extern mode puts the picture behind it with that parameter's own sampler:
// `render_method_submit_volatile_per_shader` sets every bitmap slot's
// address and filter from the postprocess texture before it binds the
// extern surface (Reach `reach_tag_test` 0x140819610: address 0x140847650,
// filter 0x140847990, then extern mode 6 binds surface 19; Halo 3 the same,
// Ares `render_method_submit.cpp`). Here a picture-reading binding the
// material owns takes its baked state ([`picture_sampler`]), which is also
// the state its sampler slot is grouped by (`sampler_groups`): with the
// fixed point sampler, a slot it shared with a material texture of the same
// state bound one member's sampler for both (the executor takes the slot's
// first member), so `olde_timey`'s scratches read point-sampled and
// `eerie`'s picture bilinear (switch-failures-6). `scene_ldr_texture`
// (no tag sampler) keeps [`SCREEN_COPY_SAMPLER`].
//
// `picture` and `behind` are `SRGB8_ALPHA8` and the draw runs with
// `FRAMEBUFFER_SRGB` on: the pass reads light, and blends and writes in
// light (`gen3/pipeline/targets.rs`: the games' `accum_LDR` is sRGB, so a
// screen shader's `scene_ldr_texture` decodes to light, clamped to [0, 1]
// and quantised to 8 bits).
//
// Here, per slot `i` of [`MOST_SCREEN_SHADERS`] (stages after the
// composite, before the blur):
//
// 1. **copy** ([`COPY_STAGES`]): the LDR picture (encoded bytes, OpenGL's
//    rows: finding 7) turned over and decoded into an `Rgba8UnormSrgb`
//    target, which stores the same bytes and decodes on each read, as
//    `behind`;
// 2. **under** ([`UNDER_STAGES`]): the picture decoded into an
//    `Rgba16Float` target, the draw's destination in light;
// 3. **draw** ([`DRAW_STAGES`]): the material whose shader stands `i`-th in
//    this frame's list ([`SCREEN_SHADER_ENTRIES`]`[i]`), its pass's blend
//    on that light target ([`screen_pass_state`]: the GL preview's
//    `gen3_set_blend` and alpha mask);
// 4. **encode** ([`ENCODE_STAGES`]): back into the LDR target, encoded.
//
// A slot no shader stands in this frame draws nothing, and its copy,
// under and encode give the picture back byte for byte (sRGB's 8-bit round
// trip is exact: the test `the_srgb_round_trip_keeps_every_byte`).
//
// **The vertex.** The pass is the `default` entry translated on the
// skinned vertex, as `screen_pass` translates it; its vertex stage
// (`default_vs`: `position.xy = vertex.position`, the texcoord from
// `vertex.texcoord`) is kept, fed by one triangle over the picture in
// Direct3D's clip space with the game's top-down texcoords
// ([`screen_triangle_mesh`]): the game's own `s_screen_vertex` draw. The GL
// preview replaces that stage with `screen.vert`, whose texcoord is the
// same `uv` in `xy` and `zw`; the game's `default_vs` transforms them by
// `screenspace_sampler_xform` (ODST, `xy`) and
// `screenspace_to_pixelspace_xform_vs` (Reach, `zw`), which this file sets
// to the identity, so both read `uv` as GL's do
// (`[unverified: the game's pixel-space xform]`; neither gated shader reads
// pixel space).
//
// **Not matched.** A shader the list holds twice draws once (in its first
// place); the GL preview draws it twice.

use std::collections::HashMap;

use crate::render_methods::render_method_submit::LIT;
use crate::render_methods::render_method_submit::MemberValue;
use crate::render_methods::render_method_submit::material_texture;
use crate::render_methods::render_method_submit::visit_frame_images;
use crate::render_methods::render_method_submit::pass_state;
use crate::render_methods::render_method_submit::patch_stage;
use crate::render_methods::render_method_submit::sampler_groups;
use crate::render_methods::render_method_submit::sampler_state;
use crate::rasterizer::rasterizer_vertex_definitions::skinned_layout;
use crate::render_methods::render_method_submit::write_member;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Shaders;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Vertex;
use blam_sim::objects::object_functions::FunctionValues;
use crate::rasterizer::hlsl_constant_mapping_gen3::plain_frame_values;
use blam_sim::render::parameter_animation_gen3::Gen3Animated;
use blam_tags::render_method::AlphaBlendMode;
use crate::render_methods::render_method_submit::Gen3Material;
use blam_sim::render_methods::render_method_types::Gen3Texture;
use blam_sim::render_methods::render_method_types::Gen3Value;
use blam_sim::render_methods::render_method_types::SCENE_LDR_TEXTURE;
use blam_sim::render::render_view::DepthConvention;
use blam_sim::tag_files::tag_loader::reach_read_method;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
#[cfg(test)]
use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::rasterizer::rasterizer_vertex_definitions::VertexFormat;
use blam_tags::math::real_math::Aabb;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_instance::PickId;
use crate::render::render_scene::Scene;
use crate::render_methods::render_method_submit::VertexKind;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use blam_shade::hlsl::emit::Stage;
use blam_shade::interface::{UniformBlock, WgpuInterface};
use blam_tags::tag_file_backends::TagSource;

/// `s_screen_effect_shader_sample_result`'s `shader_count` limit (the GL
/// preview's `MOST_SCREEN_SHADERS`).
pub const MOST_SCREEN_SHADERS: usize = 8;

/// The draw of the shader standing `i`-th in a frame's list.
pub const SCREEN_SHADER_ENTRIES: [EntryName; MOST_SCREEN_SHADERS] = [
    EntryName("gen3 screen shader 0"),
    EntryName("gen3 screen shader 1"),
    EntryName("gen3 screen shader 2"),
    EntryName("gen3 screen shader 3"),
    EntryName("gen3 screen shader 4"),
    EntryName("gen3 screen shader 5"),
    EntryName("gen3 screen shader 6"),
    EntryName("gen3 screen shader 7"),
];

/// The screen shaders' triangles' tag: the screen's (no other stage asks
/// a screen-tagged material for a [`SCREEN_SHADER_ENTRIES`] entry).
pub const SCREEN_SHADER_TAGS: DrawableTags = DrawableTags::SCREEN;

/// Slot `i`'s copy of the picture (`screen_copy`).
pub const COPY_STAGES: [&str; MOST_SCREEN_SHADERS] = [
    "screen shader 0 copy",
    "screen shader 1 copy",
    "screen shader 2 copy",
    "screen shader 3 copy",
    "screen shader 4 copy",
    "screen shader 5 copy",
    "screen shader 6 copy",
    "screen shader 7 copy",
];
/// Slot `i`'s picture in light, the draw's destination.
pub const UNDER_STAGES: [&str; MOST_SCREEN_SHADERS] = [
    "screen shader 0 under",
    "screen shader 1 under",
    "screen shader 2 under",
    "screen shader 3 under",
    "screen shader 4 under",
    "screen shader 5 under",
    "screen shader 6 under",
    "screen shader 7 under",
];
/// Slot `i`'s draw.
pub const DRAW_STAGES: [&str; MOST_SCREEN_SHADERS] = [
    "screen shader 0",
    "screen shader 1",
    "screen shader 2",
    "screen shader 3",
    "screen shader 4",
    "screen shader 5",
    "screen shader 6",
    "screen shader 7",
];
/// Slot `i`'s picture encoded back.
pub const ENCODE_STAGES: [&str; MOST_SCREEN_SHADERS] = [
    "screen shader 0 encode",
    "screen shader 1 encode",
    "screen shader 2 encode",
    "screen shader 3 encode",
    "screen shader 4 encode",
    "screen shader 5 encode",
    "screen shader 6 encode",
    "screen shader 7 encode",
];

/// Whether `name` is one of the screen shaders' stages.
pub fn is_screen_shader_stage(name: &str) -> bool {
    COPY_STAGES.contains(&name) || UNDER_STAGES.contains(&name) || DRAW_STAGES.contains(&name) || ENCODE_STAGES.contains(&name)
}

/// The copy's format: `behind`'s `SRGB8_ALPHA8`.
pub const SCREEN_COPY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// The draw's destination: the picture in light, blendable.
pub const SCREEN_LIGHT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// How the pass reads the copy through a binding with no tag sampler
/// (`scene_ldr_texture`): clamped and bilinear, as the game binds that
/// extern (Ares `submit_extern_texture`, `_render_method_extern_scene_ldr_texture`).
pub const SCREEN_COPY_SAMPLER: SamplerState = SamplerState::bilinear_clamp();

/// The sampler a pass binds the picture's copy with for texture `name`
/// (module doc): a parameter of the material's own (`textures`) samples
/// with its baked state, as the game sets the parameter's sampler before it
/// binds the extern surface; the rest with [`SCREEN_COPY_SAMPLER`].
pub fn picture_sampler(textures: &[Gen3Texture], name: &str) -> SamplerState {
    textures.iter().find(|texture| texture.uniform == name).map_or(SCREEN_COPY_SAMPLER, sampler_state)
}

/// The two targets the slots share.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScreenShaderTargets {
    /// The picture's copy ([`SCREEN_COPY_FORMAT`]).
    pub copy: TargetRef,
    /// The draw's destination ([`SCREEN_LIGHT_FORMAT`]).
    pub light: TargetRef,
}

const SRGB_WGSL: &str = r#"
fn decode(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}

fn encode(light: vec3<f32>) -> vec3<f32> {
    let l = clamp(light, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = l * 12.92;
    let high = 1.055 * pow(l, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(high, low, l <= vec3<f32>(0.0031308));
}
"#;

/// The copy: the picture turned over (its rows are OpenGL's), decoded, so
/// the sRGB target stores its bytes again.
pub fn copy_wgsl() -> String {
    format!(
        r#"@group(0) @binding(0) var input0: texture_2d<f32>;
{SRGB_WGSL}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let size = vec2<i32>(textureDimensions(input0));
    let at = vec2<i32>(frag.xy);
    let picture = textureLoad(input0, vec2<i32>(at.x, size.y - 1 - at.y), 0);
    return vec4<f32>(decode(picture.rgb), picture.a);
}}
"#
    )
}

/// The under: the picture decoded, where it stands.
pub fn under_wgsl() -> String {
    format!(
        r#"@group(0) @binding(0) var input0: texture_2d<f32>;
{SRGB_WGSL}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let picture = textureLoad(input0, vec2<i32>(frag.xy), 0);
    return vec4<f32>(decode(picture.rgb), picture.a);
}}
"#
    )
}

/// The encode: the light target encoded, as `FRAMEBUFFER_SRGB` writes it
/// (clamped to [0, 1]); alpha as it stands.
pub fn encode_wgsl() -> String {
    format!(
        r#"@group(0) @binding(0) var input0: texture_2d<f32>;
{SRGB_WGSL}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let light = textureLoad(input0, vec2<i32>(frag.xy), 0);
    return vec4<f32>(encode(light.rgb), clamp(light.a, 0.0, 1.0));
}}
"#
    )
}

fn program(label: &'static str, source: String) -> ShaderStage {
    ShaderStage { label, source: StageSource::Wgsl(Arc::from(source)), entry: "fs_main".to_owned() }
}

/// The copy, under and encode programs.
pub fn screen_shader_programs() -> [ShaderStage; 3] {
    [program("screen shader copy", copy_wgsl()), program("screen shader under", under_wgsl()), program("screen shader encode", encode_wgsl())]
}

/// Slot `slot`'s four stages over `targets` (module doc), with `programs`
/// ([`screen_shader_programs`]).
pub fn slot_stages(slot: usize, targets: ScreenShaderTargets, programs: &[ShaderStage; 3]) -> [StageDesc; 4] {
    let full = |name: &'static str, program: &ShaderStage, input: TargetRef, color: TargetRef| StageDesc {
        name,
        kind: StageKind::FullScreen(program.id()),
        targets: TargetSet { color: vec![color], depth: None, inputs: vec![input] },
        ..StageDesc::default()
    };
    [
        full(COPY_STAGES[slot], &programs[0], TargetRef::Ldr, targets.copy),
        full(UNDER_STAGES[slot], &programs[1], TargetRef::Ldr, targets.light),
        StageDesc {
            name: DRAW_STAGES[slot],
            kind: StageKind::Draw,
            targets: TargetSet { color: vec![targets.light], depth: None, inputs: Vec::new() },
            select: Select { tags: SCREEN_SHADER_TAGS, pass: PassFilter::All },
            entry: SCREEN_SHADER_ENTRIES[slot],
            order: DrawOrder::StateSorted,
            ..StageDesc::default()
        },
        full(ENCODE_STAGES[slot], &programs[2], targets.light, TargetRef::Ldr),
    ]
}

/// `slots` slots' stages into `frame` at `at` (after the composite), their
/// programs into its shaders; the index past the last stage put in (`at`
/// with none).
pub fn insert_slot_stages(frame: &mut FrameDesc, at: usize, slots: usize, targets: ScreenShaderTargets) -> usize {
    let slots = slots.min(MOST_SCREEN_SHADERS);
    if slots == 0 {
        return at;
    }
    let programs = screen_shader_programs();
    let stages: Vec<StageDesc> = (0..slots).flat_map(|slot| slot_stages(slot, targets, &programs)).collect();
    let count = stages.len();
    let at = at.min(frame.stages.len());
    frame.stages.splice(at..at, stages);
    frame.shaders.extend(programs);
    at + count
}

/// The state a screen shader's pass draws under: the method's blend as
/// `gen3_set_blend` sets it (colour, alpha unless the blend adds light: the
/// lit pass's [`pass_state`]), nothing culled, no depth.
pub fn screen_pass_state(blend: AlphaBlendMode) -> PassState {
    let mut state = pass_state(LIT, blend, true);
    state.depth_write = false;
    state
}

/// The corners of the triangle over the picture: Direct3D's clip space and
/// the game's texcoords (top down: `v` 0 at the picture's top).
pub const SCREEN_CORNERS: [([f32; 2], [f32; 2]); 3] = [([-1.0, -1.0], [0.0, 1.0]), ([3.0, -1.0], [2.0, 1.0]), ([-1.0, 3.0], [0.0, -1.0])];

/// One triangle over the picture in `layout` (a skinned vertex: the pass's
/// interface reads its attributes at their fixed locations), its position
/// and texcoord set, every other attribute 0 (a four-wide position's w 1).
pub fn screen_triangle_mesh(layout: &VertexLayout, material: MaterialId) -> Result<MeshDesc, String> {
    let at = |semantic: &str| -> Result<(u32, VertexFormat), String> {
        let location = blam_shade::hlsl::wgpu_layout::attribute_location(semantic).ok_or_else(|| format!("no location for {semantic}"))?;
        layout.attributes.iter().find(|attribute| attribute.location == location).map(|attribute| (attribute.offset, attribute.format)).ok_or_else(|| format!("the layout has no {semantic}"))
    };
    let (position, position_format) = at("POSITION0")?;
    let (texcoord, _) = at("TEXCOORD0")?;
    let stride = layout.stride as usize;
    let mut vertices = vec![0u8; stride * SCREEN_CORNERS.len()];
    for (index, (corner, uv)) in SCREEN_CORNERS.iter().enumerate() {
        let base = index * stride;
        let mut put = |offset: u32, values: &[f32]| {
            for (k, value) in values.iter().enumerate() {
                let start = base + offset as usize + k * 4;
                vertices[start..start + 4].copy_from_slice(&value.to_le_bytes());
            }
        };
        match position_format {
            VertexFormat::Float32x4 => put(position, &[corner[0], corner[1], 0.0, 1.0]),
            VertexFormat::Float32x3 => put(position, &[corner[0], corner[1], 0.0]),
            _ => put(position, &corner[..]),
        }
        put(texcoord, &uv[..]);
    }
    let points: Vec<[f32; 3]> = SCREEN_CORNERS.iter().map(|(corner, _)| [corner[0], corner[1], 0.0]).collect();
    Ok(MeshDesc {
        layout: layout.clone(),
        vertices: Arc::from(vertices),
        indices: Arc::from(vec![0u32, 1, 2]),
        parts: vec![MeshPart { index_start: 0, index_count: 3, material, kind: PartKind::Opaque, sort: None }],
        streams: Vec::new(),
        bounds: Aabb::from_points(points.iter().copied()),
    })
}

/// The vertex stage's screen transforms, which this file sets to the
/// identity (module doc: the GL preview's `screen.vert` reads `uv` itself).
const VERTEX_SCREEN_XFORMS: [&str; 5] = [
    "screenspace_sampler_xform",
    "screenspace_to_pixelspace_xform_vs",
    "screenspace_xform_vs",
    "k_vs_screen_screenspace_to_pixel_xform",
    "k_vs_screen_screenspace_xform",
];

/// Where the shader `material` stands in a frame's list `active` (each
/// frame-end shader's preview material and alpha, in order), if inside the
/// first `slots`: its first place and its alpha.
pub fn slot_of(material: usize, active: &[(Option<usize>, f32)], slots: usize) -> Option<(usize, f32)> {
    active.iter().take(slots.min(MOST_SCREEN_SHADERS)).enumerate().find(|(_, (own, _))| *own == Some(material)).map(|(slot, (_, alpha))| (slot, *alpha))
}

/// What one frame's draw of a screen shader reads.
#[derive(Debug, Clone, Default)]
struct ScreenDraw {
    /// Its place in this frame's list; `None`: not drawn.
    slot: Option<usize>,
    globals: HashMap<String, Gen3Value>,
    change_colors: [[f32; 3]; 4],
    time: f32,
    owner: u8,
    /// The material's function values with the falloff as `alpha`.
    functions: Option<FunctionValues>,
}

/// A `shader_screen` material: its translated `default` pass over the
/// triangle, answering the entry of its place in the frame's list.
pub struct ScreenShaderMaterial {
    /// The preview material it draws (the frame's screen shaders name it).
    pub material: usize,
    gen3: Arc<Gen3Material>,
    pass: PassRef,
    interface: Arc<WgpuInterface>,
    stages: Vec<ShaderStage>,
    /// The picture's copy it reads (`behind`).
    copy: Mutex<TargetRef>,
    draw: Mutex<ScreenDraw>,
}

impl std::fmt::Debug for ScreenShaderMaterial {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScreenShaderMaterial").field("material", &self.material).field("blend", &self.gen3.blend).finish()
    }
}

impl ScreenShaderMaterial {
    /// Preview material `material` (`gen3`, the GL preview's) over
    /// `translated` (its `default` pass; `vertex` and `pixel` its stages'
    /// text), patched for `depth`, fed by `layout`, reading the copy at
    /// `copy`. Refused when the pass reads an attribute `layout` lacks.
    // What builds the pass: the material, the translation and its two texts, the vertex, the depth, the copy.
    #[allow(clippy::too_many_arguments)]
    pub fn new(material: usize, gen3: Arc<Gen3Material>, translated: &PassRef, vertex: &str, pixel: &str, layout: &VertexLayout, depth: DepthConvention, copy: TargetRef) -> Result<Self, String> {
        let interface = translated.interface.clone().ok_or("a screen pass without an interface")?;
        if let Some(missing) = interface.attributes.iter().find(|attribute| !layout.attributes.iter().any(|known| known.location == attribute.location)) {
            return Err(format!("the screen pass reads {} the triangle does not feed", missing.semantic));
        }
        let stage = |text: &str, kind: Stage| -> Result<ShaderStage, String> {
            let text = patch_stage(text, kind, depth)?;
            Ok(ShaderStage { label: "gen3 screen shader", source: StageSource::Glsl { source: Arc::from(text), fragment: kind == Stage::Pixel }, entry: "main".to_owned() })
        };
        let vertex = stage(vertex, Stage::Vertex)?;
        let pixel = stage(pixel, Stage::Pixel)?;
        let pass = PassRef { vertex: vertex.id(), fragment: Some(pixel.id()), layout: layout.id(), interface: Some(interface.clone()), state: screen_pass_state(gen3.blend) };
        Ok(Self { material, gen3, pass, interface, stages: vec![vertex, pixel], copy: Mutex::new(copy), draw: Mutex::new(ScreenDraw::default()) })
    }

    /// The copy it reads, where the frame keeps it.
    pub fn set_copy(&self, copy: TargetRef) {
        *self.copy.lock().unwrap_or_else(PoisonError::into_inner) = copy;
    }

    /// Every uniform its pass reads, by name.
    pub fn uniform_names(&self) -> Vec<&str> {
        self.interface.block.iter().flat_map(|block| block.members.iter().map(|member| member.name.as_str())).collect()
    }

    /// Its place in this frame's list `active` and its values: `global`
    /// answers the engine's globals (the GL preview's `FrameValues` for the
    /// game); the vertex stage's screen transforms are the identity (module
    /// doc). Whether it draws.
    pub fn bake(&self, frame: &ModelGpuFrame, active: &[(Option<usize>, f32)], slots: usize, global: impl Fn(&str) -> Option<Gen3Value>) -> bool {
        let Some((slot, alpha)) = slot_of(self.material, active, slots) else {
            self.draw.lock().unwrap_or_else(PoisonError::into_inner).slot = None;
            return false;
        };
        // A Reach texture's sampler LOD bias follows the picture's height
        // (`LodBias::at`); the globals give it as the viewport's.
        let height = match global("ps_global_viewport_res") {
            Some(Gen3Value::Floats(size)) => size[1].max(1.0) as u32,
            // Every game's frame values answer it; 720 moves nothing.
            _ => 720,
        };
        let globals = self
            .uniform_names()
            .into_iter()
            .filter_map(|name| {
                let value = if VERTEX_SCREEN_XFORMS.contains(&name) {
                    Some(Gen3Value::Floats([1.0, 1.0, 0.0, 0.0]))
                } else if name.ends_with(blam_sim::render_methods::render_method_types::LOD_BIAS_SUFFIX) {
                    let bias = blam_sim::render_methods::render_method_types::kept_lod_bias(&self.gen3.values, name).map_or(0.0, |bias| bias.at(height));
                    Some(Gen3Value::Floats([bias, 0.0, 0.0, 0.0]))
                } else {
                    global(name)
                };
                value.map(|value| (name.to_owned(), value))
            })
            .collect();
        // `screen_overlay`: the falloff as `alpha` over the material's own values.
        let mut functions = frame.function_values_of(self.material).cloned().unwrap_or_default();
        functions.insert("alpha".to_owned(), alpha);
        *self.draw.lock().unwrap_or_else(PoisonError::into_inner) = ScreenDraw {
            slot: Some(slot),
            globals,
            change_colors: frame.change_colors_of(self.material),
            time: frame.time,
            owner: frame.preview.materials.get(self.material).map_or(0, |material| material.object),
            functions: Some(functions),
        };
        true
    }

    fn answers(&self, entry: EntryName) -> bool {
        self.draw.lock().unwrap_or_else(PoisonError::into_inner).slot.is_some_and(|slot| SCREEN_SHADER_ENTRIES[slot] == entry)
    }

    /// `draw_pass`'s order: the change colour, the engine's globals, the
    /// material's own value, its animations over whichever won.
    fn value(&self, name: &str, draw: &ScreenDraw) -> Option<MemberValue> {
        let change_color = self.gen3.change_colors.iter().find(|(uniform, _)| uniform == name).map(|(_, channel)| {
            let [r, g, b] = draw.change_colors.get(*channel).copied().unwrap_or([1.0; 3]);
            Gen3Value::Floats([r, g, b, 1.0])
        });
        let mut value = change_color.or_else(|| draw.globals.get(name).cloned()).or_else(|| self.gen3.values.get(name).cloned()).or_else(|| blam_sim::render_methods::render_method_query::unbound_xform(name));
        for animation in self.gen3.animations.iter().filter(|animation| animation.uniform == name) {
            let mut slot = match value {
                Some(Gen3Value::Floats(slot)) => slot,
                _ => [0.0; 4],
            };
            animation.apply(&mut slot, draw.time, u16::from(draw.owner), draw.functions.as_ref());
            value = Some(Gen3Value::Floats(slot));
        }
        value.map(MemberValue::Value)
    }

    fn block_bytes(&self, block: &UniformBlock, draw: &ScreenDraw) -> Vec<u8> {
        let mut bytes = vec![0u8; block.size as usize];
        for member in &block.members {
            if let Some(value) = self.value(&member.name, draw) {
                write_member(&mut bytes, member, &value);
            }
        }
        bytes
    }

    /// The image a `FrameIndex` animation picks for `uniform`.
    fn animated_frame(&self, uniform: &str, draw: &ScreenDraw) -> Option<usize> {
        let count = self.gen3.textures.iter().find(|texture| texture.uniform == uniform).map_or(0, |texture| texture.frames.len());
        if count == 0 {
            return None;
        }
        self.gen3
            .animations
            .iter()
            .find(|animation| animation.writes == Gen3Animated::Frame && animation.uniform == uniform)
            .map(|animation| animation.frame(count, draw.time, u16::from(draw.owner), draw.functions.as_ref()))
    }

    /// Whether texture `name` reads the picture (`draw_pass`'s
    /// `SCENE_LDR_TEXTURE` and screen maps).
    fn reads_picture(&self, name: &str) -> bool {
        name == SCENE_LDR_TEXTURE || self.gen3.screen_maps.iter().any(|map| name.ends_with(map.as_str()))
    }
}

impl MaterialPasses for ScreenShaderMaterial {
    fn animated_images(&self, visit: &mut dyn FnMut(MaterialTexture, blam_shade::interface::TextureKind)) {
        let bound = |binding: &blam_shade::interface::TextureBinding, image: usize| {
            let (key, source, sampler) = material_texture(&self.gen3, &binding.name, binding.kind, Some(image));
            MaterialTexture { key, sampler, source }
        };
        visit_frame_images(&self.gen3, std::iter::once(&*self.interface), bound, visit);
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        self.answers(entry).then(|| self.pass.clone())
    }

    fn merges_instances(&self, entry: EntryName) -> bool {
        let _ = entry;
        false
    }

    /// The pass's textures in binding order: the picture's copy for what
    /// reads the picture, else the material's own (the image an animation
    /// picks).
    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        let _ = draw;
        if !self.answers(entry) {
            return Vec::new();
        }
        let values = self.draw.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let copy = *self.copy.lock().unwrap_or_else(PoisonError::into_inner);
        let mut bindings: Vec<_> = self.interface.textures.iter().collect();
        bindings.sort_by_key(|binding| binding.binding);
        bindings
            .iter()
            .map(|binding| {
                if self.reads_picture(&binding.name) {
                    return MaterialTexture::frame(copy, picture_sampler(&self.gen3.textures, &binding.name));
                }
                let (key, source, sampler) = material_texture(&self.gen3, &binding.name, binding.kind, self.animated_frame(&binding.name, &values));
                MaterialTexture { key, sampler, source }
            })
            .collect()
    }

    /// The block after the executor's header (which the patched block
    /// declares first).
    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let _ = draw;
        if !self.answers(entry) {
            return Vec::new();
        }
        let Some(block) = self.interface.block.as_ref() else { return Vec::new() };
        let values = self.draw.lock().unwrap_or_else(PoisonError::into_inner).clone();
        self.block_bytes(block, &values)
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.stages.iter().find(|stage| stage.id() == id).cloned()
    }
}

/// `material` and its triangle into `scene` (`layout`'s vertex): the
/// instance, at the identity, tagged [`SCREEN_SHADER_TAGS`].
pub fn attach_screen_shader(scene: &mut Scene, material: Arc<ScreenShaderMaterial>, layout: &VertexLayout) -> Result<u32, String> {
    let id = MaterialId(scene.materials.len() as u32);
    let mesh = screen_triangle_mesh(layout, id)?;
    scene.materials.push(MaterialEntry { passes: material });
    scene.meshes.push(MeshEntry { desc: mesh });
    scene.instances.push(Instance {
        mesh: MeshId(scene.meshes.len() as u32 - 1),
        transform: IDENTITY_TRANSFORM,
        lighting: InstanceLighting::None,
        cubemap: None,
        fade: FadeRange::default(),
        cluster: None,
        tags: SCREEN_SHADER_TAGS,
        pick: PickId::NONE,
    });
    Ok(scene.instances.len() as u32 - 1)
}

/// The preview materials a frame's screen shaders draw with
/// (`add_screen_shader_materials`: `rmss`, no batch), in index order.
pub fn screen_shader_materials(frame: &ModelGpuFrame) -> Vec<usize> {
    let group = u32::from_be_bytes(*b"rmss");
    frame.preview.materials.iter().enumerate().filter(|(_, material)| material.shader_group == group).map(|(index, _)| index).collect()
}

/// A frame's frame-end shaders, as [`slot_of`] reads them.
pub fn frame_end_list(shaders: &[Gen3ScreenShader]) -> Vec<(Option<usize>, f32)> {
    shaders.iter().filter(|shader| shader.at_frame_end()).map(|shader| (shader.material, shader.alpha)).collect()
}

/// A frame's screen shaders, built and placed (either game: the caller's
/// translation).
pub struct ScreenShaders {
    pub materials: Vec<(Arc<ScreenShaderMaterial>, u32)>,
    /// The slots the frame carries: the materials the preview has (at most
    /// eight), drawn or not.
    pub slots: usize,
    visible: Mutex<Vec<(u32, f32)>>,
    /// The shaders of the last bake no material drew (refused, or past the
    /// slots).
    undrawn: Mutex<usize>,
    pub notes: Vec<String>,
}

impl ScreenShaders {
    /// Each of `frame`'s screen shader materials built by `build` (preview
    /// index, its GL material → the material) and attached to `scene` on
    /// `layout`; none without any.
    pub fn build(scene: &mut Scene, frame: &ModelGpuFrame, layout: &VertexLayout, mut build: impl FnMut(usize, Arc<Gen3Material>) -> Result<ScreenShaderMaterial, String>) -> Option<Self> {
        let indices = screen_shader_materials(frame);
        if indices.is_empty() {
            return None;
        }
        let mut notes = Vec::new();
        let mut materials = Vec::new();
        for index in &indices {
            let path = frame.preview.materials.get(*index).map_or("", |material| material.shader_path.as_str());
            let gen3 = frame.textures.as_ref().and_then(|textures| textures.get(*index)).and_then(|texture| texture.gen3.clone());
            let Some(gen3) = gen3 else {
                notes.push(format!("{path}: screen shader not drawn: no GL material"));
                continue;
            };
            let made = build(*index, gen3).and_then(|material| {
                let material = Arc::new(material);
                attach_screen_shader(scene, material.clone(), layout).map(|instance| (material, instance))
            });
            match made {
                Ok(made) => materials.push(made),
                Err(why) => notes.push(format!("{path}: screen shader not drawn: {why}")),
            }
        }
        notes.push(format!("screen shaders: {} of {} built", materials.len(), indices.len()));
        Some(Self { materials, slots: indices.len().min(MOST_SCREEN_SHADERS), visible: Mutex::new(Vec::new()), undrawn: Mutex::new(0), notes })
    }

    /// Slots with no material in them (the stage tests).
    #[cfg(test)]
    pub fn with_slots(slots: usize) -> Self {
        Self { materials: Vec::new(), slots: slots.min(MOST_SCREEN_SHADERS), visible: Mutex::new(Vec::new()), undrawn: Mutex::new(0), notes: Vec::new() }
    }

    /// Each material placed for `shaders` (this frame's, from
    /// `gen3_screen_settings`), `global` answering the engine's globals.
    pub fn bake(&self, frame: &ModelGpuFrame, shaders: &[Gen3ScreenShader], global: impl Fn(&str) -> Option<Gen3Value>) {
        let active = frame_end_list(shaders);
        let mut visible = Vec::new();
        let mut drawn = 0usize;
        for (material, instance) in &self.materials {
            if material.bake(frame, &active, self.slots, &global) {
                visible.push((*instance, 1.0));
                drawn += 1;
            }
        }
        *self.undrawn.lock().unwrap_or_else(PoisonError::into_inner) = active.len().saturating_sub(drawn);
        *self.visible.lock().unwrap_or_else(PoisonError::into_inner) = visible;
    }

    /// The triangles the last bake draws.
    pub fn instances(&self) -> Vec<(u32, f32)> {
        self.visible.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// The last bake's frame-end shaders no material drew.
    pub fn undrawn(&self) -> usize {
        *self.undrawn.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The slots' stages into `frame` at `at`, reading `targets` (each
    /// material told where the copy is); the index past them.
    pub fn insert_stages(&self, frame: &mut FrameDesc, at: usize, targets: ScreenShaderTargets) -> usize {
        for (material, _) in &self.materials {
            material.set_copy(targets.copy);
        }
        if self.slots == 0 {
            return at;
        }
        let at = at.min(frame.stages.len());
        let end = insert_slot_stages(frame, at, self.slots, targets);
        if !crate::render::render::frame_caches_off("campaign_post") {
            for (slot, stages) in frame.stages[at..end].as_chunks_mut::<4>().0.iter_mut().enumerate() {
                if !self.materials.iter().any(|(material, _)| material.answers(SCREEN_SHADER_ENTRIES[slot])) {
                    // Only the draw in this slot reads its copy. Keep preparing
                    // the copy pipeline, and leave the LDR under/encode round trip.
                    stages[0].scissor = Some([0; 4]);
                }
            }
        }
        end
    }
}

/// A Halo 3 or ODST object's screen shaders (ODST's `shader effect`; Halo
/// 3's definitions have none): each `rmss` material's `default` pass
/// translated by [`Halo3Shaders`] on the skinned vertex
/// ([`skinned_layout`]), read with `reference shaders` applied where the
/// kit's rules say (`reach_read_method`, which is the gen3 reader's).
pub struct Halo3ScreenShaders {
    pub shaders: ScreenShaders,
}

impl Halo3ScreenShaders {
    /// `frame`'s screen shaders in `scene`; none without any.
    pub fn attach(source: &TagSource, shaders: &mut Halo3Shaders, scene: &mut Scene, frame: &ModelGpuFrame, depth: DepthConvention) -> Option<Self> {
        let reader = crate::host::loader(shaders.host(), source);
        let group = u32::from_be_bytes(*b"rmss");
        let layout = skinned_layout();
        let built = ScreenShaders::build(scene, frame, &layout, |index, gen3| {
            let path = frame.preview.materials.get(index).map(|material| material.shader_path.clone()).unwrap_or_default();
            let method = reach_read_method(&reader, &path, "shader_screen", group)?;
            let definition = shaders.definition(&method.definition_path).ok_or_else(|| format!("{} did not read", method.definition_path))?;
            let options: Vec<usize> = method.options.iter().map(|option| (*option).max(0) as usize).collect();
            let groups = sampler_groups(&gen3);
            let states: Vec<(&str, u32)> = groups.iter().map(|(name, id)| (name.as_str(), *id)).collect();
            let pass = shaders.method_pass(&definition, &options, "default", Halo3Vertex::Skinned, &states)?;
            let vertex = shaders.stage(pass.vertex).map(|stage| stage.source.clone()).ok_or("the vertex stage was not kept")?;
            let pixel = pass.fragment.and_then(|id| shaders.stage(id)).map(|stage| stage.source.clone()).ok_or("the pixel stage was not kept")?;
            // The copy's place is set with the stages (`insert_stages`).
            ScreenShaderMaterial::new(index, gen3, &pass, &vertex, &pixel, &layout, depth, TargetRef::Ldr)
        })?;
        Some(Self { shaders: built })
    }

    /// The materials placed for this frame's `shaders`, with Halo 3's
    /// globals (`plain_frame_values`, the GL preview's `FrameValues` for
    /// Halo 3 and ODST) at `size`.
    pub fn bake(&self, frame: &ModelGpuFrame, shaders: &[Gen3ScreenShader], size: [u32; 2]) {
        let size = size.map(|side| side as i32);
        self.shaders.bake(frame, shaders, |name| plain_frame_values(frame, name, size, 0.0));
    }

    /// The slots' stages after the composite of `desc` (the copy and light
    /// targets appended to its own); the index past them, or after the
    /// composite with no slot.
    pub fn insert_stages(&self, desc: &mut FrameDesc) -> usize {
        let at = desc.stages.iter().position(|stage| stage.name == "composite").map_or(desc.stages.len(), |at| at + 1);
        if self.shaders.slots == 0 {
            return at;
        }
        let copy = TargetRef::Frame(desc.targets.len() as u32);
        desc.targets.push(TargetDesc { name: "screen shader copy", format: SCREEN_COPY_FORMAT, size: None });
        let light = TargetRef::Frame(desc.targets.len() as u32);
        desc.targets.push(TargetDesc { name: "screen shader light", format: SCREEN_LIGHT_FORMAT, size: None });
        self.shaders.insert_stages(desc, at, ScreenShaderTargets { copy, light })
    }
}

#[cfg(test)]
mod tests_object_screen_shaders {
    use super::*;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}\n{source}", e.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("the WGSL validates");
    }

    /// The copy, under and encode programs validate; a broken one does not
    /// (the control).
    #[test]
    fn the_screen_shader_programs_validate() {
        for source in [copy_wgsl(), under_wgsl(), encode_wgsl()] {
            validate(&source);
        }
        let broken = copy_wgsl().replace("decode(picture.rgb)", "decode(picture)");
        assert!(naga::front::wgsl::parse_str(&broken).is_err() || naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&naga::front::wgsl::parse_str(&broken).unwrap()).is_err());
    }

    fn decode(c: f32) -> f32 {
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    }

    fn encode(l: f32) -> f32 {
        let l = l.clamp(0.0, 1.0);
        if l <= 0.003_130_8 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 }
    }

    /// Every byte decoded and encoded again (the copy into the sRGB target,
    /// the under and the encode with nothing drawn) comes back as it was:
    /// an empty slot leaves the picture alone. The control: a round trip in
    /// half the precision would not.
    #[test]
    fn the_srgb_round_trip_keeps_every_byte() {
        for byte in 0..=255u8 {
            let back = (encode(decode(f32::from(byte) / 255.0)) * 255.0).round() as u8;
            assert_eq!(back, byte, "byte {byte}");
        }
        let coarse = (0..=255u8).filter(|byte| {
            let light = (decode(f32::from(*byte) / 255.0) * 255.0).round() / 255.0;
            (encode(light) * 255.0).round() as u8 != *byte
        });
        assert!(coarse.count() > 10, "quantising the light to 8 bits loses bytes");
    }

    /// A shader takes the place it stands at in the frame's list, its
    /// first when it stands twice, and none past the slots or absent (the
    /// controls).
    #[test]
    fn a_shader_takes_its_place_in_the_list() {
        let active = [(Some(7), 0.25), (Some(3), 1.0), (None, 0.5), (Some(7), 0.75)];
        assert_eq!(slot_of(3, &active, 8), Some((1, 1.0)));
        assert_eq!(slot_of(7, &active, 8), Some((0, 0.25)), "its first place");
        assert_eq!(slot_of(3, &active, 1), None, "past the slots");
        assert_eq!(slot_of(9, &active, 8), None, "not in the list");
    }

    /// Two slots after the composite, each copy, under, draw, encode, the
    /// draw on the light target at its own entry, the copy reading the
    /// picture; the programs added once. The control: no slot adds nothing.
    #[test]
    fn the_slots_follow_the_composite() {
        let stage = |name| StageDesc { name, ..StageDesc::default() };
        let base = || FrameDesc { stages: vec![stage("transparents"), stage("composite"), stage("blur")], ..FrameDesc::default() };
        let targets = ScreenShaderTargets { copy: TargetRef::Frame(3), light: TargetRef::Frame(4) };
        let mut frame = base();
        let end = insert_slot_stages(&mut frame, 2, 2, targets);
        let names: Vec<_> = frame.stages.iter().map(|stage| stage.name).collect();
        assert_eq!(
            names,
            ["transparents", "composite", COPY_STAGES[0], UNDER_STAGES[0], DRAW_STAGES[0], ENCODE_STAGES[0], COPY_STAGES[1], UNDER_STAGES[1], DRAW_STAGES[1], ENCODE_STAGES[1], "blur"]
        );
        assert_eq!(end, 10);
        assert_eq!(frame.shaders.len(), 3);
        assert_eq!(frame.stages[2].targets.inputs, [TargetRef::Ldr]);
        assert_eq!(frame.stages[2].targets.color, [targets.copy]);
        assert_eq!(frame.stages[4].entry, SCREEN_SHADER_ENTRIES[0]);
        assert_eq!(frame.stages[8].entry, SCREEN_SHADER_ENTRIES[1]);
        assert_eq!(frame.stages[4].targets.color, [targets.light]);
        assert!(frame.stages[4].targets.depth.is_none());
        assert_eq!(frame.stages[5].targets.color, [TargetRef::Ldr]);
        assert!(is_screen_shader_stage(DRAW_STAGES[1]) && !is_screen_shader_stage("composite"));
        let mut plain = base();
        assert_eq!(insert_slot_stages(&mut plain, 2, 0, targets), 2);
        assert_eq!(plain.stages.len(), 3);
        assert!(plain.shaders.is_empty());
    }

    #[test]
    fn an_empty_screen_shader_slot_prepares_its_copy_without_drawing_it() {
        use crate::render::render::FRAME_PART_OFF;

        let targets = ScreenShaderTargets { copy: TargetRef::Frame(0), light: TargetRef::Frame(1) };
        let shaders = ScreenShaders::with_slots(2);
        let stages = || {
            let mut frame = FrameDesc::default();
            assert_eq!(shaders.insert_stages(&mut frame, 0, targets), 8);
            assert_eq!(frame.shaders.len(), 3);
            frame.stages
        };
        let actual = stages();
        let previous = FRAME_PART_OFF.replace(Some("campaign_post"));
        let baseline = stages();
        FRAME_PART_OFF.set(previous);
        for (slot, (actual, baseline)) in actual.as_chunks::<4>().0.iter().zip(baseline.as_chunks::<4>().0).enumerate() {
            assert_eq!(actual[0].name, COPY_STAGES[slot]);
            assert!(matches!(actual[0].kind, StageKind::FullScreen(_)));
            assert_eq!(actual[0].targets.color, [targets.copy]);
            assert_eq!(actual[0].scissor, Some([0; 4]));
            assert!(baseline.iter().all(|stage| stage.scissor.is_none()));
            assert!(actual[1..].iter().all(|stage| stage.scissor.is_none()));
        }
    }

    /// The triangle covers the clip square, its texcoord 0 at the top
    /// (clip y 1) and 1 at the bottom, at the layout's offsets, for Halo 3's
    /// three-wide position and Reach's four-wide one. The control: a layout
    /// without a texcoord is refused.
    #[test]
    fn the_triangle_carries_the_games_texcoords() {
        let read = |mesh: &MeshDesc, vertex: usize, offset: u32| -> f32 {
            let start = vertex * mesh.layout.stride as usize + offset as usize;
            f32::from_le_bytes(mesh.vertices[start..start + 4].try_into().unwrap())
        };
        for layout in [skinned_layout(), crate::render_methods::render_method_submit_reach::reach_skinned_layout()] {
            let mesh = screen_triangle_mesh(&layout, MaterialId(2)).unwrap();
            let position = layout.attributes.iter().find(|a| a.location == blam_shade::hlsl::wgpu_layout::attribute_location("POSITION0").unwrap()).unwrap().offset;
            let texcoord = layout.attributes.iter().find(|a| a.location == blam_shade::hlsl::wgpu_layout::attribute_location("TEXCOORD0").unwrap()).unwrap().offset;
            assert_eq!(mesh.vertices.len(), 3 * layout.stride as usize);
            for (vertex, (corner, uv)) in SCREEN_CORNERS.iter().enumerate() {
                assert_eq!([read(&mesh, vertex, position), read(&mesh, vertex, position + 4)], *corner);
                assert_eq!([read(&mesh, vertex, texcoord), read(&mesh, vertex, texcoord + 4)], *uv);
                // v runs from 0 at the top (y 1) to 1 at the bottom (y -1).
                assert!((uv[1] - (1.0 - corner[1]) / 2.0).abs() < 1e-6);
            }
            assert_eq!(mesh.parts[0].material, MaterialId(2));
        }
        let no_texcoord = VertexLayout { stride: 12, attributes: vec![skinned_layout().attributes[0]] };
        assert!(screen_triangle_mesh(&no_texcoord, MaterialId(0)).is_err());
    }

    /// `olde_timey`'s and `eerie`'s picture-reading parameters as the kit
    /// bakes them (`base_single`/`detail_a`/`warp_simple` rmop defaults:
    /// bilinear, wrap; `olde_timey`'s `base_map` and `detail_map_a` flag
    /// their address mirror, its `warp_map` clamp).
    fn orb_textures(olde_timey: bool) -> Vec<Gen3Texture> {
        use blam_sim::bitmaps::bitmap_images::Image;
        use blam_sim::bitmaps::bitmap_images::ImageTexels;
        use blam_sim::bitmaps::bitmap_images::Sampler;
        use blam_sim::bitmaps::bitmap_texels::TextureImage;
        use blam_tags::render_method::{BitmapAddressMode, BitmapFilterMode};
        let image = || Arc::new(Image::Flat(TextureImage { rgba: Arc::new(vec![0; 4].into()), width: 1, height: 1, repeat_x: true, repeat_y: true, scale: [1.0, 1.0] }));
        let sampled = |name: &str, address: BitmapAddressMode| {
            Gen3Texture::sampled(name, image(), ImageTexels::Linear, None, Some(Sampler { address: [address; 2], filter: BitmapFilterMode::Bilinear, mips: [None; 2] }))
        };
        let (base, detail, warp) =
            if olde_timey { (BitmapAddressMode::Mirror, BitmapAddressMode::Mirror, BitmapAddressMode::Clamp) } else { (BitmapAddressMode::Wrap, BitmapAddressMode::Wrap, BitmapAddressMode::Wrap) };
        vec![sampled("UserParameterTexture_warp_map", warp), sampled("UserParameterTexture_base_map", base), sampled("UserParameterTexture_detail_map_a", detail)]
    }

    /// What the executor binds for each texture of `textures` (in binding
    /// order) when `bound` gives each binding's own sampler: the textures are
    /// grouped into slots by equal baked state (`sampler_groups`), and a slot
    /// takes its first member's sampler (`executor.rs`).
    fn slot_samplers(textures: &[Gen3Texture], bound: impl Fn(&Gen3Texture) -> SamplerState) -> Vec<(SamplerState, SamplerState)> {
        let states: Vec<SamplerState> = textures.iter().map(sampler_state).collect();
        textures
            .iter()
            .enumerate()
            .map(|(at, texture)| {
                let first = states.iter().position(|state| *state == states[at]).expect("its own state");
                (bound(texture), bound(&textures[first]))
            })
            .collect()
    }

    /// The picture's copy samples with its parameter's baked sampler (the
    /// game's: `render_method_submit_volatile_per_shader` sets it before the
    /// extern surface), so every member of a sampler slot binds the sampler
    /// it asks for, for both orbs. A binding the material has not
    /// (`scene_ldr_texture`) keeps the copy's point sampler. The control: the
    /// fixed point sampler for the copy (round 5) gave `olde_timey`'s
    /// `detail_map_a` the copy's point sampler and `eerie`'s copy the warp
    /// map's bilinear one (switch-failures-6).
    #[test]
    fn the_picture_samples_with_its_parameters_sampler() {
        let reads_picture = |texture: &Gen3Texture| texture.uniform.ends_with("base_map");
        for olde_timey in [true, false] {
            let textures = orb_textures(olde_timey);
            let base = &textures[1];
            assert_eq!(picture_sampler(&textures, &base.uniform), sampler_state(base));
            assert_eq!(picture_sampler(&textures, &base.uniform).filter, Filter::Bilinear, "the game filters the picture as the parameter says");
            let fixed = slot_samplers(&textures, |texture| if reads_picture(texture) { picture_sampler(&textures, &texture.uniform) } else { sampler_state(texture) });
            assert!(fixed.iter().all(|(asked, bound)| asked == bound), "olde_timey {olde_timey}: {fixed:?}");
            let round5 = SamplerState { address: [wgpu::AddressMode::Repeat; 3], filter: Filter::Point, anisotropy: 1, border: None, lod: [None; 2] };
            let old = slot_samplers(&textures, |texture| if reads_picture(texture) { round5 } else { sampler_state(texture) });
            assert!(old.iter().any(|(asked, bound)| asked != bound), "olde_timey {olde_timey}: the round-5 copy sampler shared its slot");
        }
        // `olde_timey`: the scratches shared the copy's slot, after it.
        let textures = orb_textures(true);
        assert_eq!(sampler_state(&textures[1]), sampler_state(&textures[2]));
        assert_ne!(sampler_state(&textures[0]), sampler_state(&textures[1]));
        assert_eq!(picture_sampler(&textures, SCENE_LDR_TEXTURE), SCREEN_COPY_SAMPLER, "no tag sampler: the copy's own");
    }

    /// The pass's state is the method's blend with no depth written and
    /// nothing culled; a blend that adds light keeps the picture's alpha
    /// (`gen3_set_blend`'s mask), an opaque one writes it.
    #[test]
    fn the_pass_blends_as_gen3_set_blend() {
        let opaque = screen_pass_state(AlphaBlendMode::Opaque);
        assert!(!opaque.depth_write);
        assert_eq!(opaque.write_mask[0], wgpu::ColorWrites::ALL.bits() as u8);
        let additive = screen_pass_state(AlphaBlendMode::Additive);
        assert_eq!(additive.write_mask[0], wgpu::ColorWrites::COLOR.bits() as u8);
        assert_ne!(screen_pass_state(AlphaBlendMode::AlphaBlend).blend[0], opaque.blend[0]);
    }
}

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
