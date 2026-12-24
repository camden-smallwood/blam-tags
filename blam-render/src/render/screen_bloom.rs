//! The bloom of Halo 3, ODST, Reach, Halo 4 and Halo 2 Anniversary, and the
//! texel the exposure is metered from.
//!
//! What is bright in the picture is taken out by the game's curve and reduced
//! twice, four to one each way. The three levels are blurred from the smallest
//! up, each one added to the next finer one times that level's color. The five
//! games run the same passes (`c_screen_postprocess::postprocess_player_view`);
//! what differs is in [`BloomRules`]. What moves with the camera is in
//! [`BloomSettings`] and reaches the shaders as constants.
//!
//! The first row of constants of a pass is the size of the level it fills: a
//! fragment stage cannot ask for it.

use std::fmt::Write as _;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use blam_shade::stage::ShaderStage;
use blam_sim::render::camera_fx_settings::{CameraFxValues, DARK_COLOR_MULTIPLIER};
use blam_tags::game::GameId;

use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_game_frame::StageList;
use crate::render::render_stages::{TargetDesc, TargetRef, TargetSize};
use crate::render::render_view_features::FeatureGame;
use crate::render::screen_picture_end::{Grading, GradingTable};
use crate::render::screen_postprocess::ScreenPass;
use crate::render::screen_postprocess_reach::REACH_EXPOSURE_WEIGHTS;

// ---------------------------------------------------------------------------
// What differs by game

/// One game's bloom.
#[derive(Debug, Clone, Copy)]
pub struct BloomRules {
    pub curve: BloomCurve,
    pub sizes: BloomSizes,
    /// Where the five taps of the blur along x stand, in texels. The blur along
    /// y is the same in every game: `DOWN_OFFSETS`.
    pub offsets: [f32; 5],
    pub gaussian: BloomGaussian,
    /// How many times smaller than its value a level stores a color.
    pub stored_scale: f32,
    /// The most a stored value can be, in quarters of [`Self::stored_scale`]:
    /// Reach writes `min(4 x, 8) / 32`.
    pub stored_most: Option<f32>,
    /// The three colors fall with the size of the picture above 1280 x 720
    /// (`resolution_scale`).
    pub scaled_by_resolution: bool,
}

/// The down-sampling filter in front of the bloom and the light shafts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BloomGaussian {
    /// Halo 3, ODST (`downsample_4x4_gaussian`): nine bilinear taps 2 texels
    /// apart, weights 1 2 1 / 2 4 2 / 1 2 1 over 16.
    Nine,
    /// Reach and later: sixteen bilinear taps at -3, -1, 1 and 3 texels each way,
    /// of equal weight.
    Sixteen,
}

/// What turns the lit picture into the source of the bloom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BloomCurve {
    /// `max(i x inherent, i - point)` of the dark target, then of the main one,
    /// and the brighter of both. ODST's shader decodes the dark target its own
    /// way.
    Halo3 { odst: bool },
    /// `c x (point x i + inherent)` with `i` the luma of the color `c`.
    Reach,
    /// `c x (point x a + self illumination x ramp(c) + inherent)`: `a` is the
    /// alpha of the color grading tables at `c`, 0 without one.
    Halo4,
}

/// How large the levels are. Every size is worked out from the view's own, never
/// from another level's: `floor(side / divisor + 0.5)`, at least 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BloomSizes {
    /// 1/4, 1/16, 1/64. A picture with more lines than `half_step_above` is
    /// halved first, and the levels are 1/8, 1/32 and 1/128.
    Quarters { half_step_above: Option<u32> },
    /// 288 x 180, 72 x 45 and 18 x 11 for a large picture, else as `Quarters`
    /// (0x140B04140).
    Reach,
    /// 1/4, 1/16, 1/64 behind a half-size step.
    Halo4,
}

/// Taps of the blur along x in Halo 3, ODST and Reach, and of the blur along y
/// in every game.
const DOWN_OFFSETS: [f32; 5] = [-4.1, -2.3, -0.5, 1.3, 3.1];
/// Halo 4 reads each tap of the blur along x half a texel to the left once more.
const HALO4_ACROSS_OFFSETS: [f32; 5] = [-4.6, -2.8, -0.5, 0.8, 2.6];
/// Weights of the five taps: the 11-wide binomial, read bilinearly.
const TAP_WEIGHTS: [f32; 5] = [10.0 / 512.0, 120.0 / 512.0, 252.0 / 512.0, 120.0 / 512.0, 10.0 / 512.0];

impl BloomRules {
    pub(crate) const HALO3: Self = Self {
        curve: BloomCurve::Halo3 { odst: false },
        sizes: BloomSizes::Quarters { half_step_above: Some(1080) },
        offsets: DOWN_OFFSETS,
        gaussian: BloomGaussian::Nine,
        stored_scale: 1.0,
        stored_most: None,
        scaled_by_resolution: false,
    };
    pub(crate) const ODST: Self =
        Self { curve: BloomCurve::Halo3 { odst: true }, sizes: BloomSizes::Quarters { half_step_above: None }, ..Self::HALO3 };
    pub(crate) const REACH: Self = Self {
        curve: BloomCurve::Reach,
        sizes: BloomSizes::Reach,
        offsets: DOWN_OFFSETS,
        gaussian: BloomGaussian::Sixteen,
        stored_scale: 8.0,
        stored_most: Some(8.0),
        scaled_by_resolution: false,
    };
    pub(crate) const HALO4: Self = Self {
        curve: BloomCurve::Halo4,
        sizes: BloomSizes::Halo4,
        offsets: HALO4_ACROSS_OFFSETS,
        gaussian: BloomGaussian::Sixteen,
        stored_scale: 1.0,
        stored_most: None,
        scaled_by_resolution: true,
    };
    pub(crate) const H2A: Self = Self { scaled_by_resolution: false, ..Self::HALO4 };

    /// `None`: the game has no bloom of this kind (Halo 2 has its own).
    pub fn of(game: GameId) -> Option<&'static Self> {
        match game {
            GameId::Halo3 => Some(&Self::HALO3),
            GameId::Halo3Odst => Some(&Self::ODST),
            GameId::HaloReach => Some(&Self::REACH),
            GameId::Halo4 => Some(&Self::HALO4),
            GameId::Halo2Amp => Some(&Self::H2A),
            GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 => None,
        }
    }
}

/// The sizes of one view's levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Levels {
    /// Of the half-size step, if the view has one.
    half: Option<[u32; 2]>,
    small: [u32; 2],
    tiny: [u32; 2],
    mini: [u32; 2],
    /// What the exposure is metered from.
    meter: [u32; 2],
    /// Reach's large picture: the curve fills a quarter-size surface, and the
    /// first level is a copy of it.
    fixed: bool,
}

impl BloomSizes {
    fn levels(self, view: [u32; 2]) -> Levels {
        let part = |divisor| TargetSize::Divided(divisor).at(view);
        let quarters = |half, [small, tiny, mini]: [u32; 3]| {
            let mini = part(mini);
            Levels { half, small: part(small), tiny: part(tiny), mini, meter: mini, fixed: false }
        };
        match self {
            Self::Quarters { half_step_above } => match half_step_above {
                Some(lines) if view[1] > lines => quarters(Some(part(2)), [8, 32, 128]),
                Some(_) | None => quarters(None, [4, 16, 64]),
            },
            Self::Reach => {
                const METER: [u32; 2] = [18, 11];
                let [width, height] = view;
                // Sapien 0x140B51F00 takes the union of the orientation and
                // resolution branches at 0x140B040C0 and 0x140B04140.
                let large = if width > height { height > 720 } else { width > 1152 };
                if large {
                    Levels { half: Some(part(2)), small: [288, 180], tiny: [72, 45], mini: METER, meter: METER, fixed: true }
                } else {
                    Levels { meter: METER, ..quarters(Some(part(2)), [4, 16, 64]) }
                }
            }
            Self::Halo4 => quarters(Some(part(2)), [4, 16, 64]),
        }
    }
}

/// `min(1, 921600 / pixels)` for a picture wider than 1280 or higher than 720:
/// Halo 4's bloom keeps its strength when the picture grows.
fn resolution_scale([width, height]: [u32; 2]) -> f32 {
    if width > 1280 || height > 720 { (921_600.0 / (width as f32 * height as f32)).min(1.0) } else { 1.0 }
}

// ---------------------------------------------------------------------------
// What moves with the camera

/// The camera effects' share of one view.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BloomSettings {
    /// The threshold in Halo 3 and ODST, a factor in the later games.
    pub point: f32,
    pub inherent: f32,
    pub intensity: f32,
    pub self_illum: f32,
    /// Of the largest blur, the middle one and the smallest.
    pub colors: [[f32; 3]; 3],
}

impl BloomSettings {
    /// An object of Halo 4 or Halo 2 Anniversary on its own: the bloom of
    /// `environments\solo\m80_delta\m80_cam_fx_global`.
    pub const OBJECT_PREVIEW: Self = Self { point: 0.05, inherent: 0.0, intensity: 3.0, self_illum: 5.0, colors: [[1.0; 3]; 3] };
    /// An object of Reach on its own: `globals\defaults\default` of its kit.
    pub(crate) const REACH_OBJECT: Self =
        Self { point: 0.1, inherent: 0.0, intensity: 0.3, self_illum: 0.0, colors: [[0.0; 3], [0.240_627_5; 3], [1.0; 3]] };

    pub(crate) fn of(values: &CameraFxValues, curve: BloomCurve, stops: f32, boost: f32) -> Self {
        let point = match curve {
            BloomCurve::Halo3 { .. } => values.bloom_threshold_at(stops, boost),
            BloomCurve::Reach | BloomCurve::Halo4 => values.bloom_point,
        };
        Self {
            point,
            inherent: values.bloom_inherent,
            intensity: values.bloom_intensity,
            self_illum: values.bloom_self_illum,
            colors: values.bloom_colors,
        }
    }

    /// The color of one level times the intensity and `factor`, as a row.
    fn tint(&self, level: usize, factor: f32) -> [f32; 4] {
        let [r, g, b] = self.colors[level].map(|channel| finite(channel * self.intensity * factor));
        [r, g, b, 1.0]
    }
}

fn finite(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}

/// What the bloom of one view needs beside its settings.
#[derive(Clone, Copy)]
pub struct BloomView<'a> {
    pub size: [u32; 2],
    /// Halo 4's light shafts are in [`TargetId::LightShafts`]. The last add of
    /// the bloom takes them in.
    pub shafts: bool,
    /// The second color grading table, laid over the first by its weight.
    pub blend: Option<&'a Grading>,
}

// ---------------------------------------------------------------------------
// The passes

/// The first row of a pass that fills a level of `size`.
pub(crate) fn size_row([width, height]: [u32; 2]) -> [f32; 4] {
    [width as f32, height as f32, 0.0, 0.0]
}

/// `real`, `stored`: from what a level stores to its value and back.
fn storage_text(scale: f32, most: Option<f32>) -> String {
    let held = format!("x / {scale:?}");
    let held = most.map_or_else(|| held.clone(), |most| format!("min({held}, vec4<f32>({:?}))", most / 32.0));
    format!(
        r"
fn real(x: vec4<f32>) -> vec4<f32> {{
    return x * {scale:?};
}}
fn stored(x: vec4<f32>) -> vec4<f32> {{
    return {held};
}}
"
    )
}

fn gaussian_text(kind: BloomGaussian) -> &'static str {
    match kind {
        BloomGaussian::Nine => {
            r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = frag.xy / rows[0].xy;
    let t = vec2<f32>(1.0) / vec2<f32>(textureDimensions(input0));
    var sum = vec4<f32>(1e-8);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let weight = f32((2 - abs(x)) * (2 - abs(y))) / 16.0;
            sum += real(bilinear(input0, uv + vec2<f32>(f32(x), f32(y)) * 2.0 * t)) * weight;
        }
    }
    return stored(sum);
}
"
        }
        BloomGaussian::Sixteen => {
            r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = frag.xy / rows[0].xy;
    let t = vec2<f32>(1.0) / vec2<f32>(textureDimensions(input0));
    var sum = vec4<f32>(1e-8);
    for (var y = -3; y <= 3; y += 2) {
        for (var x = -3; x <= 3; x += 2) {
            sum += real(bilinear(input0, uv + vec2<f32>(f32(x), f32(y)) * t));
        }
    }
    return stored(sum / 16.0);
}
"
        }
    }
}

/// The down-sampling filter over a target that stores plain values. One row:
/// [`size_row`].
pub(crate) fn gaussian_pass(kind: BloomGaussian) -> ScreenPass {
    ScreenPass::new("downsample 4x4 gaussian", 1, 1, &format!("{}{}", storage_text(1.0, None), gaussian_text(kind)))
}

/// The five taps of one blur, along x (`across`) or y. Each tap stands half a
/// texel to the side of the line, as the kit's `offset` table says.
fn taps_text(offsets: [f32; 5], across: bool) -> String {
    let mut text = String::from("    let t = vec2<f32>(1.0) / vec2<f32>(textureDimensions(input0));\n    var sum = vec4<f32>(0.0);\n");
    for (offset, weight) in offsets.iter().zip(TAP_WEIGHTS) {
        let at = if across { format!("{offset:?}, 0.5") } else { format!("0.5, {offset:?}") };
        let _ = writeln!(text, "    sum += real(bilinear(input0, uv + vec2<f32>({at}) * t)) * {weight:?};");
    }
    text
}

/// The blur along x and the blur along y of the 11-wide binomial. One row:
/// [`size_row`]; the blur along y multiplies by a second one.
pub(crate) fn blur_passes(offsets: [f32; 5], scale: f32, most: Option<f32>) -> [ScreenPass; 2] {
    let storage = storage_text(scale, most);
    let pass = |label, rows, taps: String, times: &str| {
        let body = format!(
            r"{storage}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let uv = frag.xy / rows[0].xy;
{taps}    return stored(sum{times});
}}
"
        );
        ScreenPass::new(label, 1, rows, &body)
    };
    [pass("bloom across", 1, taps_text(offsets, true), ""), pass("bloom down", 2, taps_text(DOWN_OFFSETS, false), " * rows[1]")]
}

/// Taps of [`blur_passes`] for a picture that is only to be blurred.
pub(crate) const PLAIN_BLUR_OFFSETS: [f32; 5] = DOWN_OFFSETS;

/// The first pass of the curve in Halo 3 and ODST (`downsample_4x4_block_bloom`)
/// over the dark target, which holds the light 128 times down; and the second
/// (`downsample_4x4_block_bloom_LDR`) over the main target, which holds the
/// light up to 1 finely. `postprocess_player_view`: Halo 3 0x1408449A0, ODST
/// 0x1408CCA80.
#[derive(Debug)]
struct Halo3Source {
    halve: ScreenPass,
    dark: ScreenPass,
    main: ScreenPass,
}

/// `color` is never black (the kit starts its sums at 1e-8), so the divide stays
/// finite. The alpha is what the exposure is metered from.
const THRESHOLD_TEXT: &str = r"
fn threshold(color: vec3<f32>) -> vec4<f32> {
    let i = dot(color, vec3<f32>(0.299, 0.587, 0.114));
    let luma = max(i * rows[1].y, i - rows[1].x);
    return vec4<f32>(color * (luma / i), i);
}
";

/// ODST's compiled shader (`rasterizer\shaders\downsample_4x4_block_bloom`, both
/// of its blobs) undoes the storage of the dark target after the four taps are
/// summed: four straight pieces with breaks at (256, 512, 1024) / 1023, then
/// a square. The first two joins are continuous; the third jumps up. The
/// kit's source squares each tap instead; the blob is what runs.
const ODST_DECODE_TEXT: &str = r"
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
";

/// The average of the 4 x 4 block of the finer target that a texel covers. Halo
/// 3 halves with this filter too (`downsample_4x4_block`), and the screen blur
/// starts with it.
pub(crate) const BLOCK_TEXT: &str = r"
fn block_sum(uv: vec2<f32>) -> vec4<f32> {
    let t = vec2<f32>(1.0) / vec2<f32>(textureDimensions(input0));
    return bilinear(input0, uv - t) + bilinear(input0, uv + t) + bilinear(input0, uv + vec2<f32>(t.x, -t.y)) + bilinear(input0, uv + vec2<f32>(-t.x, t.y));
}
";

impl Halo3Source {
    fn new(odst: bool) -> Self {
        let halve = format!(
            r"{BLOCK_TEXT}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    return block_sum(frag.xy / rows[0].xy) * 0.25;
}}
"
        );
        let (decode, color) = if odst {
            (ODST_DECODE_TEXT, format!("vec3<f32>(odst_decode(sum.x), odst_decode(sum.y), odst_decode(sum.z)) * {DARK_COLOR_MULTIPLIER:?}"))
        } else {
            ("", format!("sum * {:?}", DARK_COLOR_MULTIPLIER / 4.0))
        };
        let dark = format!(
            r"{BLOCK_TEXT}{THRESHOLD_TEXT}{decode}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let sum = block_sum(frag.xy / rows[0].xy).rgb + vec3<f32>(1e-8);
    return threshold({color});
}}
"
        );
        // Both reads are the kit's own: its texel size is the level's, not the
        // main target's, so the four taps stand a whole texel of the level from
        // the center; and it reads the level at the corner between four texels.
        // `held` is what an 8-bit target makes of a value. Where a preview draws
        // into a float target in its place, one NaN would otherwise spread over
        // every blur.
        let main = format!(
            r"{THRESHOLD_TEXT}
fn held(x: f32) -> f32 {{
    if ((bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u) {{
        return 0.0;
    }}
    return clamp(x, 0.0, 1.0);
}}
fn main_texel(at: vec2<i32>) -> vec3<f32> {{
    let last = vec2<i32>(textureDimensions(input1)) - vec2<i32>(1);
    let v = textureLoad(input1, clamp(at, vec2<i32>(0), last), 0).rgb;
    return vec3<f32>(held(v.x), held(v.y), held(v.z));
}}
fn main_at(uv: vec2<f32>) -> vec3<f32> {{
    let p = uv * vec2<f32>(textureDimensions(input1)) - vec2<f32>(0.5);
    let base = floor(p);
    let f = p - base;
    let at = vec2<i32>(base);
    let first = mix(main_texel(at), main_texel(at + vec2<i32>(1, 0)), f.x);
    let second = mix(main_texel(at + vec2<i32>(0, 1)), main_texel(at + vec2<i32>(1, 1)), f.x);
    return mix(first, second, f.y);
}}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let uv = frag.xy / rows[0].xy;
    let t = vec2<f32>(1.0) / rows[0].xy;
    let sum = vec3<f32>(1e-8) + main_at(uv - t) + main_at(uv + t) + main_at(uv + vec2<f32>(t.x, -t.y)) + main_at(uv + vec2<f32>(-t.x, t.y));
    return max(threshold(sum * 0.25), bilinear(input0, uv + vec2<f32>(0.5, -0.5) * t));
}}
"
        );
        Self {
            halve: ScreenPass::new("bloom half", 1, 1, &halve),
            dark: ScreenPass::new(if odst { "bloom threshold odst" } else { "bloom threshold" }, 1, 2, &dark),
            main: ScreenPass::new("bloom threshold ldr", 2, 2, &main),
        }
    }
}

/// One bilinear read in the middle of the texel: `downsample_2x2` from twice the
/// size, `copy` else.
const READ_TEXT: &str = r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    return bilinear(input0, frag.xy / rows[0].xy);
}
";

#[derive(Debug)]
struct ReachSource {
    read: ScreenPass,
    curve: ScreenPass,
}

impl ReachSource {
    fn new() -> Self {
        // `downsample_2x2_block_bloom` (0x14184DBB0). The picture holds light
        // three stops down; the curve stores a quarter of its result, not an
        // eighth as the passes after it do.
        let curve = r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let c = clamp(bilinear(input0, frag.xy / rows[0].xy).rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * 8.0;
    let i = dot(c, vec3<f32>(0.299, 0.587, 0.114));
    return min(vec4<f32>(c * (rows[1].x * i + rows[1].y), i) * 0.25, vec4<f32>(8.0));
}
";
        Self { read: ScreenPass::new("bloom read", 1, 1, READ_TEXT), curve: ScreenPass::new("bloom curve reach", 1, 2, curve) }
    }
}

/// Rows in front of the tables: the size, the settings, and three for each of
/// two tables.
const TABLE_HEADER: usize = 8;
/// Two tables of 16 x 16 x 16, twelve texels a row: what the games ship.
const TABLE_ROWS: usize = 2 * (16usize * 16 * 16).div_ceil(12);
/// The most rows a uniform block holds on every device (64 KiB).
const UNIFORM_ROWS: usize = 4096;

type PackedGradingTable = (Weak<GradingTable>, Arc<[[f32; 4]]>);

/// Halo 4's curve (159) in the form its packed light target asks for: the
/// self-illumination is a ramp on the color, since that target has no alpha
/// (0x14277DC64, H2A 0x1427820D4 always choose it).
#[derive(Debug)]
struct Halo4Source {
    read: ScreenPass,
    /// Without a color table, with two of the usual size, with one larger, and
    /// with more than a uniform block holds (two 32-cubed tables of one fade),
    /// whose rows are a storage buffer.
    plain: ScreenPass,
    tables: ScreenPass,
    large: ScreenPass,
    storage: ScreenPass,
    /// The alphas of the tables in use, as rows. A table is packed once.
    packed: Mutex<Vec<PackedGradingTable>>,
}

impl Halo4Source {
    fn new() -> Self {
        let text = |graded| {
            let intensity = if graded { TABLE_TEXT } else { "\nfn graded(c: vec3<f32>) -> f32 {\n    return 0.0;\n}\n" };
            format!(
                r"{intensity}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let c = clamp(bilinear(input0, frag.xy / rows[0].xy).rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * 8.0;
    let ramp = clamp((dot(c, vec3<f32>(0.3086, 0.6094, 0.0820)) - 1.8) * 10.0, 0.0, 1.0) / 32.0;
    let intensity = graded(c);
    let k = rows[1].x * intensity + rows[1].y * ramp + rows[1].z;
    return vec4<f32>(c * k, intensity);
}}
"
            )
        };
        let curve = |label, rows, graded| ScreenPass::new(label, 1, rows, &text(graded));
        Self {
            read: ScreenPass::new("bloom read", 1, 1, READ_TEXT),
            plain: curve("bloom curve halo4", 2, false),
            tables: curve("bloom curve halo4 graded", TABLE_HEADER + TABLE_ROWS, true),
            large: curve("bloom curve halo4 graded large", UNIFORM_ROWS, true),
            storage: ScreenPass::storage("bloom curve halo4 graded storage", 1, &text(true)),
            packed: Mutex::default(),
        }
    }

    /// The pass and its rows. A table that cannot be read as `size` texels
    /// counts as none. Tables past a uniform block are read from a storage
    /// buffer: Halo 4 Sapien binds the one or two of a fade whatever their size
    /// (0x140C49960) and the curve (159, 0x140C4C825) weighs them by the count.
    fn curve(&self, size: [u32; 2], settings: &BloomSettings, tables: &[(&Arc<GradingTable>, f32)]) -> (&ScreenPass, Vec<[f32; 4]>) {
        let head = [finite(settings.point), finite(settings.self_illum), finite(settings.inherent), tables.len() as f32];
        let packed: Option<Vec<_>> = tables.iter().map(|(table, _)| self.packed(table)).collect();
        let packed = packed.unwrap_or_default();
        let needed = TABLE_HEADER + packed.iter().map(|rows| rows.len()).sum::<usize>();
        let pass = if packed.is_empty() {
            return (&self.plain, vec![size_row(size), head]);
        } else if needed <= TABLE_HEADER + TABLE_ROWS {
            &self.tables
        } else if needed <= UNIFORM_ROWS {
            &self.large
        } else {
            &self.storage
        };
        let mut rows = Vec::with_capacity(pass.rows().max(needed));
        rows.extend([size_row(size), head]);
        let mut start = TABLE_HEADER;
        for ((table, weight), texels) in tables.iter().zip(&packed) {
            let [width, height, depth] = table.size.map(|side| side as f32);
            let [sx, sy, sz] = table.scale.map(finite);
            let [ox, oy, oz] = table.offset.map(finite);
            rows.extend([[width, height, depth, start as f32], [sx, sy, sz, finite(*weight)], [ox, oy, oz, 0.0]]);
            start += texels.len();
        }
        rows.resize(TABLE_HEADER, [0.0; 4]);
        for texels in &packed {
            rows.extend_from_slice(texels);
        }
        if !pass.is_storage() {
            rows.resize(pass.rows(), [0.0; 4]);
        }
        (pass, rows)
    }

    fn packed(&self, table: &Arc<GradingTable>) -> Option<Arc<[[f32; 4]]>> {
        let mut kept = self.packed.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, rows)) = kept.iter().find(|(of, _)| std::ptr::eq(of.as_ptr(), Arc::as_ptr(table))) {
            return Some(rows.clone());
        }
        let rows: Arc<[[f32; 4]]> = packed_alpha(table.size, &table.alpha)?.into();
        kept.retain(|(of, _)| of.strong_count() > 0);
        kept.push((Arc::downgrade(table), rows.clone()));
        Some(rows)
    }
}

/// Three texels a float (a float holds 24 bits exactly), four floats a row.
fn packed_alpha(size: [u32; 3], alpha: &[u8]) -> Option<Vec<[f32; 4]>> {
    let texels = size.iter().try_fold(1usize, |texels, &side| texels.checked_mul(side as usize)).filter(|&texels| texels > 0)?;
    let alpha = alpha.get(..texels)?;
    let mut rows = vec![[0.0; 4]; texels.div_ceil(12)];
    for (at, bytes) in alpha.chunks(3).enumerate() {
        let word = bytes.iter().rev().fold(0u32, |word, &byte| (word << 8) | u32::from(byte));
        rows[at / 4][at % 4] = word as f32;
    }
    Some(rows)
}

/// `apply_color_grading(..).a` (`final_composite_functions`): one table counts
/// whole; two are weighed, and the light's own alpha, 0 here, has the rest.
const TABLE_TEXT: &str = r"
fn table_texel(i: vec3<i32>, size: vec3<i32>, start: i32) -> f32 {
    let c = clamp(i, vec3<i32>(0), size - vec3<i32>(1));
    let k = c.x + size.x * (c.y + size.y * c.z);
    let word = k / 3;
    let bits = u32(rows[start + word / 4][word % 4]);
    return f32((bits >> (u32(k % 3) * 8u)) & 255u) / 255.0;
}
fn table_alpha(c: vec3<f32>, first: i32) -> f32 {
    let size = vec3<i32>(rows[first].xyz);
    let start = i32(rows[first].w);
    let uvw = clamp(c * rows[first + 1].xyz + rows[first + 2].xyz, vec3<f32>(0.0), vec3<f32>(1.0));
    let p = uvw * vec3<f32>(size) - vec3<f32>(0.5);
    let base = floor(p);
    let f = p - base;
    let i = vec3<i32>(base);
    let near = mix(
        mix(table_texel(i, size, start), table_texel(i + vec3<i32>(1, 0, 0), size, start), f.x),
        mix(table_texel(i + vec3<i32>(0, 1, 0), size, start), table_texel(i + vec3<i32>(1, 1, 0), size, start), f.x), f.y);
    let far = mix(
        mix(table_texel(i + vec3<i32>(0, 0, 1), size, start), table_texel(i + vec3<i32>(1, 0, 1), size, start), f.x),
        mix(table_texel(i + vec3<i32>(0, 1, 1), size, start), table_texel(i + vec3<i32>(1, 1, 1), size, start), f.x), f.y);
    return mix(near, far, f.z);
}
fn graded(c: vec3<f32>) -> f32 {
    let first = table_alpha(c, 2);
    if (rows[1].w < 2.0) {
        return first;
    }
    var weight = rows[3].w;
    var sum = first * weight;
    if (rows[6].w > 0.0) {
        sum += table_alpha(c, 5) * rows[6].w;
        weight += rows[6].w;
    }
    return sum * weight;
}
";

/// `shaders\default_bitmaps\bitmaps\auto_exposure_weight` of Halo 3 and ODST: 18
/// x 10, one channel, rows from the top down. Reach's and Halo 4's is
/// [`REACH_EXPOSURE_WEIGHTS`].
#[rustfmt::skip]
const EXPOSURE_WEIGHTS: [u8; 180] = [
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

/// `exposure_downsample`: 32 or 96 taps over the smallest level before it is
/// blurred, each weighed by a bitmap. The result mixes the mean of the logarithms
/// with the logarithm of the mean by the sensitivity.
///
/// The level holds the bottom row of the picture first, the bitmap the top one,
/// so its heavy lower rows go to the lower part of the picture.
fn exposure_pass(rules: &BloomRules) -> ScreenPass {
    let (weights, taps, at, intensity) = match rules.curve {
        BloomCurve::Halo3 { .. } | BloomCurve::Reach => (
            if matches!(rules.curve, BloomCurve::Reach) { &REACH_EXPOSURE_WEIGHTS } else { &EXPOSURE_WEIGHTS },
            3,
            "vec2<f32>(f32(x), f32(y)) / vec2<f32>(textureDimensions(input0))",
            "tap.a",
        ),
        BloomCurve::Halo4 => {
            (&REACH_EXPOSURE_WEIGHTS, 11, "vec2<f32>(f32(x) / 24.0, f32(y) / 16.0)", "dot(tap.rgb, vec3<f32>(0.3086, 0.6094, 0.0820))")
        }
    };
    let mut list = String::with_capacity(weights.len() * 6);
    for weight in weights {
        let _ = write!(list, "{weight}.0,");
    }
    let body = format!(
        r"{storage}
var<private> weights: array<f32, 180> = array<f32, 180>({list});
fn weight_texel(i: vec2<i32>) -> f32 {{
    let c = clamp(i, vec2<i32>(0), vec2<i32>(17, 9));
    return weights[c.x + c.y * 18] / 255.0;
}}
fn weight_at(uv: vec2<f32>) -> f32 {{
    let p = uv * vec2<f32>(18.0, 10.0) - vec2<f32>(0.5);
    let base = floor(p);
    let f = p - base;
    let i = vec2<i32>(base);
    let first = mix(weight_texel(i), weight_texel(i + vec2<i32>(1, 0)), f.x);
    let second = mix(weight_texel(i + vec2<i32>(0, 1)), weight_texel(i + vec2<i32>(1, 1)), f.x);
    return mix(first, second, f.y);
}}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    var sum = vec3<f32>(0.0);
    for (var x = -{taps}; x <= {taps}; x += 2) {{
        for (var y = -7; y <= 7; y += 2) {{
            let at = vec2<f32>(0.5) + {at};
            let weight = weight_at(vec2<f32>(at.x, 1.0 - at.y));
            let tap = real(bilinear(input0, at));
            let intensity = {intensity};
            sum += weight * vec3<f32>(log2(0.00001 + intensity), intensity, 1.0);
        }}
    }}
    // A very short mini can put every tap in the weight bitmap's zero border.
    // The center sample still measures the picture when there is no weight.
    if (sum.z == 0.0) {{
        let tap = real(bilinear(input0, vec2<f32>(0.5)));
        return vec4<f32>(log2(0.00001 + {intensity}));
    }}
    let mean = sum.xy / sum.z;
    return vec4<f32>(mix(mean.x, log2(0.00001 + mean.y), rows[0].x));
}}
",
        storage = storage_text(rules.stored_scale, rules.stored_most),
    );
    ScreenPass::new("bloom exposure", 1, 1, &body)
}

// ---------------------------------------------------------------------------
// The chain

#[derive(Debug)]
enum Source {
    Halo3(Halo3Source),
    Reach(ReachSource),
    Halo4(Box<Halo4Source>),
}

/// A game's bloom: shaders made once at load, stages made for each view.
#[derive(Debug)]
pub struct BloomChain {
    rules: &'static BloomRules,
    source: Source,
    gaussian: ScreenPass,
    across: ScreenPass,
    down: ScreenPass,
    /// The add under the largest blur, whose alpha becomes the factor of the
    /// next one.
    add_alpha1: ScreenPass,
    add: ScreenPass,
    add_shafts: Option<ScreenPass>,
    exposure: ScreenPass,
}

const POINT_TEXT: &str = r"
fn point(t: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(t));
    let pixel = vec2<i32>(floor(uv * vec2<f32>(size)));
    return textureLoad(t, clamp(pixel, vec2<i32>(0), size - vec2<i32>(1)), 0);
}
";

const HDR: TargetRef = TargetRef::Hdr;
const HALF: TargetRef = TargetRef::Frame(TargetId::BloomHalf);
/// Halo 3: the second halved picture. Reach: the quarter-size curve.
const HALF_SCRATCH: TargetRef = TargetRef::Frame(TargetId::BloomHalfScratch);
const SMALL: TargetRef = TargetRef::Frame(TargetId::BloomSmall);
const SMALL_SCRATCH: TargetRef = TargetRef::Frame(TargetId::BloomSmallScratch);
const TINY: TargetRef = TargetRef::Frame(TargetId::BloomTiny);
const TINY_SCRATCH: TargetRef = TargetRef::Frame(TargetId::BloomTinyScratch);
const MINI: TargetRef = TargetRef::Frame(TargetId::BloomMini);
const MINI_SCRATCH: TargetRef = TargetRef::Frame(TargetId::BloomMiniScratch);
const METER: TargetRef = TargetRef::Frame(TargetId::ExposureInput);

impl BloomChain {
    pub(crate) fn small_size(&self, view: [u32; 2]) -> [u32; 2] {
        self.rules.sizes.levels(view).small
    }

    pub fn new(rules: &'static BloomRules) -> Self {
        let storage = storage_text(rules.stored_scale, rules.stored_most);
        let add = |label, with_shafts, value: &str| {
            let (inputs, filter, fine_sample) = if with_shafts {
                (3, POINT_TEXT, "point(input0, uv)")
            } else {
                (2, "", "bilinear(input0, uv)")
            };
            let body = format!(
                r"{storage}{filter}
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {{
    let uv = frag.xy / rows[0].xy;
    let k = rows[1].rgb;
    let fine = real({fine_sample});
    let coarse = real(bilinear(input1, uv));
    return stored({value});
}}
"
            );
            ScreenPass::new(label, inputs, 2, &body)
        };
        // Pass 66. Halo 4's keeps the alpha of its curve, the others write 1.
        let add_alpha1 = match rules.curve {
            BloomCurve::Halo3 { .. } | BloomCurve::Reach => "vec4<f32>(k * fine.rgb + coarse.rgb, 1.0)",
            BloomCurve::Halo4 => "vec4<f32>(k, dot(k, vec3<f32>(0.299, 0.587, 0.114))) * fine + coarse",
        };
        // Explicit 10 entry 1 uses point, bilinear, point for the three
        // inputs (Halo 4 0x140C4A100, H2A 0x1408BB3B0).
        let add_text = "vec4<f32>(k * fine.rgb * coarse.a + coarse.rgb, coarse.a)";
        let shafts_text = "vec4<f32>(k * fine.rgb * coarse.a + coarse.rgb + point(input2, uv).rgb, coarse.a)";
        let [across, down] = blur_passes(rules.offsets, rules.stored_scale, rules.stored_most);
        Self {
            rules,
            source: match rules.curve {
                BloomCurve::Halo3 { odst } => Source::Halo3(Halo3Source::new(odst)),
                BloomCurve::Reach => Source::Reach(ReachSource::new()),
                BloomCurve::Halo4 => Source::Halo4(Box::new(Halo4Source::new())),
            },
            gaussian: ScreenPass::new("bloom gaussian", 1, 1, &format!("{storage}{}", gaussian_text(rules.gaussian))),
            across,
            down,
            add_alpha1: add("bloom add alpha1", false, add_alpha1),
            add: add("bloom add", false, add_text),
            add_shafts: matches!(rules.curve, BloomCurve::Halo4).then(|| add("bloom add with shafts", true, shafts_text)),
            exposure: exposure_pass(rules),
        }
    }

    /// Every shader a stage of this chain can name.
    pub(crate) fn shaders(&self) -> Vec<&Arc<ShaderStage>> {
        let source: Vec<&ScreenPass> = match &self.source {
            Source::Halo3(source) => vec![&source.halve, &source.dark, &source.main],
            Source::Reach(source) => vec![&source.read, &source.curve],
            Source::Halo4(source) => vec![&source.read, &source.plain, &source.tables, &source.large, &source.storage],
        };
        let shared = [&self.gaussian, &self.across, &self.down, &self.add_alpha1, &self.add, &self.exposure];
        source.into_iter().chain(shared).chain(&self.add_shafts).map(ScreenPass::stage).collect()
    }

    /// The levels for a view of `size`.
    pub fn targets(&self, size: [u32; 2], out: &mut Vec<TargetDesc>) {
        let light = wgpu::TextureFormat::Rgba16Float;
        let levels = self.rules.sizes.levels(size);
        if let Some(half) = levels.half {
            match self.source {
                // Two halved pictures, stored as the ones they come from.
                Source::Halo3(_) => out.extend(
                    [TargetId::BloomHalf, TargetId::BloomHalfScratch]
                        .map(|id| TargetDesc::sized(id, wgpu::TextureFormat::Rgba8UnormSrgb, half)),
                ),
                Source::Reach(_) => {
                    out.push(TargetDesc::sized(TargetId::BloomHalf, light, half));
                    if levels.fixed {
                        out.push(TargetDesc::divided(TargetId::BloomHalfScratch, light, 4));
                    }
                }
                Source::Halo4(_) => out.push(TargetDesc::sized(TargetId::BloomHalf, light, half)),
            }
        }
        let mut level = |ids: [TargetId; 2], size| out.extend(ids.map(|id| TargetDesc::sized(id, light, size)));
        level([TargetId::BloomSmall, TargetId::BloomSmallScratch], levels.small);
        level([TargetId::BloomTiny, TargetId::BloomTinyScratch], levels.tiny);
        level([TargetId::BloomMini, TargetId::BloomMiniScratch], levels.mini);
    }

    pub(crate) fn exposure_targets(&self, size: [u32; 2], out: &mut Vec<TargetDesc>) {
        let light = wgpu::TextureFormat::Rgba16Float;
        out.push(TargetDesc::sized(TargetId::ExposureInput, light, self.rules.sizes.levels(size).meter));
        out.push(TargetDesc::sized(TargetId::Exposure, light, [1, 1]));
    }

    /// Reads the lit picture ([`TargetRef::Hdr`], and [`TargetId::Dark`] in Halo
    /// 3 and ODST) and leaves the bloom in [`TargetId::BloomSmall`].
    pub fn stages<G: FeatureGame>(
        &self,
        view: BloomView<'_>,
        settings: &BloomSettings,
        grading: Option<&Grading>,
        slot: G::Slot,
        out: &mut StageList<G>,
    ) {
        self.stages_with_exposure(view, settings, grading, None, slot, out);
    }

    pub(crate) fn stages_with_exposure<G: FeatureGame>(
        &self,
        view: BloomView<'_>,
        settings: &BloomSettings,
        grading: Option<&Grading>,
        exposure: Option<f32>,
        slot: G::Slot,
        out: &mut StageList<G>,
    ) {
        let levels = self.rules.sizes.levels(view.size);
        let [small, tiny, mini] = [levels.small, levels.tiny, levels.mini].map(size_row);
        let factor = if self.rules.scaled_by_resolution { resolution_scale(view.size) } else { 1.0 };
        let ones = [1.0; 4];
        let mut push = |stage| out.push(slot, stage);

        // The curve, into the scratch surface of the first level.
        match &self.source {
            Source::Halo3(source) => {
                let mut lit = [TargetRef::Frame(TargetId::Dark), HDR];
                if let Some(half) = levels.half {
                    for (from, to) in lit.iter_mut().zip([HALF, HALF_SCRATCH]) {
                        push(source.halve.draw(StageId::BloomSource, &[*from], to, &[size_row(half)]));
                        *from = to;
                    }
                }
                let [dark, main] = lit;
                let rows = [small, [finite(settings.point), finite(settings.inherent), 0.0, 0.0]];
                push(source.dark.draw(StageId::BloomThreshold, &[dark], SMALL, &rows));
                push(source.main.draw(StageId::BloomThresholdLdr, &[SMALL, main], SMALL_SCRATCH, &rows));
            }
            Source::Reach(source) => {
                let curve = [finite(settings.point), finite(settings.inherent), 0.0, 0.0];
                push(source.read.draw(StageId::BloomSource, &[HDR], HALF, &[size_row(levels.half.unwrap_or(view.size))]));
                if levels.fixed {
                    let quarter = size_row(TargetSize::Divided(4).at(view.size));
                    push(source.curve.draw(StageId::BloomThreshold, &[HALF], HALF_SCRATCH, &[quarter, curve]));
                    push(source.read.draw(StageId::BloomSource, &[HALF_SCRATCH], SMALL_SCRATCH, &[small]));
                } else {
                    push(source.curve.draw(StageId::BloomThreshold, &[HALF], SMALL_SCRATCH, &[small, curve]));
                }
            }
            Source::Halo4(source) => {
                let tables: Vec<_> = [grading, view.blend].into_iter().flatten().filter_map(Grading::table).collect();
                push(source.read.draw(StageId::BloomSource, &[HDR], HALF, &[size_row(levels.half.unwrap_or(view.size))]));
                let (pass, rows) = source.curve(levels.small, settings, &tables);
                push(pass.draw(StageId::BloomThreshold, &[HALF], SMALL_SCRATCH, &rows));
            }
        }

        // Reach 0x140B4FE10 meters the actual mini before its blur. The 18 x 11
        // surface is only a resize of that same level when the sizes differ.
        push(self.gaussian.draw(StageId::BloomDown, &[SMALL_SCRATCH], TINY_SCRATCH, &[tiny]));
        let smallest = if exposure.is_some() && levels.meter == levels.mini { METER } else { MINI };
        push(self.gaussian.draw(StageId::BloomDown, &[TINY_SCRATCH], smallest, &[mini]));
        if let Some(sensitivity) = exposure {
            if let Source::Reach(source) = &self.source
                && smallest == MINI
            {
                push(source.read.draw(StageId::BloomDown, &[MINI], METER, &[size_row(levels.meter)]));
            }
            self.exposure_stage(sensitivity, slot, out);
        }

        // And up again.
        let mut push = |stage| out.push(slot, stage);
        let [large, medium, fine] = [0, 1, 2].map(|level| settings.tint(level, factor));
        push(self.across.draw(StageId::BloomBlurAcross, &[smallest], MINI_SCRATCH, &[mini]));
        push(self.down.draw(StageId::BloomBlurDown, &[MINI_SCRATCH], MINI, &[mini, large]));
        push(self.add_alpha1.draw(StageId::BloomAdd, &[TINY_SCRATCH, MINI], TINY, &[tiny, medium]));
        push(self.across.draw(StageId::BloomBlurAcross, &[TINY], TINY_SCRATCH, &[tiny]));
        push(self.down.draw(StageId::BloomBlurDown, &[TINY_SCRATCH], TINY, &[tiny, ones]));
        push(self.small_add(view.shafts, &[small, fine]));
        push(self.across.draw(StageId::BloomBlurAcross, &[SMALL], SMALL_SCRATCH, &[small]));
        push(self.down.draw(StageId::BloomBlurDown, &[SMALL_SCRATCH], SMALL, &[small, ones]));
    }

    pub(crate) fn small_add(&self, shafts: bool, rows: &[[f32; 4]; 2]) -> crate::render::render_stages::StageDesc {
        match &self.add_shafts {
            Some(add) if shafts => add.draw(StageId::BloomAdd, &[SMALL_SCRATCH, TINY, TargetRef::Frame(TargetId::LightShafts)], SMALL, rows),
            Some(_) | None => self.add.draw(StageId::BloomAdd, &[SMALL_SCRATCH, TINY], SMALL, rows),
        }
    }

    /// One texel in [`TargetId::Exposure`]: the logarithm of how bright the
    /// picture is. Its source is the unblurred 18 x 11 view of the mini.
    pub fn exposure_stage<G: FeatureGame>(&self, sensitivity: f32, slot: G::Slot, out: &mut StageList<G>) {
        let rows = [[finite(sensitivity), 0.0, 0.0, 0.0]];
        out.push(slot, self.exposure.draw(StageId::Exposure, &[METER], TargetRef::Frame(TargetId::Exposure), &rows));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::rasterizer::Gpu;
    use crate::render::render_stages::{StageDesc, StageKind};
    use crate::render::views::game_views::{Halo3Game, Halo4Game, ReachGame};

    const GAMES: [GameId; 5] = [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];

    fn rules(game: GameId) -> &'static BloomRules {
        BloomRules::of(game).expect("a game with a bloom")
    }

    #[test]
    fn every_text_is_valid() {
        for game in GAMES {
            for stage in BloomChain::new(rules(game)).shaders() {
                crate::render::screen_postprocess::assert_wgsl(stage.source().text());
            }
        }
        gaussian_pass(BloomGaussian::Nine).assert_valid();
    }

    /// Sapien's sizes: to the nearest whole, and the half step of Halo 3 only,
    /// from 1,081 lines on.
    #[test]
    fn the_levels_have_the_games_sizes() {
        let sizes = |game: GameId, view| {
            let levels = rules(game).sizes.levels(view);
            (levels.half, [levels.small, levels.tiny, levels.mini])
        };
        let full_hd = [[480, 270], [120, 68], [30, 17]];
        assert_eq!(sizes(GameId::Halo3, [1920, 1080]), (None, full_hd));
        assert_eq!(sizes(GameId::Halo3Odst, [1920, 1080]), (None, full_hd));
        assert_eq!(sizes(GameId::Halo3, [1920, 1081]), (Some([960, 541]), [[240, 135], [60, 34], [15, 8]]));
        assert_eq!(sizes(GameId::Halo3, [2460, 1568]), (Some([1230, 784]), [[308, 196], [77, 49], [19, 12]]));
        assert_eq!(sizes(GameId::Halo3Odst, [2460, 1568]), (None, [[615, 392], [154, 98], [38, 25]]));
        assert_eq!(sizes(GameId::Halo3, [300, 300]), (None, [[75, 75], [19, 19], [5, 5]]));
        assert_eq!(sizes(GameId::Halo4, [1920, 1080]), (Some([960, 540]), full_hd));
        assert_eq!(sizes(GameId::Halo3, [1, 1]), (None, [[1, 1]; 3]));
    }

    /// The orientation decides which axis is compared against its boundary.
    #[test]
    fn reach_has_fixed_sizes_for_a_large_picture() {
        let levels = |view| rules(GameId::HaloReach).sizes.levels(view);
        assert!(!levels([1920, 720]).fixed);
        assert!(levels([1920, 721]).fixed);
        assert!(!levels([1152, 2112]).fixed);
        assert!(levels([1153, 2112]).fixed);
        assert!(!levels([1152, 1152]).fixed);
        assert!(levels([1153, 1153]).fixed);
        assert_eq!([levels([3840, 2160]).small, levels([3840, 2160]).tiny, levels([3840, 2160]).mini], [[288, 180], [72, 45], [18, 11]]);
        for view in [[300, 300], [3840, 2160]] {
            assert_eq!(levels(view).meter, [18, 11]);
        }
    }

    #[test]
    fn the_taps_of_a_blur_keep_the_light() {
        assert_eq!(TAP_WEIGHTS.iter().sum::<f32>(), 1.0);
    }

    fn list<G: FeatureGame>(game: GameId, size: [u32; 2], settings: &BloomSettings, slot: G::Slot) -> (Vec<StageDesc>, Vec<TargetDesc>) {
        let chain = BloomChain::new(rules(game));
        let (mut targets, mut stages) = (Vec::new(), StageList::<G>::new());
        chain.targets(size, &mut targets);
        chain.exposure_targets(size, &mut targets);
        chain.stages_with_exposure(BloomView { size, shafts: false, blend: None }, settings, None, Some(0.4), slot, &mut stages);
        (stages.finish(), targets)
    }

    #[test]
    fn reach_meters_its_unblurred_mini_at_eighteen_by_eleven() {
        use crate::render::render_frame_slots::ReachSlot;
        let settings = BloomSettings::REACH_OBJECT;
        for (size, source) in [([640, 480], MINI), ([1152, 704], TINY_SCRATCH), ([1920, 1080], TINY_SCRATCH)] {
            let (stages, targets) = list::<ReachGame>(GameId::HaloReach, size, &settings, ReachSlot::Bloom);
            let at = stages.iter().position(|stage| stage.id == StageId::Exposure).expect("meter");
            assert_eq!(stages[at].targets.inputs, [METER]);
            assert_eq!(stages[at - 1].targets.color, [METER]);
            assert_eq!(stages[at - 1].targets.inputs, [source]);
            assert_eq!(stages[at + 1].id, StageId::BloomBlurAcross);
            let meter = targets.iter().find(|target| target.id == TargetId::ExposureInput).expect("meter source");
            assert_eq!(meter.size.at(size), [18, 11]);
        }
        let chain = BloomChain::new(rules(GameId::HaloReach));
        let mut object = StageList::<ReachGame>::new();
        let mut targets = Vec::new();
        chain.targets([640, 480], &mut targets);
        chain.stages(BloomView { size: [640, 480], shafts: false, blend: None }, &settings, None, ReachSlot::Bloom, &mut object);
        assert!(object.finish().iter().all(|stage| stage.id != StageId::Exposure && !stage.targets.color.contains(&METER)));
        assert!(targets.iter().all(|target| !matches!(target.id, TargetId::Exposure | TargetId::ExposureInput)));
    }

    /// Every stage reads what an earlier one wrote, writes a target of the size
    /// its first row names, and never the target it reads.
    #[test]
    fn a_chain_hangs_together() {
        use crate::render::render_frame_slots::{Halo3Slot, Halo4Slot, ReachSlot};
        let settings = BloomSettings::OBJECT_PREVIEW;
        for size in [[640, 480], [2460, 1568], [3840, 2160]] {
            for (game, (stages, targets)) in [
                (GameId::Halo3, list::<Halo3Game>(GameId::Halo3, size, &settings, Halo3Slot::Bloom)),
                (GameId::Halo3Odst, list::<Halo3Game>(GameId::Halo3Odst, size, &settings, Halo3Slot::Bloom)),
                (GameId::HaloReach, list::<ReachGame>(GameId::HaloReach, size, &settings, ReachSlot::Bloom)),
                (GameId::Halo4, list::<Halo4Game>(GameId::Halo4, size, &settings, Halo4Slot::Bloom)),
            ] {
                let mut written = vec![HDR, TargetRef::Frame(TargetId::Dark)];
                for stage in &stages {
                    let to = stage.targets.color[0];
                    let TargetRef::Frame(id) = to else { panic!("{game:?}: a level") };
                    assert!(stage.targets.inputs.iter().all(|input| written.contains(input) && *input != to), "{game:?} {size:?}: {id:?}");
                    let StageKind::FullScreen(draw) = &stage.kind else { panic!("{game:?}: a pass") };
                    let size_of = targets.iter().find(|target| target.id == id).expect("a declared target").size.at(size);
                    if id != TargetId::Exposure {
                        assert_eq!(draw.constants.as_ref().expect("rows")[0], size_row(size_of), "{game:?} {size:?}: {id:?}");
                    }
                    written.push(to);
                }
                assert!(written.contains(&SMALL) && written.contains(&TargetRef::Frame(TargetId::Exposure)));
            }
        }
    }

    /// Settings that move are constants: the shaders of two views are the same.
    #[test]
    fn a_moving_setting_changes_no_shader() {
        let chain = BloomChain::new(rules(GameId::Halo4));
        let ids = |settings: &BloomSettings| {
            let mut stages = StageList::<Halo4Game>::new();
            chain.stages(BloomView { size: [800, 600], shafts: false, blend: None }, settings, None, crate::render::render_frame_slots::Halo4Slot::Bloom, &mut stages);
            let stages = stages.finish();
            assert!(stages.iter().all(|stage| matches!(stage.kind, StageKind::FullScreen(_))));
            stages.iter().map(|stage| format!("{:?} {:?}", stage.id, stage.targets)).collect::<Vec<_>>()
        };
        assert_eq!(ids(&BloomSettings::OBJECT_PREVIEW), ids(&BloomSettings { intensity: 0.5, point: 2.0, ..BloomSettings::OBJECT_PREVIEW }));
    }

    #[test]
    fn a_table_is_packed_three_texels_a_float() {
        let alpha: Vec<u8> = (0..27u8).map(|at| at * 9).collect();
        let rows = packed_alpha([3; 3], &alpha).expect("a table");
        assert_eq!(rows.len(), 3);
        for (at, &byte) in alpha.iter().enumerate() {
            let word = rows[at / 12][at / 3 % 4] as u32;
            assert_eq!((word >> (at % 3 * 8)) & 255, u32::from(byte), "texel {at}");
        }
        assert!(packed_alpha([4; 3], &alpha).is_none(), "fewer texels than the size asks for");
        assert!(packed_alpha([0, 3, 3], &alpha).is_none());
    }

    /// Both MCC blobs jump from about 0.502 to 0.627 before squaring at the third breakpoint.
    #[test]
    fn odst_decode_has_the_mcc_breakpoints() {
        let piece = |slope: f32, offset: f32| move |s: f32| slope * s + offset;
        let pieces = [piece(1.002_941_1, 0.0), piece(0.501_470_57, 0.125_490_2), piece(0.250_735_28, 0.250_980_4), piece(0.125_367_64, 0.501_960_8)];
        for (pair, at) in pieces.windows(2).zip([0.250_244_38, 0.500_488_76]) {
            assert!((pair[0](at) - pair[1](at)).abs() < 1e-3, "at {at}");
        }
        let last_break = 1.000_977_5;
        assert!((pieces[2](last_break) - 0.501_960_8).abs() < 1e-4);
        assert!((pieces[3](last_break) - 0.627_451).abs() < 1e-4);
        assert!((pieces[3](4.0) - 1.003_43).abs() < 1e-4);
    }

    #[test]
    fn halo4s_bloom_keeps_its_strength_in_a_larger_picture() {
        assert_eq!(resolution_scale([1280, 720]), 1.0);
        assert_eq!(resolution_scale([2560, 1440]), 0.25);
        assert_eq!(resolution_scale([1300, 100]), 1.0);
    }

    fn texture(gpu: &Gpu, [width, height]: [u32; 2]) -> wgpu::Texture {
        gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bloom test"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    /// A texture with `value(x, y)` in all four channels.
    fn filled(gpu: &Gpu, size: [u32; 2], value: impl Fn(u32, u32) -> f32) -> wgpu::Texture {
        let [width, height] = size;
        let texture = texture(gpu, size);
        let texels = (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
        let bytes: Vec<u8> = texels.flat_map(|(x, y)| [value(x, y); 4]).flat_map(f32::to_le_bytes).collect();
        gpu.queue.write_texture(
            texture.as_image_copy(),
            &bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 16), rows_per_image: None },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        texture
    }

    /// Runs `pass` as the executor does and gives the texels back.
    fn run(gpu: &Gpu, pass: &ScreenPass, inputs: &[&wgpu::Texture], rows: &[[f32; 4]], size: [u32; 2]) -> Vec<[f32; 4]> {
        let output = texture(gpu, size);
        let source = format!(
            "{}\n@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n    return vec4<f32>(p * 2.0 - 1.0, 0.5, 1.0);\n}}\n",
            pass.stage().source().text()
        );
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("bloom test"), source: wgpu::ShaderSource::Wgsl(source.into()) });
        let pipeline = gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bloom test"),
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: output.format(), blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let views: Vec<_> = inputs.iter().map(|input| input.create_view(&wgpu::TextureViewDescriptor::default())).collect();
        let block: Vec<u8> = rows.iter().flatten().flat_map(|value| value.to_le_bytes()).collect();
        let usage = if pass.is_storage() { wgpu::BufferUsages::STORAGE } else { wgpu::BufferUsages::UNIFORM };
        let buffer = gpu.buffer_with_contents("bloom test", &block, usage);
        let resources = views.iter().map(wgpu::BindingResource::TextureView).chain([buffer.as_entire_binding()]);
        let entries: Vec<_> = resources.enumerate().map(|(at, resource)| wgpu::BindGroupEntry { binding: at as u32, resource }).collect();
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom test"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let view = output.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bloom test") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom test"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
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
        let bytes = crate::rasterizer::rasterizer_readback::read_back(gpu, &output, wgpu::TextureAspect::All, 0, 0).expect("the texture reads back");
        let floats: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        floats.as_chunks::<4>().0.to_vec()
    }

    /// Where the second threshold reads, with the curve switched off (no
    /// threshold, everything inherent): its taps stand a texel of the level from
    /// the center each way, so a lit pixel in one texel's middle shows in the
    /// four diagonal ones; the first threshold's level is read at a corner
    /// between four texels.
    #[test]
    fn the_second_threshold_reads_a_level_texel_apart_and_at_the_corner() {
        let Some(gpu) = crate::harness::device::gpu_for("the_second_threshold_reads_a_level_texel_apart_and_at_the_corner") else { return };
        let source = Halo3Source::new(false);
        let level = [4, 4];
        let lit = |at: [u32; 2]| move |x: u32, y: u32| if [x, y] == at { 1.0 } else { 0.0 };
        let black = |_: u32, _: u32| 0.0;
        let read = |main: &wgpu::Texture, dark: &wgpu::Texture| run(gpu, &source.main, &[dark, main], &[size_row(level), [0.0, 1.0, 0.0, 0.0]], level);
        let main = read(&filled(gpu, [16, 16], lit([6, 6])), &filled(gpu, level, black));
        let dark = read(&filled(gpu, [16, 16], black), &filled(gpu, level, lit([1, 1])));
        for (at, (main, dark)) in main.iter().zip(&dark).enumerate() {
            let (x, y) = (at % 4, at / 4);
            // A quarter of the pixel in a tap, one of four taps.
            let from_main = if [0, 2].contains(&x) && [0, 2].contains(&y) { 1.0 / 16.0 } else { 0.0 };
            let from_dark = if [0, 1].contains(&x) && [1, 2].contains(&y) { 1.0 / 4.0 } else { 0.0 };
            assert!((main[0] - from_main).abs() < 1e-5 && (main[3] - from_main).abs() < 1e-5, "main at {x}, {y}: {main:?}");
            assert!((dark[0] - from_dark).abs() < 1e-5 && (dark[3] - from_dark).abs() < 1e-5, "dark at {x}, {y}: {dark:?}");
        }
    }

    /// The lower part of the picture weighs more, and the lower part is the
    /// first rows of the level.
    #[test]
    fn the_exposure_weighs_the_lower_part_of_the_picture_more() {
        let lower: u32 = EXPOSURE_WEIGHTS[90..].iter().map(|&weight| u32::from(weight)).sum();
        let upper: u32 = EXPOSURE_WEIGHTS[..90].iter().map(|&weight| u32::from(weight)).sum();
        assert!(lower > upper, "the bitmap itself: {lower} against {upper}");
        let Some(gpu) = crate::harness::device::gpu_for("the_exposure_weighs_the_lower_part_of_the_picture_more") else { return };
        for game in GAMES {
            let pass = exposure_pass(rules(game));
            let meter = |bright: fn(u32) -> bool| {
                let level = filled(gpu, [18, 10], |_, row| if bright(row) { 1.0 } else { 0.01 });
                run(gpu, &pass, &[&level], &[[0.4, 0.0, 0.0, 0.0]], [1, 1])[0][0]
            };
            let (bottom, top) = (meter(|row| row < 5), meter(|row| row >= 5));
            assert!(bottom > top + 0.1, "{game:?}: bottom {bottom}, top {top}");
        }
    }

    #[test]
    #[allow(clippy::disallowed_methods, reason = "compare against the original kit bitmap")]
    fn the_exposure_weights_are_the_kits_bitmap() {
        for (game, weights) in [(GameId::Halo3, &EXPOSURE_WEIGHTS), (GameId::HaloReach, &REACH_EXPOSURE_WEIGHTS), (GameId::Halo4, &REACH_EXPOSURE_WEIGHTS)] {
            let tags = blam_tags::test_kits::game_kit_tags(game).unwrap_or_default();
            let file = tags.join("shaders/default_bitmaps/bitmaps/auto_exposure_weight.bitmap");
            if !file.exists() {
                blam_tags::test_kits::skip_missing(blam_tags::test_kits::kit_var(game).unwrap_or_default(), &file);
                continue;
            }
            let tag = blam_tags::TagFile::read(&file).expect("the bitmap reads");
            let bitmap = blam_tags::bitmap::Bitmap::new(&tag).expect("a bitmap");
            let image = bitmap.image(0).expect("one image");
            assert_eq!((image.width(), image.height()), (18, 10));
            let pixels = image.pixel_bytes().expect("pixels");
            let rgba = blam_tags::bitmap::decode::decode_to_rgba8(image.format().expect("a format"), 18, 10, pixels, bitmap.p8_palette()).expect("decodes");
            let green: Vec<u8> = rgba.as_chunks::<4>().0.iter().map(|texel| texel[1]).collect();
            assert_eq!(green, weights.to_vec(), "{game:?}");
        }
    }

    /// With `BLAM_TEST_H4EK`: an object alone blooms as
    /// `m80_cam_fx_global` says.
    #[test]
    #[allow(clippy::disallowed_methods, reason = "compare against the kit's camera effects")]
    fn the_object_preview_bloom_is_m80s() {
        let Some(tags) = blam_tags::test_kits::game_kit_tags(GameId::Halo4) else { return };
        let file = tags.join("environments/solo/m80_delta/m80_cam_fx_global.camera_fx_settings");
        if !file.exists() {
            blam_tags::test_kits::skip_missing(blam_tags::test_kits::kit_var(GameId::Halo4).unwrap_or_default(), &file);
            return;
        }
        let tag = blam_tags::TagFile::read(&file).expect("m80's camera effects read");
        let root = tag.root();
        let real = |holder: &str, field: &str| {
            root.descend(holder).and_then(|holder| holder.read_real(field)).unwrap_or_else(|| panic!("{holder}: {field}"))
        };
        let color = |holder: &str, field: &str| match root.descend(holder).and_then(|holder| holder.field(field)).and_then(|field| field.value()) {
            Some(blam_tags::TagFieldData::RealRgbColor(color)) => [color.red, color.green, color.blue],
            _ => panic!("{holder}: {field} is no color"),
        };
        let tagged = BloomSettings {
            point: real("bloom_highlight", "highlight bloom"),
            inherent: real("bloom_inherent", "inherent bloom"),
            intensity: real("bloom_intensity", "bloom intensity"),
            self_illum: real("bloom_self_illum", "self-illum bloom bloom"),
            colors: [
                color("bloom_large_color", "large color"),
                color("bloom_medium_color", "medium color"),
                color("bloom_small_color", "small color"),
            ],
        };
        assert_eq!(tagged, BloomSettings::OBJECT_PREVIEW);
    }

    /// A table whose alpha is `alpha(x, y, z)`. Its colors are never read here.
    fn table(size: [u32; 3], scale: [f32; 3], offset: [f32; 3], alpha: impl Fn(u32, u32, u32) -> u8) -> Arc<GradingTable> {
        use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
        use crate::render_methods::render_method_submit::MaterialTexture;
        let [width, height, depth] = size;
        let at = (0..depth).flat_map(|z| (0..height).flat_map(move |y| (0..width).map(move |x| (x, y, z))));
        let alpha: Vec<u8> = at.map(|(x, y, z)| alpha(x, y, z)).collect();
        let texture = MaterialTexture::frame(TargetRef::Hdr, SamplerState::point_clamp());
        Arc::new(GradingTable { size, texture, scale, offset, alpha: alpha.into() })
    }

    const CURVE_SETTINGS: BloomSettings = BloomSettings { point: 0.25, inherent: 1.0 / 64.0, self_illum: 4.0, ..BloomSettings::OBJECT_PREVIEW };

    /// Halo 4's curve reads a table only when the camera has one: the plain
    /// curve without, the pass for the games' 16³ tables with one or two, the
    /// whole uniform block for a larger one, a storage buffer for two large
    /// ones, and the plain curve again when a table cannot be read. Each table
    /// is packed once, however many frames ask for it.
    #[test]
    fn the_halo4_curve_takes_a_table_pass_only_with_tables() {
        let source = Halo4Source::new();
        let settings = CURVE_SETTINGS;
        let (scale, offset) = ([15.0 / 16.0; 3], [0.5 / 16.0; 3]);
        let small = table([16; 3], scale, offset, |x, _, _| if x >= 8 { 255 } else { 0 });
        let other = table([16; 3], scale, offset, |_, _, z| (z * 16) as u8);
        let large = table([32; 3], scale, offset, |x, y, z| ((x + y + z) % 251) as u8);
        let larger = table([32; 3], scale, offset, |_, _, _| 7);
        let size = [120, 68];
        let is = |pass: &ScreenPass, wanted: &ScreenPass| Arc::ptr_eq(pass.stage(), wanted.stage());
        let per_table = (16usize * 16 * 16).div_ceil(12);

        let (pass, rows) = source.curve(size, &settings, &[]);
        assert!(is(pass, &source.plain));
        assert_eq!(rows, [size_row(size), [0.25, 4.0, 1.0 / 64.0, 0.0]]);

        let (pass, rows) = source.curve(size, &settings, &[(&small, 1.0)]);
        assert!(is(pass, &source.tables));
        assert_eq!(rows.len(), source.tables.rows());
        assert_eq!(rows[1], [0.25, 4.0, 1.0 / 64.0, 1.0]);
        assert_eq!(rows[2], [16.0, 16.0, 16.0, TABLE_HEADER as f32]);
        assert_eq!(rows[3], [15.0 / 16.0, 15.0 / 16.0, 15.0 / 16.0, 1.0]);
        assert_eq!(rows[4], [0.5 / 16.0, 0.5 / 16.0, 0.5 / 16.0, 0.0]);
        let packed = packed_alpha([16; 3], &small.alpha).expect("the table packs");
        assert_eq!(rows[TABLE_HEADER..TABLE_HEADER + per_table], packed[..]);

        let (pass, rows) = source.curve(size, &settings, &[(&small, 0.25), (&other, 0.75)]);
        assert!(is(pass, &source.tables));
        assert_eq!(rows[1][3], 2.0);
        assert_eq!(rows[5], [16.0, 16.0, 16.0, (TABLE_HEADER + per_table) as f32]);
        assert_eq!(rows[6][3], 0.75);

        let (pass, rows) = source.curve(size, &settings, &[(&large, 1.0)]);
        assert!(is(pass, &source.large));
        assert_eq!(rows.len(), UNIFORM_ROWS);
        assert_eq!(rows[2], [32.0, 32.0, 32.0, TABLE_HEADER as f32]);

        let per_large = (32usize * 32 * 32).div_ceil(12);
        let (pass, rows) = source.curve(size, &settings, &[(&large, 0.5), (&larger, 0.25)]);
        assert!(is(pass, &source.storage), "two 32³ tables are past a uniform block");
        assert!(pass.is_storage() && TABLE_HEADER + 2 * per_large > UNIFORM_ROWS);
        assert_eq!(rows.len(), TABLE_HEADER + 2 * per_large, "as many rows as the tables take");
        assert_eq!(rows[1][3], 2.0);
        assert_eq!(rows[2], [32.0, 32.0, 32.0, TABLE_HEADER as f32]);
        assert_eq!(rows[3][3], 0.5);
        assert_eq!(rows[5], [32.0, 32.0, 32.0, (TABLE_HEADER + per_large) as f32]);
        assert_eq!(rows[6][3], 0.25);
        let [first, second] = [&large, &larger].map(|table| packed_alpha([32; 3], &table.alpha).expect("the table packs"));
        assert_eq!(rows[TABLE_HEADER..TABLE_HEADER + per_large], first[..]);
        assert_eq!(rows[TABLE_HEADER + per_large..], second[..]);
        let drawn = pass.draw(StageId::BloomThreshold, &[HALF], SMALL_SCRATCH, &rows);
        let StageKind::FullScreen(drawn) = &drawn.kind else { panic!("a pass") };
        assert!(matches!(drawn.shader, crate::render::render_stages::FullScreenShader::ByHdr {
            rgba,
            packed,
            binding: crate::render::render_stages::FullScreenBinding::Storage,
        } if rgba == pass.stage().id() && packed == rgba));

        let broken = Arc::new(GradingTable {
            size: [16; 3],
            texture: small.texture.clone(),
            scale,
            offset,
            alpha: small.alpha[..100].into(),
        });
        let (pass, rows) = source.curve(size, &settings, &[(&broken, 1.0)]);
        assert!(is(pass, &source.plain), "fewer texels than its size says");
        assert_eq!(rows[1][3], 1.0, "the count stays the camera's");

        let fresh = Halo4Source::new();
        for _ in 0..3 {
            let _ = fresh.curve(size, &settings, &[(&small, 1.0)]);
            let _ = fresh.curve(size, &settings, &[(&small, 0.5), (&other, 0.5)]);
        }
        assert_eq!(fresh.packed.lock().unwrap_or_else(PoisonError::into_inner).len(), 2, "a table is packed once");
        let [first, again] = [fresh.packed(&small), fresh.packed(&small)].map(|rows| rows.expect("packed"));
        assert!(Arc::ptr_eq(&first, &again));
    }

    /// The picture's load asks for every shader of the chain
    /// (`PictureEnd::load`), so a camera that takes a table on, or a larger
    /// one, finds its curve made: every stage of every table set names a
    /// shader of that list.
    #[test]
    fn every_curve_a_frame_can_take_is_in_the_chains_list() {
        use crate::render::render_frame_slots::Halo4Slot;
        use crate::render::render_stages::FullScreenShader;
        let chain = BloomChain::new(rules(GameId::Halo4));
        let listed = chain.shaders();
        let (scale, offset) = ([15.0 / 16.0; 3], [0.5 / 16.0; 3]);
        let small = table([16; 3], scale, offset, |_, _, _| 9);
        let other = table([16; 3], scale, offset, |_, _, _| 200);
        let large = table([32; 3], scale, offset, |_, _, _| 30);
        let grading = |table: &Arc<GradingTable>| Grading::Table { table: Arc::clone(table), weight: 0.5 };
        let mut curves: Vec<Arc<ShaderStage>> = Vec::new();
        let larger = table([32; 3], scale, offset, |_, _, _| 60);
        let tables = [(None, None), (Some(&small), None), (Some(&small), Some(&other)), (Some(&large), None), (Some(&large), Some(&larger))];
        for (first, second) in tables {
            let [first, second] = [first, second].map(|table| table.map(grading));
            let mut stages = StageList::<Halo4Game>::new();
            let view = BloomView { size: [800, 600], shafts: true, blend: second.as_ref() };
            chain.stages(view, &BloomSettings::OBJECT_PREVIEW, first.as_ref(), Halo4Slot::Bloom, &mut stages);
            for stage in stages.finish() {
                let StageKind::FullScreen(draw) = &stage.kind else { panic!("{:?}: a pass", stage.id) };
                let shader = match &draw.shader {
                    FullScreenShader::Pass(shader) => Arc::clone(shader),
                    FullScreenShader::ByHdr { rgba, packed, .. } if rgba == packed => {
                        let named = listed.iter().find(|listed| listed.id() == *rgba);
                        Arc::clone(*named.unwrap_or_else(|| panic!("{:?} names a shader the load does not ask for", stage.id)))
                    }
                    FullScreenShader::ByHdr { .. } | FullScreenShader::One(_) => panic!("{:?}: a pass of the chain", stage.id),
                };
                assert!(listed.iter().any(|listed| Arc::ptr_eq(*listed, &shader)), "{:?} names a shader the load does not ask for", stage.id);
                if stage.id == StageId::BloomThreshold {
                    curves.push(shader);
                }
            }
        }
        curves.dedup_by(|a, b| Arc::ptr_eq(a, b));
        assert_eq!(curves.len(), 4, "the plain curve, the one for the games' tables, the large one and the storage one");
    }

    /// A texture with `value(x, y)` as its four channels.
    fn filled_rgba(gpu: &Gpu, size: [u32; 2], value: impl Fn(u32, u32) -> [f32; 4]) -> wgpu::Texture {
        let [width, height] = size;
        let texture = texture(gpu, size);
        let texels = (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
        let bytes: Vec<u8> = texels.flat_map(|(x, y)| value(x, y)).flat_map(f32::to_le_bytes).collect();
        gpu.queue.write_texture(
            texture.as_image_copy(),
            &bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 16), rows_per_image: None },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        texture
    }

    /// The packed light has no alpha, so the self illumination is a ramp on the
    /// color (`downsample_block_bloom_2x2`, 159/8): nothing below a luma of 1.8
    /// after the light is clamped to 1 and taken eight times, all from 1.9 on.
    /// The light's own alpha changes nothing, and without a table the curve
    /// writes an intensity of 0.
    #[test]
    fn the_halo4_curve_ramps_on_the_light_and_drops_its_alpha() {
        let Some(gpu) = crate::harness::device::gpu_for("the_halo4_curve_ramps_on_the_light_and_drops_its_alpha") else { return };
        let source = Halo4Source::new();
        let settings = CURVE_SETTINGS;
        // Gray lights at the foot of the ramp, inside it, at its top and past
        // it, by their luma and the ramp they reach.
        let gray: [(f32, f32); 6] = [(1.75, 0.0), (1.8, 0.0), (1.85, 0.5), (1.9, 1.0), (2.0, 1.0), (12.0, 1.0)];
        let colored = [67.0 / 256.0, 47.0 / 256.0, 101.0 / 256.0];
        let lights: Vec<[f32; 3]> = gray.iter().map(|&(luma, _)| [luma / 8.0; 3]).chain([colored]).collect();
        let size = [lights.len() as u32, 2];
        let input = filled_rgba(gpu, size, |x, y| {
            let [r, g, b] = lights[x as usize];
            [r, g, b, if y == 0 { 0.0 } else { 1.0 }]
        });
        let (pass, rows) = source.curve(size, &settings, &[]);
        let out = run(gpu, pass, &[&input], &rows, size);
        let mut expected: Vec<[f32; 4]> = gray
            .iter()
            .map(|&(luma, ramp)| {
                let c = luma.min(8.0);
                let v = c * (settings.inherent + settings.self_illum * ramp / 32.0);
                [v, v, v, 0.0]
            })
            .collect();
        let c = colored.map(|channel| channel * 8.0);
        let luma = c[0] * 0.3086 + c[1] * 0.6094 + c[2] * 0.0820;
        let k = settings.inherent + settings.self_illum * ((luma - 1.8) * 10.0).clamp(0.0, 1.0) / 32.0;
        expected.push([c[0] * k, c[1] * k, c[2] * k, 0.0]);
        for (at, got) in out.iter().enumerate() {
            let want = expected[at % lights.len()];
            assert!(got.iter().zip(want).all(|(got, want)| (got - want).abs() < 1e-4), "light {}, alpha row {}: {got:?} against {want:?}", at % lights.len(), at / lights.len());
        }
    }

    /// The graded curve's intensity is the alpha of the color grading tables at
    /// the light (`apply_color_grading(..).a`): one table counts whole, two are
    /// weighed and the sum is taken times the weights' sum (a `lerp` from the
    /// light's alpha, which the packed light does not have). A second table of
    /// no weight is left out.
    #[test]
    fn the_halo4_curve_takes_the_alpha_of_its_tables() {
        let Some(gpu) = crate::harness::device::gpu_for("the_halo4_curve_takes_the_alpha_of_its_tables") else { return };
        let source = Halo4Source::new();
        let settings = CURVE_SETTINGS;
        // A ramp along red read at 3/8 and 1/2 for the two lights, and one
        // along blue read at 3/4.
        let first = table([16; 3], [1.0 / 32.0, 0.0, 0.0], [7.0 / 16.0, 0.0, 0.0], |x, _, _| if x >= 8 { 255 } else { 0 });
        let second = table([16; 3], [0.0; 3], [0.0, 0.0, 33.0 / 64.0], |_, _, z| if z >= 8 { 255 } else { 0 });
        let none = table([16; 3], [15.0 / 16.0; 3], [0.5 / 16.0; 3], |_, _, _| 0);
        let full = table([16; 3], [15.0 / 16.0; 3], [0.5 / 16.0; 3], |_, _, _| 255);
        let lights = [1.75f32, 2.0];
        let size = [2, 1];
        let input = filled_rgba(gpu, size, |x, _| [lights[x as usize] / 8.0, lights[x as usize] / 8.0, lights[x as usize] / 8.0, 1.0]);
        let along_red = [3.0 / 8.0, 1.0 / 2.0];
        let along_blue = 3.0 / 4.0;
        type Weighted<'a> = &'a [(&'a Arc<GradingTable>, f32)];
        let cases: [(Weighted<'_>, [f32; 2]); 8] = [
            (&[(&none, 1.0)], [0.0; 2]),
            (&[(&full, 1.0)], [1.0; 2]),
            (&[(&first, 0.3)], along_red),
            (&[(&second, 0.125)], [along_blue; 2]),
            (&[(&first, 0.25), (&second, 0.5)], along_red.map(|red| (0.25 * red + 0.5 * along_blue) * 0.75)),
            (&[(&first, 0.75), (&second, 0.25)], along_red.map(|red| 0.75 * red + 0.25 * along_blue)),
            (&[(&first, 0.5), (&second, 0.0)], along_red.map(|red| 0.5 * red * 0.5)),
            (&[(&first, 0.0), (&second, 0.0)], [0.0; 2]),
        ];
        for (tables, intensity) in cases {
            let (pass, rows) = source.curve(size, &settings, tables);
            assert!(Arc::ptr_eq(pass.stage(), source.tables.stage()));
            let out = run(gpu, pass, &[&input], &rows, size);
            for (at, got) in out.iter().enumerate() {
                let ramp = if lights[at] >= 1.9 { 1.0 / 32.0 } else { 0.0 };
                let k = settings.point * intensity[at] + settings.self_illum * ramp + settings.inherent;
                let c = lights[at];
                let want = [c * k, c * k, c * k, intensity[at]];
                let weights: Vec<f32> = tables.iter().map(|(_, weight)| *weight).collect();
                assert!(got.iter().zip(want).all(|(got, want)| (got - want).abs() < 1e-5), "weights {weights:?}, light {c}: {got:?} against {want:?}");
            }
        }
    }

    /// Two 32³ tables in one fade take more rows than a uniform block holds;
    /// the curve reads them from a storage buffer and weighs them as two of the
    /// usual size (`apply_color_grading`: the sum of the weighed alphas, times
    /// the weights' sum). Each light stands on the center of a texel of both;
    /// the second table's z runs the other way.
    #[test]
    fn the_halo4_curve_reads_two_32_cubed_tables_from_storage() {
        const POINTS: [[u32; 3]; 8] = [[31, 31, 31], [31, 31, 0], [2, 5, 20], [1, 4, 11], [0, 0, 0], [5, 2, 20], [0, 0, 31], [9, 3, 6]];
        const FIRST: [u8; 8] = [255, 0, 255, 255, 255, 0, 0, 0];
        const SECOND: [u8; 8] = [0, 255, 0, 255, 255, 255, 0, 0];
        let Some(gpu) = crate::harness::device::gpu_for("the_halo4_curve_reads_two_32_cubed_tables_from_storage") else { return };
        let source = Halo4Source::new();
        let settings = CURVE_SETTINGS;
        // A light of `i / 32` is `i / 4` after the curve takes it eight times,
        // and `i / 32 + 1 / 64` in the table: the center of texel `i`.
        let volume = |samples: [u8; 8], reversed: bool| {
            let (z_scale, z_offset) = if reversed { (-1.0 / 8.0, 63.0 / 64.0) } else { (1.0 / 8.0, 1.0 / 64.0) };
            table([32; 3], [1.0 / 8.0, 1.0 / 8.0, z_scale], [1.0 / 64.0, 1.0 / 64.0, z_offset], |x, y, z| {
                let z = if reversed { 31 - z } else { z };
                POINTS.iter().position(|point| *point == [x, y, z]).map_or(0, |at| samples[at])
            })
        };
        let (first, second) = (volume(FIRST, false), volume(SECOND, true));
        let size = [POINTS.len() as u32, 1];
        let input = filled_rgba(gpu, size, |x, _| {
            let [r, g, b] = POINTS[x as usize].map(|i| i as f32 / 32.0);
            [r, g, b, 1.0]
        });
        let (pass, rows) = source.curve(size, &settings, &[(&first, 0.25), (&second, 0.5)]);
        assert!(Arc::ptr_eq(pass.stage(), source.storage.stage()));
        let out = run(gpu, pass, &[&input], &rows, size);
        for (at, got) in out.iter().enumerate() {
            let [a, b] = [FIRST[at], SECOND[at]].map(|alpha| f32::from(alpha) / 255.0);
            let want = (0.25 * a + 0.5 * b) * 0.75;
            assert!((got[3] - want).abs() < 1e-5, "point {:?}: {} against {want}", POINTS[at], got[3]);
        }
    }
}
