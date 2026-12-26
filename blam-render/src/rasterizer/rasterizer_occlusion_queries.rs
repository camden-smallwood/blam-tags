//! How much of a lens flare the world leaves uncovered: the depth samples of a
//! square at its place, counted on the GPU before the flares draw.
//!
//! The games draw the square under an occlusion query, tested against the
//! finished depth, and show the flare by the samples that passed over the
//! samples a wholly visible square has (Halo CE `0x862CB0`, Halo 2 `0x92DCD0`,
//! Halo 3 `0x140836330`, ODST `0x1408C3900`, Reach `0x140B93860`). That second
//! number is worked out from the square's size and never cut at the edge of the
//! screen, so what lies off the screen counts as hidden.
//!
//! A flare's vertex stage needs the share before it can place a quad, whose
//! size may hang on it, and a wgpu query is read on the CPU frames later. So
//! [`FlareCounter`] counts with atomics, one fragment for each covered pixel,
//! and writes the share of every patch into a texel of
//! [`TargetId::FlareCounts`]. Halo 3 and later show the count of the frame
//! before; here it is this frame's, and a picture at rest is the same.
//!
//! Halo CE and Halo 2 let the shown share follow the counted one over some
//! frames (`FlarePace`). What a view showed last stands in a texture of the
//! view's own.
//!
//! Halo 2 also asks on the CPU whether a sun's flare shows at all, by the
//! share of a frame before. `FlareWatch` brings that share back without
//! waiting for it.
//!
//! [`count_patch`] is the count on the CPU, and [`flare_taps_wgsl`] the
//! estimate for a device that cannot count.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use blam_sim::effects::effect_world::PartKey;
use blam_sim::render::render_view::View;
use blam_tags::math::floating_point_tools::half_to_f32;

use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_errors::{CreateError, create};
use crate::rasterizer::rasterizer_readback::ReadbackRing;
use crate::rasterizer::rasterizer_textures::GpuTexture;
use crate::render::render_frame_graph::GraphCaps;
use crate::render::render_frame_ids::TargetId;
use crate::render::render_lens_flares_halo4::{TRANSITION_ROWS, TRANSITION_WIDTH, TRANSITIONS};
use crate::render::render_stages::{FrameHook, HookContext, TargetDesc, TargetRef};
use crate::render::render_world::WorldId;

/// Texels in a row of [`TargetId::FlareCounts`]. More patches take more rows.
pub(crate) const SHARES_PER_ROW: u32 = 2048;

/// A share is 0 to 1, and a half keeps each of the 256 steps that Halo CE and
/// Halo 2 show apart.
const SHARE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;

/// The target that holds the shares of `patches` patches: patch `i` in column
/// `i % 2048` of row `i / 2048`.
pub(crate) fn shares_target(patches: usize) -> TargetDesc {
    let rows = (patches as u32).div_ceil(SHARES_PER_ROW).max(1);
    TargetDesc::sized(TargetId::FlareCounts, SHARE_FORMAT, [SHARES_PER_ROW, rows])
}

// ---------------------------------------------------------------------------
// A patch and its count on the CPU

/// The square whose samples are counted: four clip positions of a view, in
/// order around it, the first two of them one side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlarePatch {
    pub corners: [[f32; 4]; 4],
    /// Added to its depth in the buffer, where more is nearer.
    pub bias: f32,
}

impl FlarePatch {
    /// Each corner projected on its own, with the planes of `view`.
    pub fn from_world(view: &View, corners: [[f32; 3]; 4]) -> Self {
        Self { corners: corners.map(|corner| view.clip(corner)), bias: 0.0 }
    }

    /// Moved to the far plane, where only what nothing was drawn over passes.
    pub(crate) fn on_far_plane(mut self) -> Self {
        for corner in &mut self.corners {
            corner[2] = 0.0;
        }
        self
    }

    /// The upright rectangle of whole pixels around it, at least a pixel to
    /// each side of its middle, at the depth of its first corner; unchanged
    /// behind the eye.
    pub(crate) fn on_whole_pixels(self, size: [u32; 2]) -> Self {
        let Some(corners) = self.on_screen(size) else { return self };
        let [x, y] = [0, 1].map(|axis| {
            let low = corners.iter().map(|corner| corner[axis]).fold(f32::INFINITY, f32::min);
            let high = corners.iter().map(|corner| corner[axis]).fold(f32::NEG_INFINITY, f32::max);
            let (middle, half) = ((low + high) * 0.5, ((high - low) * 0.5).max(1.0));
            let side = size[axis].max(1) as f32;
            [(middle - half).floor(), (middle + half).floor()].map(|pixel| pixel / side * 2.0 - 1.0)
        });
        let [_, _, z, w] = self.corners[0];
        let at = |x: f32, y: f32| [x * w, y * w, z, w];
        Self { corners: [at(x[0], y[0]), at(x[0], y[1]), at(x[1], y[1]), at(x[1], y[0])], bias: self.bias }
    }

    /// Half its sides in pixels, across and along, however it is turned; none
    /// behind the eye.
    pub(crate) fn half_sides(&self, size: [u32; 2]) -> Option<[f32; 2]> {
        let [first, second, _, last] = self.on_screen(size)?;
        let half = |to: [f32; 3]| 0.5 * (to[0] - first[0]).hypot(to[1] - first[1]);
        Some([half(last), half(second)])
    }

    pub(crate) fn area(&self, size: [u32; 2]) -> f32 {
        let Some([first, second, third, last]) = self.on_screen(size) else { return 0.0 };
        let triangle = |b: [f32; 3], c: [f32; 3]| {
            (b[0] - first[0]) * (c[1] - first[1]) - (b[1] - first[1]) * (c[0] - first[0])
        };
        0.5 * (triangle(second, third).abs() + triangle(third, last).abs())
    }

    /// Its corners in the target, in pixels from the first row, which is the
    /// picture's lowest (every shader turns y at the end), and the depth the
    /// buffer would hold.
    fn on_screen(&self, size: [u32; 2]) -> Option<[[f32; 3]; 4]> {
        if self.corners.iter().any(|corner| corner[3] <= 1e-6 || corner.iter().any(|value| !value.is_finite())) {
            return None;
        }
        let side = size.map(|side| side as f32);
        Some(self.corners.map(|[x, y, z, w]| [(x / w + 1.0) * 0.5 * side[0], (y / w + 1.0) * 0.5 * side[1], z / w + self.bias]))
    }

    /// The 16 numbers the stages read.
    fn floats(&self) -> impl Iterator<Item = f32> + '_ {
        let bias = self.bias;
        self.corners.iter().flat_map(move |&[x, y, z, w]| [x, y, z + bias * w, w])
    }
}

/// What the samples of a patch found.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FlareCounts {
    /// Samples on screen that nothing nearer covers.
    pub passed: u32,
    /// Its whole size in pixels, on screen and off.
    pub area: f32,
}

impl FlareCounts {
    /// The part of the whole patch that is seen.
    pub fn share(self) -> f32 {
        shown_share(self.passed as f32, self.area, 1.0, 0.0)
    }
}

/// What `passed` samples of a patch show of a flare that shows whole at
/// `expected`. One sample that passed counts as `fewest`, as does a smaller
/// `expected`; a share of `least` or under shows nothing.
pub(crate) fn shown_share(passed: f32, expected: f32, fewest: f32, least: f32) -> f32 {
    if passed <= 0.0 {
        return 0.0;
    }
    let share = (passed.max(fewest) / expected.max(fewest)).clamp(0.0, 1.0);
    if share <= least { 0.0 } else { share }
}

/// The depth at `p` when it lies inside triangle `t`; none outside, or for a
/// triangle of no area.
fn in_triangle(t: [[f32; 3]; 3], p: [f32; 2]) -> Option<f32> {
    let edge = |a: [f32; 3], b: [f32; 3]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let area = (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[1][1] - t[0][1]) * (t[2][0] - t[0][0]);
    if area.abs() < 1e-12 {
        return None;
    }
    let weights = [edge(t[1], t[2]) / area, edge(t[2], t[0]) / area, edge(t[0], t[1]) / area];
    weights.iter().all(|weight| *weight >= 0.0).then(|| weights[0] * t[0][2] + weights[1] * t[1][2] + weights[2] * t[2][2])
}

/// The count on the CPU: each pixel center of a `size` target inside the
/// patch, its depth within 0 to 1, passes when it is at least as near as the
/// scene (`depth_at`, reversed). Pixels off the screen are part of the patch
/// and never pass; nor does any of a patch that reaches behind the eye, which
/// the GPU would cut. A center exactly on an edge is the rasterizer's to
/// settle, not this function's.
pub fn count_patch(depth_at: impl Fn([i32; 2]) -> f32, size: [u32; 2], patch: &FlarePatch) -> FlareCounts {
    let Some(corners) = patch.on_screen(size) else { return FlareCounts::default() };
    let range = |axis: usize| {
        let side = size[axis] as f32;
        let low = corners.iter().map(|corner| corner[axis]).fold(f32::INFINITY, f32::min).floor().clamp(0.0, side);
        let high = corners.iter().map(|corner| corner[axis]).fold(f32::NEG_INFINITY, f32::max).ceil().clamp(0.0, side);
        low as u32..high as u32
    };
    let [first, second, third, last] = corners;
    let mut passed = 0;
    for y in range(1) {
        for x in range(0) {
            let center = [x as f32 + 0.5, y as f32 + 0.5];
            let depth = in_triangle([first, second, third], center).or_else(|| in_triangle([first, third, last], center));
            if depth.is_some_and(|depth| (0.0..=1.0).contains(&depth) && depth >= depth_at([x as i32, y as i32])) {
                passed += 1;
            }
        }
    }
    FlareCounts { passed, area: patch.area(size) }
}

// ---------------------------------------------------------------------------
// What is counted

/// How the share a view shows follows the counted one: the part of the way it
/// goes up and down in a frame of the game, in whole steps of 1/255.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FlarePace {
    pub rise: f32,
    pub fall: f32,
    /// A share of 0 is shown at once.
    pub out_at_once: bool,
}

/// One patch to count in one view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FlareQuery {
    /// The flare, and which of its patches: what a shown share is kept by.
    pub key: (PartKey, u8),
    pub patch: FlarePatch,
    /// Samples that show all of the flare.
    pub expected: f32,
    /// What a smaller count is taken as ([`shown_share`]).
    pub fewest: f32,
    pub least: f32,
    /// `None`: the share is shown as it is counted.
    pub pace: Option<FlarePace>,
}

/// What a view's frames counted of a flare last, once it has come back.
#[derive(Debug, Default)]
pub(crate) struct FlareAnswer(AtomicU8);

impl FlareAnswer {
    const HIDDEN: u8 = 1;
    const SEEN: u8 = 2;

    /// `share`: the one its patch shows.
    pub(crate) fn give(&self, share: f32) {
        self.0.store(if share > 0.0 { Self::SEEN } else { Self::HIDDEN }, Ordering::Release);
    }

    /// `None`: nothing has come back yet.
    pub(crate) fn seen(&self) -> Option<bool> {
        match self.0.load(Ordering::Acquire) {
            Self::HIDDEN => Some(false),
            Self::SEEN => Some(true),
            _ => None,
        }
    }

    /// The same answer, apart from this one.
    pub(crate) fn held(&self) -> Self {
        Self(AtomicU8::new(self.0.load(Ordering::Acquire)))
    }
}

/// A patch whose shown share the CPU asks back.
#[derive(Debug, Clone)]
pub(crate) struct FlareWatch {
    pub patch: u32,
    pub answer: Arc<FlareAnswer>,
    /// The frame was made with an answer.
    pub known: bool,
}

/// Bytes of a query as the stages read it: 16 floats of corners, 4 of the
/// count's rule, 4 of the pace and 4 for a reflection's transition.
const QUERY_FLOATS: usize = 28;

/// One reflection's opacity, evaluated from an already counted patch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FlareCurveRead {
    pub patch: u32,
    pub function: u8,
    pub steps: u32,
}

impl FlareCurveRead {
    fn floats(self) -> [f32; QUERY_FLOATS] {
        let mut out = [0.0; QUERY_FLOATS];
        out[24..27].copy_from_slice(&[self.patch as f32, f32::from(self.function), self.steps as f32]);
        out
    }
}

impl FlareQuery {
    /// `kept`: where the frame before left its share. `steps`: frames of the
    /// game since then; none takes the counted share as it is.
    fn floats(&self, kept: Option<u32>, steps: Option<u32>) -> [f32; QUERY_FLOATS] {
        let mut out = [0.0; QUERY_FLOATS];
        for (to, from) in out.iter_mut().zip(self.patch.floats()) {
            *to = from;
        }
        out[16..20].copy_from_slice(&[self.expected, self.fewest, self.least, kept.map_or(-1.0, |texel| texel as f32)]);
        out[20..24].copy_from_slice(&match (self.pace, steps) {
            (Some(pace), Some(steps)) => [pace.rise, pace.fall, f32::from(u8::from(pace.out_at_once)), steps as f32],
            (Some(_), None) | (None, Some(_) | None) => [1.0, 1.0, 1.0, -1.0],
        });
        out[24] = -1.0;
        out
    }
}

// ---------------------------------------------------------------------------
// The stages

/// The queries; `corners`, `rule`, `pace`, and `curve` at 0, 64, 80, and 96
/// bytes, stride 112.
const QUERIES_WGSL: &str = r"
struct Query {
    corners: array<vec4<f32>, 4>,
    // Samples expected, fewest, least share, texel of the share shown last.
    rule: vec4<f32>,
    // Rise, fall, whether 0 shows at once, frames gone by (-1: no pace).
    pace: vec4<f32>,
    // Source count (-1: count this patch), transition function, applications.
    curve: vec4<f32>,
};
@group(0) @binding(0) var<storage, read> queries: array<Query>;
";

/// A quad for each patch. Each pixel it covers that nothing nearer hides is
/// one more for its patch. The test is made here: behind a hardware test that
/// runs after the stage, hidden pixels would count too.
const COUNT_WGSL: &str = r"
@group(0) @binding(1) var<storage, read_write> passed: array<atomic<u32>>;
@group(0) @binding(2) var scene_depth: texture_depth_2d;

struct Counted {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) patch_index: u32,
};

@vertex
fn vs_count(@builtin(vertex_index) vertex: u32, @builtin(instance_index) index: u32) -> Counted {
    var order = array<u32, 6>(0u, 1u, 2u, 0u, 2u, 3u);
    let corner = queries[index].corners[order[vertex]];
    var out: Counted;
    out.position = vec4<f32>(corner.x, -corner.y, corner.z, corner.w);
    out.patch_index = index;
    return out;
}

@fragment
fn fs_count(at: Counted) {
    if (at.position.z >= textureLoad(scene_depth, vec2<i32>(floor(at.position.xy)), 0)) {
        atomicAdd(&passed[at.patch_index], 1u);
    }
}
";

/// `passed_samples` over the counted numbers.
const COUNTED_WGSL: &str = r"
@group(0) @binding(1) var<storage, read> passed: array<u32>;

fn passed_samples(index: u32) -> f32 {
    return f32(passed[index]);
}
";

/// The same estimated, where nothing can be counted.
fn tapped_wgsl(side: u32) -> String {
    let taps = flare_taps_wgsl("scene_depth", side);
    format!(
        r"
@group(0) @binding(2) var scene_depth: texture_depth_2d;
{taps}
fn passed_samples(index: u32) -> f32 {{
    return flare_samples_passed(queries[index].corners);
}}

@fragment
fn fs_taps(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {{
    let index = u32(position.y) * {SHARES_PER_ROW}u + u32(position.x);
    if (index >= arrayLength(&queries) || queries[index].curve.x >= 0.0) {{
        return vec4<f32>(0.0);
    }}
    return vec4<f32>(passed_samples(index), 0.0, 0.0, 1.0);
}}
"
    )
}

const TAPS_RESULT_WGSL: &str = r"
@group(0) @binding(2) var sampled: texture_2d<f32>;

fn passed_samples(index: u32) -> f32 {
    let size = textureDimensions(sampled);
    return textureLoad(sampled, vec2<u32>(index % size.x, index / size.x), 0).x;
}
";

const FULL_TRIANGLE_WGSL: &str = r"
@vertex
fn vs_write(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
}
";

/// Taps along each side of a patch that is not counted.
const TAPS: u32 = 16;

/// The share of each query into its texel: [`shown_share`], then the way to it
/// from the share shown last (Halo CE `0x62BF70`, Halo 2 `0xAA2760`).
fn write_wgsl() -> String {
    format!(
        r"
@group(0) @binding(3) var last_shown: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> transitions: array<f32>;

const ROW: u32 = {SHARES_PER_ROW}u;

fn query_at(position: vec4<f32>) -> u32 {{
    return u32(position.y) * ROW + u32(position.x);
}}

fn counted_share(index: u32) -> f32 {{
    let rule = queries[index].rule;
    let seen = passed_samples(index);
    if (seen <= 0.0) {{
        return 0.0;
    }}
    let share = clamp(max(seen, rule.y) / max(rule.x, rule.y), 0.0, 1.0);
    return select(share, 0.0, share <= rule.z);
}}

fn reflected_share(index: u32) -> f32 {{
    let curve = queries[index].curve;
    if (curve.x < 0.0) {{
        return counted_share(index);
    }}
    var share = counted_share(u32(curve.x));
    if (share <= 0.0 || share >= 1.0 || curve.y == 0.0) {{
        return share;
    }}
    let start = (min(u32(curve.y), {TRANSITION_ROWS}u) - 1u) * {TRANSITION_WIDTH}u;
    for (var step = 0u; step < u32(curve.z); step++) {{
        let scaled = share * 1023.0;
        let offset = min(u32(scaled + 0.4), 1023u);
        let next = min(offset + 1u, 1023u);
        share = clamp(mix(transitions[start + offset], transitions[start + next], fract(scaled)), 0.0, 1.0);
    }}
    return select(share, 0.0, share <= 0.0001);
}}

fn paced_share(index: u32) -> f32 {{
    let share = counted_share(index);
    let pace = queries[index].pace;
    if (pace.w < 0.0) {{
        return share;
    }}
    let goal = floor(share * 255.0);
    var shown = 0.0;
    let texel = queries[index].rule.w;
    if (texel >= 0.0) {{
        let at = u32(texel);
        shown = round(textureLoad(last_shown, vec2<u32>(at % ROW, at / ROW), 0).x * 255.0);
    }}
    for (var gone = 0u; gone < u32(pace.w); gone++) {{
        if (goal == 0.0 && pace.z > 0.5) {{
            shown = 0.0;
            break;
        }}
        shown += floor((goal - shown) * select(pace.y, pace.x, goal > shown));
    }}
    // Halo 2 shows no less than 1 of a flare any sample of which passed.
    if (share > 0.0 && pace.z < 0.5) {{
        shown = max(shown, 1.0);
    }}
    return shown / 255.0;
}}

@fragment
fn fs_share(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {{
    let index = query_at(position);
    if (index >= arrayLength(&queries)) {{
        return vec4<f32>(0.0);
    }}
    return vec4<f32>(reflected_share(index), 0.0, 0.0, 1.0);
}}

struct Shown {{
    @location(0) share: vec4<f32>,
    // The same for the next frame.
    @location(1) kept: vec4<f32>,
}};

@fragment
fn fs_paced(@builtin(position) position: vec4<f32>) -> Shown {{
    let index = query_at(position);
    if (index >= arrayLength(&queries)) {{
        return Shown(vec4<f32>(0.0), vec4<f32>(0.0));
    }}
    let share = vec4<f32>(paced_share(index), 0.0, 0.0, 1.0);
    return Shown(share, share);
}}
"
    )
}

/// `flare_samples_passed(corners)`: how many samples of the patch pass, by
/// `side` x `side` taps spread evenly over it, against the depth texture
/// `name` that the text declares. The rule is the count's: a tap off the
/// screen is hidden, and a tap passes that is at least as near as the scene.
pub fn flare_taps_wgsl(name: &str, side: u32) -> String {
    format!(
        r"
fn flare_samples_passed(patch_corners: array<vec4<f32>, 4>) -> f32 {{
    let corners = patch_corners;
    let size = vec2<i32>(textureDimensions({name}));
    var at = array<vec3<f32>, 4>();
    for (var k = 0u; k < 4u; k++) {{
        let corner = corners[k];
        if (corner.w <= 0.000001) {{
            return 0.0;
        }}
        let point = corner.xyz / corner.w;
        at[k] = vec3<f32>((point.xy + vec2<f32>(1.0)) * 0.5 * vec2<f32>(size), point.z);
    }}
    let across = at[3] - at[0];
    let along = at[1] - at[0];
    var passed = 0u;
    for (var y = 0u; y < {side}u; y++) {{
        for (var x = 0u; x < {side}u; x++) {{
            let part = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5)) / {side}.0;
            let tap = at[0] + across * part.x + along * part.y;
            let texel = vec2<i32>(floor(tap.xy));
            if (all(texel >= vec2<i32>(0)) && all(texel < size) && tap.z >= 0.0 && tap.z <= 1.0) {{
                if (tap.z >= textureLoad({name}, texel, 0)) {{
                    passed++;
                }}
            }}
        }}
    }}
    return abs(across.x * along.y - across.y * along.x) * f32(passed) / f32({side}u * {side}u);
}}
"
    )
}

// ---------------------------------------------------------------------------
// The passes on a device

/// A pipeline and what it reads.
struct CountPass {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

/// How the samples of a device's patches are found.
struct Way {
    count: Count,
    write: CountPass,
    transitions: Option<wgpu::Buffer>,
}

enum Count {
    Atomic(CountPass),
    Taps(CountPass),
}

fn buffer_entry(binding: u32, visibility: wgpu::ShaderStages, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    let ty = wgpu::BufferBindingType::Storage { read_only };
    wgpu::BindGroupLayoutEntry { binding, visibility, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None }
}

fn texture_entry(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
        count: None,
    }
}

/// `text`'s entry points `entries` (vertex, fragment) over `bindings`, into
/// `colors` identical color targets or beside a depth target of `depth`.
fn make_pass(
    gpu: &Gpu,
    label: &str,
    text: &str,
    entries: [&str; 2],
    bindings: &[wgpu::BindGroupLayoutEntry],
    depth: Option<wgpu::TextureFormat>,
    colors: &[wgpu::TextureFormat],
) -> CountPass {
    let device = &gpu.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(text)) });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: bindings });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
    let targets: Vec<_> = colors.iter().map(|&format| Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })).collect();
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some(entries[0]),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: depth.map(|format| wgpu::DepthStencilState {
            format,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(entries[1]),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    });
    CountPass { layout, pipeline }
}

impl Way {
    /// For a depth target of `depth`; `paced`: some shares follow the last
    /// frame's.
    fn new(gpu: &Gpu, depth: wgpu::TextureFormat, paced: bool, taps: u32) -> Result<Self, CreateError> {
        match create(gpu, || Self::counting(gpu, depth, paced)) {
            Err(CreateError::Invalid(_)) => create(gpu, || Self::tapping(gpu, paced, taps)),
            made => made,
        }
    }

    fn counting(gpu: &Gpu, depth: wgpu::TextureFormat, paced: bool) -> Self {
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let text = [QUERIES_WGSL, COUNT_WGSL].concat();
        let bindings = [buffer_entry(0, wgpu::ShaderStages::VERTEX, true), buffer_entry(1, fragment, false), texture_entry(2, wgpu::TextureSampleType::Depth)];
        let count = make_pass(gpu, "flare count", &text, ["vs_count", "fs_count"], &bindings, Some(depth), &[]);
        let (write, transitions) = Self::writing(gpu, COUNTED_WGSL, buffer_entry(1, fragment, true), paced);
        Self { count: Count::Atomic(count), write, transitions }
    }

    fn tapping(gpu: &Gpu, paced: bool, taps: u32) -> Self {
        let text = [QUERIES_WGSL, FULL_TRIANGLE_WGSL, &tapped_wgsl(taps)].concat();
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let bindings = [buffer_entry(0, fragment, true), texture_entry(2, wgpu::TextureSampleType::Depth)];
        let count = make_pass(gpu, "flare taps", &text, ["vs_write", "fs_taps"], &bindings, None, &[wgpu::TextureFormat::R32Float]);
        let (write, transitions) = Self::writing(gpu, TAPS_RESULT_WGSL, texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }), paced);
        Self { count: Count::Taps(count), write, transitions }
    }

    /// `samples` declares `passed_samples`, which reads the binding `from`.
    fn writing(gpu: &Gpu, samples: &str, from: wgpu::BindGroupLayoutEntry, paced: bool) -> (CountPass, Option<wgpu::Buffer>) {
        let text = [QUERIES_WGSL, FULL_TRIANGLE_WGSL, samples, &write_wgsl()].concat();
        let mut bindings = vec![buffer_entry(0, wgpu::ShaderStages::FRAGMENT, true), from];
        if paced {
            bindings.push(texture_entry(3, wgpu::TextureSampleType::Float { filterable: false }));
        } else {
            bindings.push(buffer_entry(4, wgpu::ShaderStages::FRAGMENT, true));
        }
        let (entry, colors) = if paced { ("fs_paced", 2) } else { ("fs_share", 1) };
        let pass = make_pass(gpu, "flare shares", &text, ["vs_write", entry], &bindings, None, &[SHARE_FORMAT; 2][..colors]);
        let transitions = (!paced).then(|| gpu.buffer_with_contents("flare transitions", bytemuck::cast_slice(TRANSITIONS.as_slice()), wgpu::BufferUsages::STORAGE));
        (pass, transitions)
    }
}

type WayKey = (wgpu::TextureFormat, bool);

/// The ways of one device, by depth format and pace. One that failed for good
/// is not tried again.
#[derive(Default)]
struct Ways {
    device: Option<u64>,
    made: Vec<(WayKey, Result<Arc<Way>, String>)>,
}

// ---------------------------------------------------------------------------
// What a view keeps

/// Frames of the game a second: the pace is one step for each.
const FRAMES_A_SECOND: f64 = 60.0;

/// More frames than any share takes to arrive.
const MOST_STEPS: f64 = 64.0;

struct KeptShares {
    view: wgpu::TextureView,
    rows: u32,
}

/// The shares a view showed in its last frame, and the buffer its patches are
/// counted in.
#[derive(Default)]
struct FlareHistory {
    device: Option<u64>,
    /// World and clock of the last frame.
    moment: Option<(WorldId, f64)>,
    texels: HashMap<(PartKey, u8), u32>,
    shown: Option<KeptShares>,
    /// The texture of the frame before that, to be written next.
    spare: Option<KeptShares>,
    /// With its bytes.
    passed: Option<(wgpu::Buffer, u64)>,
    tapped: Option<KeptShares>,
    /// Shares on their way to the CPU, with the first watched patch.
    asked: Option<ReadbackRing<Arc<FlareAnswer>>>,
}

/// Shares that may be on their way to the CPU at once.
const ASKED_AT_ONCE: usize = 8;

impl FlareHistory {
    /// Hand out the shares that have come back.
    fn take_answers(&mut self, gpu: &Gpu) {
        if let Some(asked) = &mut self.asked {
            asked.collect(gpu, |answer, share| {
                if let Some(half) = share.first_chunk::<2>() {
                    answer.give(half_to_f32(u16::from_le_bytes(*half)));
                }
            });
        }
    }

    /// The game's frames between the last frame and `clock`. None where there
    /// is nothing to follow: the view's first frame, another world, or a clock
    /// that stands still, whose picture is the one all shares have arrived in.
    fn steps(&self, world: WorldId, clock: f64) -> Option<u32> {
        let (_, last) = self.moment.filter(|(kept, last)| *kept == world && clock > *last)?;
        Some(steps_between(last, clock))
    }
}

/// Frames of the game that begin after `last` and not after `clock`, however
/// often the view is drawn.
fn steps_between(last: f64, clock: f64) -> u32 {
    let frame = |at: f64| (at * FRAMES_A_SECOND).floor();
    (frame(clock) - frame(last)).clamp(0.0, MOST_STEPS) as u32
}

fn new_shares(gpu: &Gpu, rows: u32, format: wgpu::TextureFormat) -> KeptShares {
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("flare shares shown"),
        size: wgpu::Extent3d { width: SHARES_PER_ROW, height: rows, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    KeptShares { view: texture.create_view(&wgpu::TextureViewDescriptor::default()), rows }
}

// ---------------------------------------------------------------------------
// The hook

/// Counts the patches of one view and writes their shares into
/// [`TargetId::FlareCounts`], patch `i` into texel `i`. A clone shares the
/// pipelines, so that each view's stage has patches of its own.
#[derive(Clone, Default)]
pub struct FlareCounter {
    ways: Arc<Mutex<Ways>>,
    queries: Arc<[FlareQuery]>,
    reflected: Arc<[FlareCurveRead]>,
    watches: Arc<[FlareWatch]>,
    classic_taps: bool,
    paced: bool,
}

impl std::fmt::Debug for FlareCounter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlareCounter").field("queries", &self.queries.len()).finish_non_exhaustive()
    }
}

impl FlareCounter {
    /// This counter for `queries`.
    pub(crate) fn of(&self, queries: Vec<FlareQuery>) -> Self {
        Self { queries: queries.into(), ..self.clone() }
    }

    pub(crate) fn for_game(game: blam_tags::game::GameId) -> Self {
        let paced = blam_sim::game::game_rules::GameRules::of(Some(game)).flares.easing.is_some();
        Self { classic_taps: game == blam_tags::game::GameId::HaloCe, paced, ..Self::default() }
    }

    pub(crate) fn with_reflections(mut self, reflected: Vec<FlareCurveRead>) -> Self {
        self.reflected = reflected.into();
        self
    }

    pub(crate) fn watching(mut self, watches: Vec<FlareWatch>) -> Self {
        self.watches = watches.into();
        self
    }

    fn way(&self, gpu: &Gpu, depth: wgpu::TextureFormat, paced: bool) -> Result<Arc<Way>, String> {
        let mut ways = self.ways.lock().unwrap_or_else(PoisonError::into_inner);
        if ways.device != Some(gpu.id) {
            *ways = Ways { device: Some(gpu.id), made: Vec::new() };
        }
        let wanted = (depth, paced);
        if let Some((_, way)) = ways.made.iter().find(|(key, _)| *key == wanted) {
            return way.clone();
        }
        let taps = if self.classic_taps { 8 } else { TAPS };
        let way = match Way::new(gpu, depth, paced, taps) {
            Ok(way) => Ok(Arc::new(way)),
            // Asked again when there is memory.
            Err(error @ CreateError::OutOfMemory) => return Err(format!("lens flares are not counted: {error}")),
            Err(CreateError::Invalid(why)) => Err(format!("lens flares cannot be counted: {why}")),
        };
        ways.made.push((wanted, way.clone()));
        way
    }

    /// Records the count of the queries against `depth` and their shares into
    /// `out`. `steps`: the game's frames since the shares in `history`.
    fn encode(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        depth: &GpuTexture,
        out: &GpuTexture,
        history: &mut FlareHistory,
        steps: Option<u32>,
    ) -> Result<(), String> {
        let count = self.queries.len() as u32;
        let paced = self.queries.iter().any(|query| query.pace.is_some());
        if count == 0 {
            // The flares that need no test still bind the target.
            let _cleared = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("flare shares"),
                color_attachments: &[into(&out.view)],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            history.texels.clear();
            return Ok(());
        }
        let shares = self.queries.len() + self.reflected.len();
        if shares > (out.size[0] * out.size[1]) as usize {
            return Err(format!("{shares} flare shares do not fit into {} x {} texels", out.size[0], out.size[1]));
        }
        let way = self.way(gpu, depth.format, paced)?;

        let mut floats = Vec::with_capacity(shares * QUERY_FLOATS);
        for query in self.queries.iter() {
            floats.extend(query.floats(history.texels.get(&query.key).copied(), steps));
        }
        floats.extend(self.reflected.iter().flat_map(|query| query.floats()));
        let queries = gpu.buffer_with_contents("flare queries", bytemuck::cast_slice(&floats), wgpu::BufferUsages::STORAGE);
        let sampled = depth.texture.create_view(&wgpu::TextureViewDescriptor { label: Some("flare count depth"), aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() });

        let needed = u64::from(count.next_multiple_of(SHARES_PER_ROW)) * 4;
        let rows = out.size[1];
        create(gpu, || {
            if matches!(way.count, Count::Atomic(_)) && history.passed.as_ref().is_none_or(|(_, bytes)| *bytes < needed) {
                let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
                let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("flare counts"), size: needed, usage, mapped_at_creation: false });
                history.passed = Some((buffer, needed));
            }
            if matches!(way.count, Count::Taps(_)) && history.tapped.as_ref().is_none_or(|old| old.rows != rows) {
                history.tapped = Some(new_shares(gpu, rows, wgpu::TextureFormat::R32Float));
            }
            if paced && history.spare.as_ref().is_none_or(|spare| spare.rows != rows) {
                history.spare = Some(new_shares(gpu, rows, SHARE_FORMAT));
            }
            if paced && history.shown.is_none() {
                history.shown = Some(new_shares(gpu, 1, SHARE_FORMAT));
            }
        })
        .map_err(|error| {
            *history = FlareHistory::default();
            format!("lens flares are not counted: {error}")
        })?;

        let group = |pass: &CountPass, buffers: &[(u32, wgpu::Buffer)], views: &[(u32, &wgpu::TextureView)]| {
            let buffers = buffers.iter().map(|(binding, buffer)| wgpu::BindGroupEntry { binding: *binding, resource: buffer.as_entire_binding() });
            let views = views.iter().map(|(binding, view)| wgpu::BindGroupEntry { binding: *binding, resource: wgpu::BindingResource::TextureView(view) });
            let entries: Vec<_> = buffers.chain(views).collect();
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("flare count"), layout: &pass.layout, entries: &entries })
        };
        let mut buffers = vec![(0, queries)];
        let mut views: Vec<(u32, &wgpu::TextureView)> = Vec::new();
        match (&way.count, &history.passed, &history.tapped) {
            (Count::Atomic(count_pass), Some((passed, _)), _) => {
                encoder.clear_buffer(passed, 0, None);
                buffers.push((1, passed.clone()));
                let group = group(count_pass, &buffers, &[(2, &sampled)]);
                // Neither depth nor stencil has an operation, so the pass may
                // read the target it is attached to.
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("flare count"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &depth.view, depth_ops: None, stencil_ops: None }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&count_pass.pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.draw(0..6, 0..count);
            }
            (Count::Taps(count_pass), _, Some(tapped)) => {
                let group = group(count_pass, &buffers, &[(2, &sampled)]);
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("flare taps"),
                    color_attachments: &[into(&tapped.view)],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&count_pass.pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.draw(0..3, 0..1);
                views.push((2, &tapped.view));
            }
            (Count::Atomic(_), None, _) | (Count::Taps(_), _, None) => return Err("missing storage for lens flare counts".into()),
        }
        if let Some(transitions) = &way.transitions {
            buffers.push((4, transitions.clone()));
        }

        let mut colors = vec![into(&out.view)];
        if let (true, Some(shown), Some(spare)) = (paced, &history.shown, &history.spare) {
            views.push((3, &shown.view));
            colors.push(into(&spare.view));
        }
        let group = group(&way.write, &buffers, &views);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("flare shares"),
            color_attachments: &colors,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&way.write.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        for watch in self.watches.iter() {
            let at = [watch.patch % SHARES_PER_ROW, watch.patch / SHARES_PER_ROW];
            let asked = history.asked.get_or_insert_with(|| ReadbackRing::new("flare share read-back", ASKED_AT_ONCE));
            asked.copy_texel_at(gpu, encoder, out, at, Arc::clone(&watch.answer));
        }

        history.texels.clear();
        if paced {
            history.texels.extend((0u32..).zip(self.queries.iter()).map(|(texel, query)| (query.key, texel)));
            std::mem::swap(&mut history.shown, &mut history.spare);
        }
        Ok(())
    }
}

/// `view` cleared and written.
fn into(view: &wgpu::TextureView) -> Option<wgpu::RenderPassColorAttachment<'_>> {
    Some(wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
    })
}

impl FrameHook for FlareCounter {
    fn warm(&self, gpu: &Gpu, caps: &GraphCaps) {
        // The opening view may see no flare. The first turn still needs
        // both the counting pipeline and the pass that writes visibility.
        // `way` caches validation failures and retries allocation failures.
        let _ = self.way(gpu, caps.depth, self.paced);
    }

    fn runs_unread(&self) -> bool {
        !self.watches.is_empty()
    }

    fn record(&self, cx: &mut HookContext<'_>) -> Result<(), String> {
        let depth = cx.texture(TargetRef::Depth).clone();
        let out = cx.texture(TargetRef::Frame(TargetId::FlareCounts)).clone();
        let gpu = cx.gpu;
        let (world, clock) = (cx.frame.world, cx.frame.clock);
        // Taken out while the encoder is in use, which the same context holds.
        let mut history = std::mem::take(cx.cached(|_| FlareHistory::default()));
        if history.device != Some(gpu.id) {
            history = FlareHistory { device: Some(gpu.id), ..FlareHistory::default() };
        }
        history.take_answers(gpu);
        let steps = history.steps(world, clock);
        let recorded = self.encode(gpu, cx.encoder, &depth, &out, &mut history, steps);
        if recorded.is_err() {
            // Nothing will come back: do not keep the view waiting.
            self.watches.iter().for_each(|watch| watch.answer.give(1.0));
        }
        history.moment = Some((world, clock));
        *cx.cached(|_| FlareHistory::default()) = history;
        recorded
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::rasterizer_errors::with_error_scope;
    use blam_tags::math::periodic_functions::transition_function_evaluate;

    const SIZE: u32 = 256;

    /// A wall at depth 0.5 over the left half of a target of 256 by 256; the
    /// right half is open.
    fn wall(texel: [i32; 2]) -> f32 {
        if texel[0] < 128 { 0.5 } else { 0.0 }
    }

    /// A square of half side `half` about pixel (`x`, `y`), all at depth `z`.
    fn rect(x: f32, y: f32, half: f32, z: f32) -> FlarePatch {
        let at = |px: f32, py: f32| [px / SIZE as f32 * 2.0 - 1.0, py / SIZE as f32 * 2.0 - 1.0, z, 1.0];
        FlarePatch { corners: [at(x - half, y - half), at(x - half, y + half), at(x + half, y + half), at(x + half, y - half)], bias: 0.0 }
    }

    fn cpu(patch: &FlarePatch) -> FlareCounts {
        count_patch(wall, [SIZE, SIZE], patch)
    }

    /// Patches against [`wall`], and the share of each that is seen.
    fn patches() -> [(FlarePatch, f32); 7] {
        [
            (rect(64.0, 128.0, 8.0, 0.25), 0.0),
            (rect(192.0, 128.0, 8.0, 0.25), 1.0),
            (rect(128.0, 128.0, 8.0, 0.25), 0.5),
            (rect(64.0, 128.0, 8.0, 0.75), 1.0),
            // Half off the screen, wholly off it, and before the near plane.
            (rect(256.0, 128.0, 8.0, 0.25), 0.5),
            (rect(-100.0, 128.0, 8.0, 0.25), 0.0),
            (rect(192.0, 128.0, 8.0, 1.5), 0.0),
        ]
    }

    #[test]
    fn what_is_off_the_screen_counts_as_hidden() {
        for (patch, share) in patches() {
            let counts = cpu(&patch);
            assert_eq!((counts.area, counts.share()), (256.0, share), "{patch:?}");
        }
        let behind = FlarePatch { corners: [[0.0, 0.0, 0.5, -1.0]; 4], bias: 0.0 };
        assert_eq!(cpu(&behind), FlareCounts::default());
        // Nearer by its bias, it stands before the wall.
        assert_eq!(cpu(&FlarePatch { bias: 0.25, ..rect(64.0, 128.0, 8.0, 0.25) }).share(), 1.0);
        assert_eq!(cpu(&rect(64.0, 128.0, 8.0, 0.75).on_far_plane()).share(), 0.0);
        assert_eq!(cpu(&rect(192.0, 128.0, 8.0, 0.75).on_far_plane()).share(), 1.0);
    }

    #[test]
    fn a_count_shows_by_its_games_rule() {
        // Passed, expected, fewest, least.
        for (counted, share) in [
            ([0.0, 100.0, 10.0, 0.05], 0.0),
            ([50.0, 100.0, 1.0, 0.05], 0.5),
            ([300.0, 100.0, 1.0, 0.05], 1.0),
            // At the least share nothing shows yet.
            ([5.0, 100.0, 1.0, 0.05], 0.0),
            ([5.0, 100.0, 10.0, 0.05], 0.1),
            ([1.0, 2.0, 10.0, 0.05], 1.0),
        ] {
            let [passed, expected, fewest, least] = counted;
            assert_eq!(shown_share(passed, expected, fewest, least), share, "{counted:?}");
        }
    }

    #[test]
    fn a_patch_knows_its_sides_and_its_whole_pixels() {
        let size = [SIZE, SIZE];
        let patch = rect(100.0, 60.0, 8.0, 0.25);
        assert_eq!(patch.half_sides(size), Some([8.0, 8.0]));
        let small = rect(100.25, 60.75, 0.125, 0.25).on_whole_pixels(size);
        assert_eq!(small.half_sides(size), Some([1.0, 1.0]));
        assert_eq!(cpu(&rect(192.25, 60.75, 0.125, 0.25).on_whole_pixels(size)), FlareCounts { passed: 4, area: 4.0 });
    }

    #[test]
    fn a_pace_counts_the_games_frames() {
        assert_eq!(steps_between(1.0, 1.0 + 1.5 / 60.0), 1);
        assert_eq!(steps_between(1.01, 1.012), 0, "drawn more often than the game");
        assert_eq!(steps_between(1.0, 100.0), 64);
    }

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}\n{source}", e.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{e:?}\n{source}"));
    }

    #[test]
    fn the_stages_validate() {
        validate(&[QUERIES_WGSL, COUNT_WGSL].concat());
        for side in [8, TAPS] {
            validate(&[QUERIES_WGSL, FULL_TRIANGLE_WGSL, &tapped_wgsl(side)].concat());
        }
        for samples in [COUNTED_WGSL, TAPS_RESULT_WGSL] {
            validate(&[QUERIES_WGSL, FULL_TRIANGLE_WGSL, samples, &write_wgsl()].concat());
        }
    }

    fn texture(gpu: &Gpu, format: wgpu::TextureFormat, size: [u32; 2]) -> GpuTexture {
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("flare count test"),
            size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        GpuTexture { texture, view, format, size: [size[0], size[1], 1], mips: 1 }
    }

    /// [`wall`] in a depth target.
    fn depth_with_wall(gpu: &Gpu, format: wgpu::TextureFormat) -> GpuTexture {
        const OCCLUDER: &str = r"
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.5, 1.0);
}
";
        let device = &gpu.device;
        let depth = texture(gpu, format, [SIZE, SIZE]);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("occluder"), source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(OCCLUDER)) });
        let occluder = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("occluder"),
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("flare count test wall") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("occluder"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth.view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: format.has_stencil_aspect().then_some(wgpu::Operations { load: wgpu::LoadOp::Clear(0), store: wgpu::StoreOp::Store }),
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&occluder);
            pass.set_scissor_rect(0, 0, SIZE / 2, SIZE);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([encoder.finish()]);
        depth
    }

    fn shares(gpu: &Gpu, out: &GpuTexture) -> Vec<f32> {
        let bytes = crate::rasterizer::rasterizer_readback::read_back(gpu, &out.texture, wgpu::TextureAspect::All, 0, 0).expect("the texture reads back");
        bytes.as_chunks::<2>().0.iter().map(|half| half_to_f32(u16::from_le_bytes(*half))).collect()
    }

    fn query(slot: u32, patch: FlarePatch, pace: Option<FlarePace>) -> FlareQuery {
        FlareQuery { key: (PartKey { run: 0, slot }, 0), patch, expected: cpu(&patch).area, fewest: 1.0, least: 0.0, pace }
    }

    /// One frame of `queries` on `gpu`, submitted.
    fn drawn(gpu: &Gpu, counter: &FlareCounter, depth: &GpuTexture, history: &mut FlareHistory, queries: Vec<FlareQuery>, steps: Option<u32>) -> Vec<f32> {
        let count = queries.len() + counter.reflected.len();
        let out = texture(gpu, SHARE_FORMAT, [SHARES_PER_ROW, count.div_ceil(SHARES_PER_ROW as usize).max(1) as u32]);
        with_error_scope(gpu, || {
            let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("flare count test") });
            counter.of(queries).encode(gpu, &mut encoder, depth, &out, history, steps).expect("it counts");
            gpu.queue.submit([encoder.finish()]);
        })
        .expect("no validation error");
        let mut shares = shares(gpu, &out);
        assert!(shares[count..].iter().all(|share| *share == 0.0), "no share past the last patch");
        shares.truncate(count);
        shares
    }

    #[test]
    fn an_empty_opening_view_prepares_the_first_flare_query() {
        let Some(gpu) = crate::harness::device::gpu_for("an_empty_opening_view_prepares_the_first_flare_query") else { return };
        let caps = GraphCaps::of(gpu, wgpu::TextureFormat::Rgba16Float, [16; 2]);
        for (game, paced) in [(blam_tags::game::GameId::HaloReach, false), (blam_tags::game::GameId::Halo2, true)] {
            let counter = FlareCounter::for_game(game);
            counter.of(Vec::new()).warm(gpu, &caps);
            let ways = counter.ways.lock().unwrap();
            assert_eq!(ways.made.len(), 1);
            assert_eq!(ways.made[0].0, (caps.depth, paced));
            assert!(ways.made[0].1.is_ok());
        }
    }

    /// The GPU's shares are the CPU's, in every depth format a scene has, and
    /// however many patches there are.
    #[test]
    fn a_wall_hides_the_flare_and_the_open_screen_does_not() {
        let Some(gpu) = crate::harness::device::gpu_for("a_wall_hides_the_flare_and_the_open_screen_does_not") else { return };
        let counter = FlareCounter::default();
        let scene = crate::rasterizer::rasterizer_render_targets::depth_format(gpu);
        for format in [wgpu::TextureFormat::Depth32Float, scene] {
            let depth = depth_with_wall(gpu, format);
            let cases = patches();
            let queries: Vec<_> = (0..2500u32).map(|slot| query(slot, cases[slot as usize % cases.len()].0, None)).collect();
            let found = drawn(gpu, &counter, &depth, &mut FlareHistory::default(), queries, None);
            for (slot, share) in found.iter().enumerate() {
                assert_eq!(*share, cases[slot % cases.len()].1, "{format:?}: patch {slot}");
            }
        }
    }

    /// The estimate by taps gives the same for squares that the taps divide.
    #[test]
    fn taps_find_what_the_count_finds() {
        let Some(gpu) = crate::harness::device::gpu_for("taps_find_what_the_count_finds") else { return };
        let counter = FlareCounter::default();
        let depth = depth_with_wall(gpu, wgpu::TextureFormat::Depth32Float);
        let way = create(gpu, || Way::tapping(gpu, false, TAPS)).expect("the taps build");
        {
            let mut ways = counter.ways.lock().unwrap();
            *ways = Ways { device: Some(gpu.id), made: vec![((depth.format, false), Ok(Arc::new(way)))] };
        }
        let cases = patches();
        let queries = (0u32..).zip(&cases).map(|(slot, (patch, _))| query(slot, *patch, None)).collect();
        let found = drawn(gpu, &counter, &depth, &mut FlareHistory::default(), queries, None);
        for ((patch, share), found) in cases.iter().zip(found) {
            assert!((found - share).abs() < 1e-3, "{patch:?}: {found}");
        }
    }

    #[test]
    fn two_reflections_take_different_transitions_from_one_patch() {
        let Some(gpu) = crate::harness::device::gpu_for("two_reflections_take_different_transitions_from_one_patch") else { return };
        let counter = FlareCounter::default().with_reflections(vec![
            FlareCurveRead { patch: 0, function: 2, steps: 1 },
            FlareCurveRead { patch: 0, function: 2, steps: 2 },
        ]);
        let depth = depth_with_wall(gpu, wgpu::TextureFormat::Depth32Float);
        let Some((patch, _)) = patches().into_iter().find(|(_, share)| *share == 0.5) else { panic!("no half-visible patch") };
        let shown = drawn(gpu, &counter, &depth, &mut FlareHistory::default(), vec![query(0, patch, None)], None);
        let first = transition_function_evaluate(2, 0.5);
        assert_eq!(shown[0], 0.5);
        assert!((shown[1] - first).abs() < 0.001);
        assert!((shown[2] - transition_function_evaluate(2, first)).abs() < 0.001);
    }

    /// Halo 2's pace up and down and Halo CE's, by the game's frames; a flare
    /// that was not there starts from nothing, and a picture with no frame
    /// before it shows the whole share.
    #[test]
    fn a_shown_share_follows_the_counted_one() {
        let Some(gpu) = crate::harness::device::gpu_for("a_shown_share_follows_the_counted_one") else { return };
        let counter = FlareCounter::default();
        let depth = depth_with_wall(gpu, wgpu::TextureFormat::Depth32Float);
        let halo2 = Some(FlarePace { rise: 0.125, fall: 0.5, out_at_once: false });
        let halo1 = Some(FlarePace { rise: 0.25, fall: 0.5, out_at_once: true });
        let (seen, hidden) = (rect(192.0, 128.0, 8.0, 0.25), rect(64.0, 128.0, 8.0, 0.25));
        let mut history = FlareHistory::default();
        let mut frame = |queries: Vec<FlareQuery>, steps| -> Vec<i32> {
            drawn(gpu, &counter, &depth, &mut history, queries, steps).iter().map(|share| (share * 255.0).round() as i32).collect()
        };
        assert_eq!(frame(vec![query(0, seen, halo2), query(1, seen, halo1)], None), [255, 255]);
        // The two change places, which their keys follow.
        assert_eq!(frame(vec![query(1, hidden, halo1), query(0, hidden, halo2)], Some(1)), [0, 127]);
        assert_eq!(frame(vec![query(0, hidden, halo2), query(2, seen, halo1), query(3, seen, halo2)], Some(1)), [63, 63, 31]);
        assert_eq!(frame(vec![query(0, hidden, halo2), query(2, seen, halo1), query(3, seen, halo2)], Some(0)), [63, 63, 31]);
        assert_eq!(frame(vec![query(3, seen, halo2), query(2, seen, None)], Some(64)), [248, 255]);
    }

    /// Halo 2's share falls to nothing in eight frames (0xAA2760 halves the
    /// byte and drops the half), and the CPU hears of it frames later. While a
    /// sample passes, a byte of 1 is left.
    #[test]
    fn a_watched_share_comes_back_to_the_cpu() {
        let Some(gpu) = crate::harness::device::gpu_for("a_watched_share_comes_back_to_the_cpu") else { return };
        let depth = depth_with_wall(gpu, wgpu::TextureFormat::Depth32Float);
        let halo2 = Some(FlarePace { rise: 0.125, fall: 0.5, out_at_once: false });
        let (seen, hidden) = (rect(192.0, 128.0, 8.0, 0.25), rect(64.0, 128.0, 8.0, 0.25));
        // One column of 512 is open.
        let sliver = FlareQuery { expected: 512.0 * 16.0, ..query(1, rect(121.0, 128.0, 8.0, 0.25), halo2) };
        let mut history = FlareHistory::default();
        let mut frame = |patch, steps| {
            let answers: [Arc<FlareAnswer>; 2] = Default::default();
            let watches = (0..).zip(&answers).map(|(patch, answer)| FlareWatch { patch, answer: Arc::clone(answer), known: false }).collect();
            let shares = drawn(gpu, &FlareCounter::default().watching(watches), &depth, &mut history, vec![query(0, patch, halo2), sliver], steps);
            assert_eq!(answers.each_ref().map(|answer| answer.seen()), [None; 2], "nobody waited");
            for _ in 0..240 {
                gpu.wait_idle();
                history.take_answers(gpu);
                if answers.iter().all(|answer| answer.seen().is_some()) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let bytes: Vec<i32> = shares.iter().map(|share| (share * 255.0).round() as i32).collect();
            (bytes, answers.map(|answer| answer.seen()))
        };
        assert_eq!(frame(seen, None).1, [Some(true); 2]);
        assert_eq!(frame(hidden, Some(7)), (vec![1, 1], [Some(true); 2]));
        assert_eq!(frame(hidden, Some(1)), (vec![0, 1], [Some(false), Some(true)]));
    }

    /// The counter lives in a world, which outlives a lost device: on the next
    /// device it makes its pipelines again.
    #[test]
    fn a_counter_counts_again_on_a_new_device() {
        let name = "a_counter_counts_again_on_a_new_device";
        let Some(old) = crate::harness::device::own_gpu_for(name) else { return };
        let Some(new) = crate::harness::device::own_gpu_for(name) else { return };
        let counter = FlareCounter::default();
        let of = |gpu: &Gpu| {
            let queries = vec![query(0, rect(64.0, 128.0, 8.0, 0.25), None), query(1, rect(192.0, 128.0, 8.0, 0.25), None)];
            drawn(gpu, &counter, &depth_with_wall(gpu, wgpu::TextureFormat::Depth32Float), &mut FlareHistory::default(), queries, None)
        };
        assert_eq!(of(&old), [0.0, 1.0]);
        crate::harness::device::lose_device(&old);
        assert_eq!(of(&new), [0.0, 1.0]);
    }

    /// Two views of one submission: neither counts with the other's patches.
    #[test]
    fn two_views_keep_their_own_patches_in_one_submission() {
        let Some(gpu) = crate::harness::device::gpu_for("two_views_keep_their_own_patches_in_one_submission") else { return };
        let depth = depth_with_wall(gpu, wgpu::TextureFormat::Depth32Float);
        let counter = FlareCounter::default();
        let outs = [(); 2].map(|()| texture(gpu, SHARE_FORMAT, [SHARES_PER_ROW, 1]));
        let views = [
            vec![query(0, rect(128.0, 128.0, 8.0, 0.25), None), query(1, rect(64.0, 128.0, 4.0, 0.75), None)],
            vec![query(0, rect(192.0, 128.0, 6.0, 0.25), None)],
        ];
        with_error_scope(gpu, || {
            let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("two flare views") });
            for (queries, out) in views.into_iter().zip(&outs) {
                counter.of(queries).encode(gpu, &mut encoder, &depth, out, &mut FlareHistory::default(), None).expect("it counts");
            }
            gpu.queue.submit([encoder.finish()]);
        })
        .expect("both views count in one submission");
        assert_eq!(shares(gpu, &outs[0])[..3], [0.5, 1.0, 0.0]);
        assert_eq!(shares(gpu, &outs[1])[..2], [1.0, 0.0]);
    }
}
