//! The blur along the camera's movement in Halo 3 and ODST, and ODST's `motion
//! suck` of a screen effect: explicit shader 81 (Halo 3 Sapien `0x1407E91B0`,
//! `0x140825B20`; ODST `0x1408735B0`, `0x1408D1300`).
//!
//! Each pixel looks up where its point of the world stood a frame ago and is
//! mixed with what lies between. The middle of the picture stays clear, and the
//! alpha of the lit picture says how much of a surface takes part: Halo 3 blurs
//! where it is 0, ODST where it is 1. The suck moves the world before that look
//! back, so it blurs a standing camera too.
//!
//! The games' numbers stand in `rasterizer_globals`.

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::render_view::{Mat4, View, mat_mul, mat_row, mat_vec};
use blam_tags::math::real_math::{distance, dot};

use crate::main::preview_load::{LoadCx, LoadError, SceneBase};
use crate::main::screenshot::picture_window;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::PassState;
use crate::render::picture_rules::MotionBlurSource;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_game_frame::{FrameGame, StageList};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOverrides, OverrideValue, StageDesc, TargetDesc, TargetRef, TargetSet};
use crate::render::screen_postprocess::{ScreenPass, ScreenQuad, quad_pass, screen_state};
use crate::render::views::render_view_frame::ViewFrame;
use crate::render_methods::material_build::request_ahead;
use crate::render_methods::render_method_submit::{DrawContext, EntryName, MaterialTexture};
use crate::render_methods::shader_pass::DrawSlots;

/// The blur of one view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionBlur {
    /// World to clip space a frame ago. What a view writes here is its own
    /// matrix, after the suck: that is the answer for a camera that stands. Only
    /// the frame that is drawn knows its last one.
    pub previous: Mat4,
    /// Halo 3: the longest blur along x and y as a share of the picture, then
    /// what the movement is multiplied with. ODST: the longest blur in pixels and
    /// the share of the movement in one step.
    pub scale: [f32; 4],
    /// How fast the clear middle ends along x and y, the steps, and the seconds
    /// of a frame for which `scale` is meant (0: any).
    pub center_size: [f32; 4],
}

/// The picture before the blur.
const SOURCE: TargetRef = TargetRef::Frame(TargetId::PostSource);

const MOTION_BLUR: EntryName = EntryName("motion blur");

/// The stage's numbers. The pass has no member of this name: it works its own
/// rows out of them.
const NUMBERS: &str = "motion";

/// Four rows of a matrix from `(pixel, depth)` to the clip space of a frame ago,
/// `scale`, `center_size`, then the suck and a flag. As the stage's numbers the
/// flag says whether the camera's own movement counts, as the shader's rows
/// whether anything moved.
const ROWS: usize = 7;

/// The shader's rows: the stage's, then the part of the whole picture the draw
/// is ([`picture_window`]), by which its clear middle is the picture's.
const SHADER_ROWS: usize = ROWS + 1;

#[derive(Debug)]
pub(crate) struct MotionBlurPass {
    quad: ScreenQuad,
    scale: [f32; 4],
    center_size: [f32; 4],
}

impl MotionBlurPass {
    pub(crate) fn rebase(&mut self, at: SceneBase) {
        self.quad.rebase(at);
    }

    /// `None` without the game's `rasterizer_globals`, which is noted.
    pub(crate) fn load(cx: &LoadCx<'_>, sink: &mut SceneSink, source: MotionBlurSource) -> Result<Option<Self>, LoadError> {
        let Some(globals) = cx.tags.noted(cx.tags.tag((b"rasg", r"globals\rasterizer_globals"))) else { return Ok(None) };
        let root = globals.root();
        let real = |name: &str| root.real_or(name, 0.0);
        let (scale, center_size, text) = match source {
            MotionBlurSource::Halo3 => {
                // The game runs 2 to 20 steps, whatever the tag says.
                let steps = real("number of taps").clamp(2.0, 20.0);
                let falloff = real("center falloff");
                (
                    [real("max blur x"), real("max blur y"), real("blur scale x"), real("blur scale y")],
                    [falloff, falloff, steps, real("expected dt")],
                    HALO3_TEXT,
                )
            }
            MotionBlurSource::Odst => {
                let (scale, center_size) = odst_numbers(real("max blur"), real("blur scale"), [real("center falloff x"), real("center falloff y")]);
                (scale, center_size, ODST_TEXT)
            }
        };
        let pass = quad_pass("motion blur", SHADER_ROWS, &[TextureKind::D2, TextureKind::D2], &format!("{BEFORE_WGSL}{text}"))
            .entry(MOTION_BLUR)
            .state(PassState { write_mask: [wgpu::ColorWrites::COLOR.bits() as u8, 0, 0, 0], ..screen_state() })
            .texture("picture", MaterialTexture::frame(SOURCE, SamplerState::bilinear_clamp()))
            .texture("depth", MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()))
            .draw_values(&["rows"], Arc::new(write_rows))
            .build()
            .map_err(LoadError::Failed)?;
        request_ahead(cx.sink, &*pass);
        Ok(Some(Self { quad: ScreenQuad::new(sink, MOTION_BLUR, pass), scale, center_size }))
    }

    /// The blur of `view` while its camera stands. `suck`: how far the screen
    /// effects pull the world.
    pub(crate) fn of(&self, view: &View, suck: Option<[f32; 3]>) -> MotionBlur {
        MotionBlur { previous: moved(&view.view_projection(), suck.unwrap_or_default()), scale: self.scale, center_size: self.center_size }
    }

    /// `hdr`: the format of the lit picture.
    pub(crate) fn targets(&self, hdr: wgpu::TextureFormat, out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::full(TargetId::PostSource, hdr));
    }

    /// Over the lit picture. `camera`: its own movement blurs too, not the suck
    /// alone.
    pub(crate) fn stages<G: FrameGame>(&self, view: &View, blur: &MotionBlur, suck: Option<[f32; 3]>, camera: bool, slot: G::Slot, out: &mut StageList<G>) {
        let [x, y, z] = suck.unwrap_or_default();
        let [a, b, c, d] = pixel_to_clip(&blur.previous, view);
        let rows = [a, b, c, d, blur.scale, blur.center_size, [x, y, z, if camera { 1.0 } else { 0.0 }]];
        let numbers = DrawOverrides { values: vec![(None, NUMBERS, OverrideValue::Rows(Arc::from(rows)))], ..DrawOverrides::default() };
        out.push(slot, StageDesc::copy(StageId::FrameCopy, TargetRef::Hdr, SOURCE));
        let targets = TargetSet { color: vec![TargetRef::Hdr], depth: None, inputs: Vec::new() };
        out.push(slot, self.quad.draw(StageId::MotionBlur, view, targets, &[SOURCE, TargetRef::Depth], numbers));
    }
}

/// ODST's `pixel_blur_constants` and `crosshair_constants`. It takes six steps
/// always.
fn odst_numbers(most: f32, scale: f32, falloff: [f32; 2]) -> ([f32; 4], [f32; 4]) {
    let doubled = scale * 2.0;
    let pixels = if doubled > 0.0 { most * 1792.0 * 0.25 / doubled } else { 0.0 };
    ([pixels, doubled / 6.0, 0.0, 0.0], [falloff[0], falloff[1], 6.0, 0.0])
}

/// `matrix` for a world moved by `by`.
fn moved(matrix: &Mat4, by: [f32; 3]) -> Mat4 {
    let [x, y, z, _] = *matrix;
    [x, y, z, mat_vec(matrix, [by[0], by[1], by[2], 1.0])]
}

/// From `(pixel, depth)` of `view` to the clip space of `previous`.
fn pixel_to_clip(previous: &Mat4, view: &View) -> Mat4 {
    mat_mul(&moved(previous, view.position), &view.relative_world())
}

fn write_rows(draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>) {
    let numbers = draw.overrides.and_then(|overrides| overrides.values.iter().find(|(_, name, _)| *name == NUMBERS));
    let Some((_, _, OverrideValue::Rows(numbers))) = numbers else { return };
    let Ok(mut rows) = <[[f32; 4]; ROWS]>::try_from(&numbers[..]) else { return };
    let [x, y, z, camera] = rows[6];
    let last = if camera > 0.0 { last_camera(draw.frame, draw.view) } else { None };
    rows[..4].copy_from_slice(&looking_back(last, draw.view, [x, y, z]));
    let [.., expected] = rows[5];
    if expected > 0.0 && draw.frame.dt > SHORTEST_FRAME {
        rows[4][2] *= expected / draw.frame.dt;
        rows[4][3] *= expected / draw.frame.dt;
    }
    rows[6][3] = if last.is_some() || [x, y, z] != [0.0; 3] { 1.0 } else { 0.0 };
    let mut drawn = [[0.0; 4]; SHADER_ROWS];
    drawn[..ROWS].copy_from_slice(&rows);
    drawn[ROWS] = picture_window(draw.overrides);
    slots.set(0, UniformValue::Rows(&drawn));
}

/// From (pixel, depth) of `view` to the clip space of `last`, the camera of the
/// frame before, else of `view` standing where it is, the world moved by
/// `suck`. A still's tile stands with a camera of its own.
fn looking_back(last: Option<Mat4>, view: &View, suck: [f32; 3]) -> Mat4 {
    pixel_to_clip(&moved(&last.unwrap_or_else(|| view.view_projection()), suck), view)
}

/// `k_real_epsilon`: a shorter frame, as while the time stands, is taken as one
/// of the expected length.
const SHORTEST_FRAME: f32 = 0.0001;
/// The camera of the last frame counts while both its directions are within this
/// cosine of the present ones (Halo 3 `0x141535F30`, ODST `0x14161E718`) ...
const LEAST_COSINE: f32 = 0.5;
/// ... and it moved no farther than this in world units: else it is a cut
/// (ODST `0x140DFD790`).
const LONGEST_MOVE: f32 = 5.0;

/// World to clip space of the last frame, if the camera went from there to
/// `view`. A frame that was not the one just before says nothing.
fn last_camera(frame: &ViewFrame, view: &View) -> Option<Mat4> {
    let previous = frame.previous.filter(|previous| previous.app_frame + 1 == frame.app_frame)?;
    let now = view.view_projection();
    let near = distance(previous.position, view.position) <= LONGEST_MOVE;
    // A row of the matrix is a direction of the camera, scaled: 3 its forward, 1
    // its up.
    let alike = |row: usize| {
        let [a, b] = [&previous.view_projection, &now].map(|matrix| {
            let [x, y, z, _] = mat_row(matrix, row);
            [x, y, z]
        });
        dot(a, b) >= LEAST_COSINE * (dot(a, a) * dot(b, b)).sqrt()
    };
    (previous.view_projection != now && near && alike(3) && alike(1)).then_some(previous.view_projection)
}

/// The effect-only displacement path of the Halo 4 and H2A kits. Their
/// `displacement_motion_blur` shader applies a pull in screen space before
/// its six point taps; it does not reconstruct world position from depth.
pub(crate) struct Halo4Suck {
    pass: ScreenPass,
    max_pixels: f32,
    step: f32,
}

impl Halo4Suck {
    pub(crate) fn load(cx: &LoadCx<'_>) -> Option<Self> {
        let globals = cx.tags.noted(cx.tags.tag((b"rasg", r"globals\rasterizer_globals")))?;
        let root = globals.root();
        let scale = root.real("blur scale") * 2.0;
        let most = root.real("max blur");
        if scale <= 0.0 || most <= 0.0 {
            return None;
        }
        let pass = ScreenPass::new("halo4 screen motion suck", 1, HALO4_SUCK_ROWS, HALO4_SUCK_TEXT);
        cx.sink.stage(pass.stage());
        // `ps_pixel_blur_constants`: the limit before scaling the taps and
        // the total scale split across the six taps. The shader measures the
        // displacement in its reference 1920 x 1080 space.
        Some(Self { pass, max_pixels: most * 1920.0 * 0.25 / scale, step: scale / 6.0 })
    }

    pub(crate) fn stages<G: FrameGame>(&self, view: &View, suck: [f32; 3], slot: G::Slot, out: &mut StageList<G>) {
        let Some(rows) = self.rows(view, suck) else { return };
        out.push(slot, StageDesc::copy(StageId::FrameCopy, TargetRef::Hdr, SOURCE));
        out.push(slot, self.pass.draw(StageId::MotionBlur, &[SOURCE], TargetRef::Hdr, &rows));
    }

    /// The pass's rows: the point the world is pulled toward as a share of the
    /// whole picture, the limit and the strength of a step, then the part of
    /// the whole picture the draw is ([`picture_window`]), which a still's tile
    /// replaces. None when nothing is pulled or the point is not before the eye.
    fn rows(&self, view: &View, suck: [f32; 3]) -> Option<[[f32; 4]; HALO4_SUCK_ROWS]> {
        let strength = dot(suck, suck).sqrt();
        if !strength.is_finite() || strength <= f32::EPSILON {
            return None;
        }
        let toward = std::array::from_fn(|axis| view.position[axis] + suck[axis] / strength);
        let [x, y, _, w] = view.clip(toward);
        if !w.is_finite() || w <= f32::EPSILON {
            return None;
        }
        let center = [x / w * 0.5 + 0.5, y / w * 0.5 + 0.5];
        if !center.iter().all(|axis| axis.is_finite()) {
            return None;
        }
        Some([[center[0], center[1], self.max_pixels * self.step, strength * self.step], picture_window(None)])
    }
}

/// The suck's rows: its numbers, then the window ([`Halo4Suck::rows`]).
const HALO4_SUCK_ROWS: usize = 2;

/// The suck is placed by the whole picture, of which a still's tile is the
/// window `rows[1]` at the same pixel size.
const HALO4_SUCK_TEXT: &str = r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let tile = vec2<i32>(textureDimensions(input0));
    let window = rows[1];
    let size = vec2<f32>(tile) / window.zw;
    let place = window.xy * size + frag.xy;
    let center = textureLoad(input0, vec2<i32>(frag.xy), 0);
    // ApplyMotionSuck's normalize and multiply cancel; its two D3D
    // y reversals cancel when expressed directly in pixel coordinates.
    let offset = (rows[0].xy * size - place) * 0.0001 * vec2<f32>(1.0, 1280.0 / 720.0);
    let delta = offset * rows[0].w;
    let length_at_reference_size = length(delta * vec2<f32>(1920.0, 1080.0));
    let limit = clamp(rows[0].z / max(length_at_reference_size, 1e-6), 0.0, 1.0);
    let stride = delta * limit * size;
    var sum = center.rgb;
    for (var tap = 1; tap <= 6; tap++) {
        let at = clamp(vec2<i32>(floor(frag.xy + f32(tap) * stride)), vec2<i32>(0), tile - vec2<i32>(1));
        sum += textureLoad(input0, at, 0).rgb;
    }
    return vec4<f32>(sum / 7.0, center.a);
}
";

/// `clip_before(frag, depth)`: where in clip space the point of a pixel was a
/// frame ago.
const BEFORE_WGSL: &str = r"
@group(1) @binding(0) var picture: texture_2d<f32>;
@group(1) @binding(2) var depth: texture_2d<f32>;

fn clip_before(frag: vec2<f32>) -> vec2<f32> {
    let there = textureLoad(depth, vec2<i32>(frag), 0).r;
    let before = mat4x4<f32>(rows[0], rows[1], rows[2], rows[3]) * vec4<f32>(frag, there, 1.0);
    return before.xy / before.w;
}
";

/// Halo 3's `displacement_motion_blur.hlsl`. The game's texture coordinates run
/// against clip y and its y scale is negative; here both run alike.
const HALO3_TEXT: &str = r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<f32>(textureDimensions(picture));
    let center = textureLoad(picture, vec2<i32>(frag.xy), 0);
    // In the whole picture, of which a still's tile is a part.
    let window = rows[7];
    let place = (window.xy + frag.xy / size * window.zw) * 2.0 - vec2<f32>(1.0);
    let weight = (1.0 - center.a) * min(dot(place, place) * rows[5].x, 1.0);
    if (rows[6].w == 0.0 || weight <= 0.01) {
        return center;
    }
    let steps = rows[5].z;
    let earlier = window.xy + (clip_before(frag.xy) * 0.5 + vec2<f32>(0.5)) * window.zw;
    let delta = (place - (earlier * 2.0 - vec2<f32>(1.0))) * rows[4].zw;
    let step_by = clamp(delta, -rows[4].xy, rows[4].xy) / steps;
    var uv = frag.xy / size;
    var sum = vec4<f32>(0.0);
    for (var i = 0; i < i32(steps); i++) {
        uv += step_by / window.zw;
        let there = bilinear(picture, uv);
        let share = 1.0 - there.a;
        sum += vec4<f32>(there.rgb * share, share);
    }
    let blurred = sum.rgb / max(sum.a, 1e-6);
    return vec4<f32>(mix(center.rgb, blurred, weight * sum.a / steps), center.a);
}
";

/// ODST's, which works in pixels.
const ODST_TEXT: &str = r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let whole = vec2<i32>(textureDimensions(picture));
    let size = vec2<f32>(whole);
    let center = textureLoad(picture, vec2<i32>(frag.xy), 0);
    // In the whole picture, of which a still's tile is a part.
    let window = rows[7];
    let aside = (window.xy + frag.xy / size * window.zw - vec2<f32>(0.5)) * sqrt(rows[5].xy);
    let weight = clamp(center.a * clamp(dot(aside, aside), 0.0, 1.0) - 0.1, 0.0, 1.0);
    if (rows[6].w == 0.0 || weight <= 0.0) {
        return center;
    }
    let delta = frag.xy - (clip_before(frag.xy) * 0.5 + vec2<f32>(0.5)) * size;
    // A point that did not move gives 0 / 0 in the game.
    let scale = clamp(rows[4].x / max(length(delta), 1e-6), 0.0, 1.0);
    let step_by = delta * rows[4].y * scale * weight;
    var sum = vec4<f32>(center.rgb, 1.0);
    for (var i = 1; i <= 6; i++) {
        let at = clamp(vec2<i32>(floor(frag.xy + step_by * f32(i))), vec2<i32>(0), whole - vec2<i32>(1));
        let there = textureLoad(picture, at, 0);
        sum += vec4<f32>(there.rgb * there.a, there.a);
    }
    return vec4<f32>(sum.rgb / sum.a, center.a);
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::screen_postprocess::assert_quad_wgsl;
    use blam_sim::render::render_view::{look_along, reversed_projection};

    #[test]
    fn both_texts_are_valid() {
        for text in [HALO3_TEXT, ODST_TEXT] {
            assert_quad_wgsl(SHADER_ROWS, &format!("{BEFORE_WGSL}{text}"));
        }
        ScreenPass::new("halo4 screen motion suck", 1, HALO4_SUCK_ROWS, HALO4_SUCK_TEXT).assert_valid();
    }

    /// The shipped globals of ODST.
    #[test]
    fn odst_blurs_fifty_pixels_at_most_in_six_steps() {
        let (scale, center) = odst_numbers(0.08, 0.35, [7.0, 7.0]);
        assert!((scale[0] - 51.2).abs() < 1e-3, "{scale:?}");
        assert!((scale[1] - 0.7 / 6.0).abs() < 1e-6, "{scale:?}");
        assert_eq!(center, [7.0, 7.0, 6.0, 0.0]);
        assert_eq!(odst_numbers(0.08, 0.0, [7.0; 2]).0, [0.0; 4]);
    }

    fn view(position: [f32; 3]) -> View {
        let forward = [1.0, 0.0, 0.0];
        View {
            position,
            view: look_along(position, forward, [0.0, 0.0, 1.0]),
            projection: reversed_projection(1.2, 16.0 / 9.0, 0.05, None),
            size: [320, 180],
            forward,
            ..View::default()
        }
    }

    /// Where the pixel `frag` with `depth` stood in the picture of `previous`.
    fn before(previous: &Mat4, view: &View, frag: [f32; 2], depth: f32) -> [f32; 2] {
        let [x, y, _, w] = mat_vec(&pixel_to_clip(previous, view), [frag[0], frag[1], depth, 1.0]);
        [(x / w * 0.5 + 0.5) * 320.0, (y / w * 0.5 + 0.5) * 180.0]
    }

    /// A standing camera finds every pixel where it is, far from the origin too;
    /// one that came from behind finds it nearer to the middle; the suck moves
    /// the world as a step of the camera back would.
    #[test]
    fn a_pixel_finds_its_place_a_frame_ago() {
        let here = view([800.0, -350.0, 40.0]);
        let now = here.view_projection();
        for depth in [0.05, 0.001] {
            let [x, y] = before(&now, &here, [250.5, 40.5], depth);
            assert!((x - 250.5).abs() < 0.05 && (y - 40.5).abs() < 0.05, "{x} {y}");
        }
        let back = view([799.5, -350.0, 40.0]).view_projection();
        let [x, y] = before(&back, &here, [250.5, 40.5], 0.05);
        assert!(x < 249.0 && x > 160.0 && y > 41.0 && y < 90.0, "{x} {y}");
        let sucked = before(&moved(&now, [0.5, 0.0, 0.0]), &here, [250.5, 40.5], 0.05);
        assert!((sucked[0] - x).abs() < 0.05 && (sucked[1] - y).abs() < 0.05, "{sucked:?}");
    }

    /// Halo 4's suck is placed by the whole picture: the point it pulls toward
    /// is a share of the picture whatever its size, and its last row is the
    /// window a still's tile replaces ([`picture_window`]).
    #[test]
    fn the_halo4_suck_pulls_toward_a_share_of_the_whole_picture() {
        let suck = Halo4Suck { pass: ScreenPass::new("halo4 screen motion suck", 1, HALO4_SUCK_ROWS, HALO4_SUCK_TEXT), max_pixels: 2.0, step: 0.5 };
        let whole = view([800.0, -350.0, 40.0]);
        let forward = suck.rows(&whole, [3.0, 0.0, 0.0]).expect("pulled toward the eye's forward");
        let tile_sized = suck.rows(&View { size: [160, 90], ..whole }, [3.0, 0.0, 0.0]).expect("the same pull");
        assert_eq!(forward, tile_sized, "the size of the target does not place it");
        let [x, y, limit, strength] = forward[0];
        assert!((x - 0.5).abs() < 1e-5 && (y - 0.5).abs() < 1e-5, "{x} {y}");
        assert_eq!([limit, strength], [1.0, 1.5]);
        assert_eq!(forward[1], picture_window(None));
        assert!(suck.rows(&whole, [0.0; 3]).is_none(), "nothing pulled");
    }

    /// A still's tile looks back with its own camera: a pixel of the left half
    /// drawn as a tile of its own is sucked to where the same pixel of the whole
    /// picture is. The control: the whole picture's camera at the tile's size,
    /// as the stage is made, puts it elsewhere.
    #[test]
    fn a_tile_looks_back_with_its_own_camera() {
        let whole = view([800.0, -350.0, 40.0]);
        let mut tile = View { size: [160, 180], ..whole };
        // The left half, as a still draws it (`scale_projection` by 2, offset by 1).
        for column in &mut tile.projection {
            column[0] = 2.0 * column[0] + column[3];
        }
        let suck = [0.5, 0.0, 0.0];
        let pixel = |rows: &Mat4, width: f32| {
            let [x, y, _, w] = mat_vec(rows, [100.5, 40.5, 0.05, 1.0]);
            [(x / w * 0.5 + 0.5) * width, (y / w * 0.5 + 0.5) * 180.0]
        };
        let in_whole = pixel(&looking_back(None, &whole, suck), 320.0);
        let in_tile = pixel(&looking_back(None, &tile, suck), 160.0);
        assert!((in_whole[0] - in_tile[0]).abs() < 0.05 && (in_whole[1] - in_tile[1]).abs() < 0.05, "{in_whole:?} {in_tile:?}");
        let made = pixel(&looking_back(None, &View { size: [160, 180], ..whole }, suck), 160.0);
        assert!((made[0] - in_tile[0]).abs() > 1.0, "control: {made:?} {in_tile:?}");
    }
}
