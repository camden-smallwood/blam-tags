//! The blur along the camera's movement in Halo 3 and ODST, and the `motion
//! suck` of a screen effect in ODST, Halo 4 and Halo 2 Anniversary: the kit's
//! `displacement_motion_blur`, explicit shader 81 (Halo 3 Sapien `0x1407E91B0`,
//! `0x140825B20`; ODST `0x1408735B0`, `0x1408D1300`).
//!
//! Each pixel looks up where its point of the world stood a frame ago and is
//! mixed with what lies between. The middle of the picture stays clear, and the
//! alpha of the lit picture says how much of a surface takes part: Halo 3 blurs
//! where it is 0, ODST where it is 1. The suck moves the world before that look
//! back, so it blurs a standing camera too.
//!
//! The games' numbers stand in `rasterizer_globals`. The shaders can also apply
//! the distortion; here that is a pass of its own before this one.

use std::sync::Arc;

use blam_shade::shader_library::engine_shaders::{HALO3_MOTION_BLUR, HALO4_MOTION_BLUR};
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
use crate::render::render_stages::{ClearValues, DrawOverrides, OverrideValue, StageDesc, TargetDesc, TargetRef, TargetSet, TargetSize};
use crate::render::screen_postprocess::{ScreenQuad, corner_mesh, kit_pass, screen_state};
use crate::render::views::render_view_frame::ViewFrame;
use crate::render_methods::render_method_submit::{DrawContext, EntryName, MaterialTexture};
use crate::render_methods::shader_pass::DrawSlots;
use crate::sky_atm::atmosphere_fog_halo4::engine_texture;
use crate::sky_atm::atmosphere_fog_reach::shader_matrix;

/// The blur of one view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionBlur {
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

/// The stage's numbers. The shaders have no member of this name: each draw
/// works their constants out of them, for the camera and the part of the picture
/// it draws ([`picture_window`]).
const NUMBERS: &str = "motion";

/// Of the camera's blur: `scale`, `center_size`, then the suck and whether the
/// camera's own movement counts.
const ROWS: usize = 3;

#[derive(Debug)]
pub(crate) struct MotionBlurPass {
    quad: ScreenQuad,
    blur: MotionBlur,
}

impl MotionBlurPass {
    pub(crate) fn rebase(&mut self, at: SceneBase) {
        self.quad.rebase(at);
    }

    /// `None`, with a note, without the game's `rasterizer_globals` or the kit's
    /// shader.
    pub(crate) fn load(cx: &LoadCx<'_>, sink: &mut SceneSink, source: MotionBlurSource) -> Result<Option<Self>, LoadError> {
        let Some(globals) = cx.tags.noted(cx.tags.tag((b"rasg", r"globals\rasterizer_globals"))) else { return Ok(None) };
        let root = globals.root();
        let real = |name: &str| root.real_or(name, 0.0);
        let (scale, center_size) = match source {
            MotionBlurSource::Halo3 => {
                // The game runs 2 to 20 steps, whatever the tag says.
                let steps = real("number of taps").clamp(2.0, 20.0);
                let falloff = real("center falloff");
                (
                    [real("max blur x"), real("max blur y"), real("blur scale x"), real("blur scale y")],
                    [falloff, falloff, steps, real("expected dt")],
                )
            }
            MotionBlurSource::Odst => {
                odst_numbers(real("max blur"), real("blur scale"), [real("center falloff x"), real("center falloff y")])
            }
        };
        let pass = kit_pass(cx.materials()?, MOTION_BLUR, HALO3_MOTION_BLUR).and_then(|pass| {
            let pass = pass
                .state(color_only())
                .texture("ldr_buffer", MaterialTexture::frame(SOURCE, SamplerState::bilinear_clamp()))
                .texture("distortion_depth_buffer", MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()));
            match source {
                MotionBlurSource::Halo3 => pass.draw_values(&HALO3_NAMES, Arc::new(write_halo3)),
                MotionBlurSource::Odst => pass.draw_values(&ODST_NAMES, Arc::new(write_odst)),
            }
            .build()
        });
        match pass {
            Ok(pass) => {
                let quad = ScreenQuad::on(sink, MOTION_BLUR, pass, corner_mesh);
                Ok(Some(Self { quad, blur: MotionBlur { scale, center_size } }))
            }
            Err(why) => {
                cx.note(format!("the picture has no motion blur: {why}"));
                Ok(None)
            }
        }
    }

    pub(crate) fn blur(&self) -> MotionBlur {
        self.blur
    }

    /// `hdr`: the format of the lit picture.
    pub(crate) fn targets(&self, hdr: wgpu::TextureFormat, out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::full(TargetId::PostSource, hdr));
    }

    /// Over the lit picture. `camera`: its own movement blurs too, not the suck
    /// alone.
    pub(crate) fn stages<G: FrameGame>(&self, view: &View, blur: &MotionBlur, suck: Option<[f32; 3]>, camera: bool, slot: G::Slot, out: &mut StageList<G>) {
        let [x, y, z] = suck.unwrap_or_default();
        let rows = [blur.scale, blur.center_size, [x, y, z, if camera { 1.0 } else { 0.0 }]];
        let numbers = DrawOverrides { values: vec![(None, NUMBERS, OverrideValue::Rows(Arc::from(rows)))], ..DrawOverrides::default() };
        out.push(slot, StageDesc::copy(StageId::FrameCopy, TargetRef::Hdr, SOURCE));
        let targets = TargetSet { color: vec![TargetRef::Hdr], depth: None, inputs: Vec::new() };
        out.push(slot, self.quad.draw(StageId::MotionBlur, view, targets, &[SOURCE, TargetRef::Depth], numbers));
    }
}

/// The alpha of the lit picture is more than this pass knows of: it stays.
fn color_only() -> PassState {
    PassState { write_mask: [wgpu::ColorWrites::COLOR.bits() as u8, 0, 0, 0], ..screen_state() }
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

/// The numbers of a stage of this file.
fn numbers<const N: usize>(draw: &DrawContext<'_>) -> Option<[[f32; 4]; N]> {
    let given = draw.overrides?.values.iter().find(|(_, name, _)| *name == NUMBERS);
    let Some((_, _, OverrideValue::Rows(rows))) = given else { return None };
    <[[f32; 4]; N]>::try_from(&rows[..]).ok()
}

/// How the world of a draw stood a frame ago.
struct Look {
    /// From (pixel, depth) to clip space.
    back: Mat4,
    moved: bool,
}

impl Look {
    fn of(draw: &DrawContext<'_>, [x, y, z, camera]: [f32; 4]) -> Self {
        let last = if camera > 0.0 { last_camera(draw.frame, draw.view) } else { None };
        Self { back: looking_back(last, draw.view, [x, y, z]), moved: last.is_some() || [x, y, z] != [0.0; 3] }
    }
}

const HALO3_NAMES: [&str; 6] = [
    "ps_displacement_screen_to_world", "ps_displacement_previous_view_projection", "ps_displacement_blur_max_and_scale",
    "ps_displacement_misc_values", "ps_displacement_crosshair_center", "ps_displacement_num_taps",
];

/// From the shader's clip space, whose y runs against the stored rows, to
/// (pixel, depth).
fn halo3_clip_to_pixel([width, height]: [f32; 2]) -> Mat4 {
    [[0.5 * width, 0.0, 0.0, 0.0], [0.0, -0.5 * height, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.5 * width, 0.5 * height, 0.0, 1.0]]
}

/// Lengths and the clear middle are the whole picture's, of which a still's tile
/// is a window.
fn write_halo3(draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>) {
    let Some([scale, center, suck]) = numbers::<ROWS>(draw) else { return };
    let look = Look::of(draw, suck);
    let [falloff, _, steps, expected] = center;
    let speed = if expected > 0.0 && draw.frame.dt > SHORTEST_FRAME { expected / draw.frame.dt } else { 1.0 };
    let [left, bottom, wide, high] = picture_window(draw.overrides);
    let flip: Mat4 = [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    // The game's first matrix gives the world and its second the last frame's
    // clip space. `back` goes there in one step, so the first gives the pixel.
    slots.set(0, UniformValue::Matrix(&shader_matrix(&halo3_clip_to_pixel(draw.view.size.map(|side| side.max(1) as f32)))));
    slots.set(1, UniformValue::Matrix(&shader_matrix(&mat_mul(&flip, &look.back))));
    slots.set(2, UniformValue::Vec4([scale[0] / wide, scale[1] / high, scale[2] * speed, -scale[3] * speed]));
    slots.set(3, UniformValue::Vec4([steps, 0.0, 0.0, falloff * wide * high]));
    slots.set(4, UniformValue::Vec4([(1.0 - 2.0 * left - wide) / wide, (2.0 * bottom + high - 1.0) / high, 0.0, 0.0]));
    slots.set(5, UniformValue::Int(if look.moved { steps as i32 } else { 0 }));
}

const ODST_NAMES: [&str; 5] = ["vs_resolution_constants", "screen_constants", "combined3", "pixel_blur_constants", "crosshair_constants"];

/// As Halo 3's, in pixels.
fn write_odst(draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>) {
    let Some([scale, center, suck]) = numbers::<ROWS>(draw) else { return };
    let look = Look::of(draw, suck);
    let [width, height] = draw.view.size.map(|side| side.max(1) as f32);
    let [left, bottom, wide, high] = picture_window(draw.overrides);
    let [longest, step, ..] = scale;
    let step = if look.moved { step } else { 0.0 };
    let [x, y] = [center[0], center[1]].map(f32::sqrt);
    let to_pixel: Mat4 = [[0.5 * width, 0.0, 0.0, 0.0], [0.0, 0.5 * height, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.5 * width, 0.5 * height, 0.0, 1.0]];
    slots.set(0, UniformValue::Vec4([width, height, width.recip(), height.recip()]));
    slots.set(1, UniformValue::Vec4([width.recip(), height.recip(), 1.0, 1.0]));
    slots.set(2, UniformValue::Matrix(&shader_matrix(&mat_mul(&to_pixel, &look.back))));
    slots.set(3, UniformValue::Vec4([center[2] * step, longest, step, 2.0 * step]));
    // The game's rows run from the top down.
    slots.set(4, UniformValue::Vec4([x * wide / width, -y * high / height, x * (left - 0.5), -y * (bottom - 0.5)]));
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

/// The suck of a screen effect in Halo 4 and Halo 2 Anniversary: a pull in the
/// picture itself, before the shader's six taps. The camera's own blur there
/// reads a target of movements, which this preview leaves at rest.
pub(crate) struct Halo4Suck {
    quad: ScreenQuad,
    /// `max blur` of `rasterizer_globals`.
    most: f32,
    /// Twice its `blur scale`.
    scale: f32,
}

/// The movements that `displacement_motion_blur` reads: none.
const STILL: TargetRef = TargetRef::Frame(TargetId::StillDisplacement);

const HALO4_NAMES: [&str; 4] = ["vs_resolution_constants", "ps_resolution_constants", "ps_motionSuckVectorAndLength", "ps_pixel_blur_constants"];

/// Of the suck: [`Halo4Suck::pull`], then `scale` and `most`.
const SUCK_ROWS: usize = 2;

impl Halo4Suck {
    /// `None`, with a note, without the game's `rasterizer_globals` or the kit's
    /// shader.
    pub(crate) fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(globals) = cx.tags.noted(cx.tags.tag((b"rasg", r"globals\rasterizer_globals"))) else { return Ok(None) };
        let root = globals.root();
        let scale = root.real("blur scale") * 2.0;
        let most = root.real("max blur");
        if scale <= 0.0 || most <= 0.0 {
            return Ok(None);
        }
        let materials = cx.materials()?;
        let named = |names: &[&'static str]| engine_texture(materials, HALO4_MOTION_BLUR, 0, names).map_err(|why| why.to_string());
        let pass = || {
            let picture = named(&["ps_ldr_buffer", "ps_ldr_buffer_texture", "ps_ldr_bufferTexture"])?;
            let movement = named(&["ps_displacement_sampler", "ps_displacement_sampler_texture", "ps_displacement_samplerTexture"])?;
            kit_pass(materials, MOTION_BLUR, HALO4_MOTION_BLUR)?
                .state(color_only())
                // The taps take the engine's point sampler.
                .texture(picture, MaterialTexture::frame(SOURCE, SamplerState::point_clamp()))
                .texture(movement, MaterialTexture::frame(STILL, SamplerState::point_clamp()))
                .value("ps_motionSuckEnabled", UniformValue::Bool(true))
                .draw_values(&HALO4_NAMES, Arc::new(write_suck))
                .build()
        };
        match pass() {
            Ok(pass) => Ok(Some(Self { quad: ScreenQuad::on(sink, MOTION_BLUR, pass, corner_mesh), most, scale })),
            Err(why) => {
                cx.note(format!("screen effects do not pull the picture: {why}"));
                Ok(None)
            }
        }
    }

    /// `hdr`: the format of the lit picture.
    pub(crate) fn targets(&self, hdr: wgpu::TextureFormat, out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::full(TargetId::PostSource, hdr));
        out.push(TargetDesc { id: TargetId::StillDisplacement, format: wgpu::TextureFormat::Rgb10a2Unorm, size: TargetSize::Fixed([1, 1]) });
    }

    pub(crate) fn stages<G: FrameGame>(&self, view: &View, suck: [f32; 3], slot: G::Slot, out: &mut StageList<G>) {
        let Some(pull) = pull(view, suck) else { return };
        // What the shader takes as no movement.
        let rest = 512.0 / 1023.0;
        out.push(slot, StageDesc {
            targets: TargetSet { color: vec![STILL], ..TargetSet::default() },
            clear: Some(ClearValues { color: Some([rest, rest, 0.0, 0.0]), ..ClearValues::default() }),
            ..StageDesc::clear(StageId::Clear)
        });
        out.push(slot, StageDesc::copy(StageId::FrameCopy, TargetRef::Hdr, SOURCE));
        let rows = [pull, [self.scale, self.most, 0.0, 0.0]];
        let numbers = DrawOverrides { values: vec![(None, NUMBERS, OverrideValue::Rows(Arc::from(rows)))], ..DrawOverrides::default() };
        let targets = TargetSet { color: vec![TargetRef::Hdr], ..TargetSet::default() };
        out.push(slot, self.quad.draw(StageId::MotionBlur, view, targets, &[SOURCE, STILL], numbers));
    }
}

/// The point the world is pulled toward as a share of the whole picture, 0, and
/// how strongly. None when nothing is pulled or the point is not before the eye.
fn pull(view: &View, suck: [f32; 3]) -> Option<[f32; 4]> {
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
    center.iter().all(|axis| axis.is_finite()).then_some([center[0], center[1], 0.0, strength])
}

/// `ps_motionSuckVectorAndLength` and `ps_pixel_blur_constants` for a target of
/// `size` that is the part `window` of the whole picture.
fn suck_constants([pull, limits]: [[f32; 4]; SUCK_ROWS], size: [f32; 2], window: [f32; 4]) -> [[f32; 4]; 2] {
    let [x, y, _, strength] = pull;
    let [scale, most, ..] = limits;
    let [left, bottom, wide, high] = window;
    let whole = [size[0] / wide, size[1] / high];
    [
        [(x - left) * whole[0], (y - bottom) * whole[1], 0.0, strength],
        [scale, (whole[0] + whole[1]) * most * 0.25 / scale, scale / 6.0, scale / 3.0],
    ]
}

fn write_suck(draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>) {
    let Some(rows) = numbers::<SUCK_ROWS>(draw) else { return };
    let size = draw.view.size.map(|side| side.max(1) as f32);
    let [width, height] = size;
    let [pull, blur] = suck_constants(rows, size, picture_window(draw.overrides));
    // The shader steps half a pixel right and down; the rows run up here.
    slots.set(0, UniformValue::Vec4([width, -height, width.recip(), -height.recip()]));
    slots.set(1, UniformValue::Vec4([width, height, width.recip(), -height.recip()]));
    slots.set(2, UniformValue::Vec4(pull));
    slots.set(3, UniformValue::Vec4(blur));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::main::screenshot::WHOLE_PICTURE;
    use crate::render::screen_postprocess::assert_kit_pass;
    use blam_sim::render::render_view::{look_along, reversed_projection};
    use blam_tags::game::GameId;

    #[test]
    fn the_kits_name_what_the_blur_sets() {
        assert_kit_pass(GameId::Halo3, HALO3_MOTION_BLUR, &HALO3_NAMES, &["ldr_buffer", "distortion_depth_buffer"]);
        assert_kit_pass(GameId::Halo3Odst, HALO3_MOTION_BLUR, &ODST_NAMES, &["ldr_buffer", "distortion_depth_buffer"]);
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            assert_kit_pass(game, HALO4_MOTION_BLUR, &HALO4_NAMES, &["ps_ldr_buffer", "ps_displacement_sampler"]);
            assert_kit_pass(game, HALO4_MOTION_BLUR, &["ps_motionSuckEnabled"], &[]);
        }
    }

    /// Halo 3's shader starts from its own clip space, y against the stored
    /// rows, and a standing camera brings it back to the same place.
    #[test]
    fn halo3_finds_a_standing_pixel_where_it_is() {
        let here = view([800.0, -350.0, 40.0]);
        let to_pixel = halo3_clip_to_pixel(here.size.map(|side| side as f32));
        let [px, py, depth, w] = mat_vec(&to_pixel, [0.5, 0.25, 0.05, 1.0]);
        assert_eq!([px, py, depth, w], [240.0, 67.5, 0.05, 1.0]);
        let [x, y, _, w] = mat_vec(&looking_back(None, &here, [0.0; 3]), [px, py, depth, w]);
        assert!((x / w - 0.5).abs() < 1e-3 && (y / w + 0.25).abs() < 1e-3, "{x} {y} {w}");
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
    /// is a share of the picture whatever its size, and a still's tile finds it
    /// at the same pixel of the whole.
    #[test]
    fn the_halo4_suck_pulls_toward_a_share_of_the_whole_picture() {
        let whole = view([800.0, -350.0, 40.0]);
        let forward = pull(&whole, [3.0, 0.0, 0.0]).expect("pulled toward the eye's forward");
        let tile_sized = pull(&View { size: [160, 90], ..whole }, [3.0, 0.0, 0.0]).expect("the same pull");
        assert_eq!(forward, tile_sized, "the size of the target does not place it");
        let [x, y, _, strength] = forward;
        assert!((x - 0.5).abs() < 1e-5 && (y - 0.5).abs() < 1e-5, "{x} {y}");
        assert_eq!(strength, 3.0);
        assert!(pull(&whole, [0.0; 3]).is_none(), "nothing pulled");

        let rows = [[0.5, 0.5, 0.0, 3.0], [0.7, 0.08, 0.0, 0.0]];
        let [center, blur] = suck_constants(rows, [320.0, 180.0], WHOLE_PICTURE);
        assert_eq!(center, [160.0, 90.0, 0.0, 3.0]);
        assert!((blur[1] - 500.0 * 0.08 * 0.25 / 0.7).abs() < 1e-3, "{blur:?}");
        // The upper right quarter as a tile of its own.
        let [tile, same] = suck_constants(rows, [160.0, 90.0], [0.5, 0.5, 0.5, 0.5]);
        assert_eq!(tile, [0.0, 0.0, 0.0, 3.0]);
        assert_eq!(same, blur);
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
