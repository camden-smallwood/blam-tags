//! A flare's parameters for a frame: its view, occlusion and reflections.

use crate::effects::lens_flares_halo4::{
    H4FlareAt, H4FlareDraw, H4FlareView, H4LensFlare, H4OcclusionPatch, H4OcclusionRule, H4Reflection,
    H4ReflectionColor, H4ReflectionDraw, OCCLUSION_PIXELS,
};
#[cfg(any(test, feature = "test-support"))]
use crate::effects::lens_flares_halo4::{FEWEST_SAMPLES, MINIMUM_VISIBLE, SMALLEST};
use crate::effects::lens_flares::{FlareColorCurve, FlareQuad, corona_rotation, screen_angle};
use crate::objects::object_functions::{FunctionValues, object_value};
use crate::effects::lens_flares::OcclusionOffset;
use blam_tags::math::real_math::{dot, unit_unless_under_micro};
use crate::render::render_view::posed_on;
use blam_tags::TagFunction;
use blam_tags::math::periodic_functions::transition_function_evaluate;
use std::f32::consts::PI;
use std::sync::Arc;
use crate::game::game_rules::SimRules;
use crate::render::render_lens_flares::{FlareOwner, FlareSource, Halo3Flares};
use crate::scenario::scenario_level_assembly_halo4::{Halo4AttachedAtFlag, cone_forward};
use crate::tag_files::BackendTags;

mod level;
pub use level::{EffectVisibility, H4LevelFlareSource, H4LevelFlareSources, h4_level_flare_sources};

/// `LensFlareEvaluateParameters`' result (`s_lens_flare_render_parameters`).
#[derive(Debug, Clone, PartialEq)]
struct H4FlareParameters {
    brightness: f32,
    rotation: f32,
    radius: f32,
    scale: [f32; 2],
    position: [f32; 3],
    color: [f32; 3],
}

/// A flare as created and placed this frame: its `scale` and `tint`, its
/// marker's `position` and `forward`, and its centre on screen (`center`).
#[derive(Clone, Copy)]
struct FlarePlaced {
    scale: f32,
    tint: [f32; 3],
    position: [f32; 3],
    forward: [f32; 3],
    center: [f32; 2],
}

/// One live emitter, before projection. `time` is the flare's clock; `age`
/// is the separate input to its age curves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H4FlareInput {
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub scale: f32,
    pub tint: [f32; 3],
    pub time: f32,
    pub age: f32,
    /// Only an object's direct `lens` attachment can name object functions
    /// in its colour curves. A light or effect on the same object cannot.
    pub object_attached: bool,
    /// `Some` identifies an effect emitter and says whether it autofades.
    pub effect_autofades: Option<bool>,
}

impl H4FlareInput {
    fn project(self, view: &H4FlareView<'_>) -> Option<FlarePlaced> {
        if self.scale <= 0.0 {
            return None;
        }
        let (center, _) = (view.project)(self.position)?;
        let mut tint = self.tint;
        let mut scale = self.scale;
        let most = tint.iter().copied().fold(0.0, f32::max);
        if most > 1.0 {
            tint = tint.map(|channel| channel / most);
            scale *= most;
        }
        // H4 Sapien 0x140C2CC30, H2AMP 0x140C2BDC0: age attenuates an
        // effect's external tint, not its radius or the reflection's own hot
        // centre term. Every flare's tint is then packed into bytes that
        // drop the fraction (0x1404FB5E0, H2AMP 0x1404F9770).
        let fade = if self.effect_autofades == Some(true) { 1.0 - self.age } else { 1.0 };
        let tint = tint.map(|channel| ((channel * fade).clamp(0.0, 1.0) * 255.0).trunc() / 255.0);
        Some(FlarePlaced {
            scale,
            tint,
            position: self.position,
            forward: self.forward,
            center,
        })
    }
}

impl H4FlareAt {
    pub fn inputs(&self) -> impl Iterator<Item = &str> {
        [self.scale_by.as_str(), self.secondary_by.as_str()]
            .into_iter()
            .chain(self.flare.color_inputs())
    }

    pub fn animates(&self) -> bool {
        self.flare.animates(true, false)
    }

    /// `render_object_attachments`' `lens` and `lens_flares_create_internal`
    /// (X360 0x83AE7FC8): both attachment functions scale the flare. The
    /// standalone preview has a clock but no effect-event age.
    pub fn input(
        &self,
        values: Option<&FunctionValues>,
        change_colors: &[[f32; 3]; 4],
        bones: Option<&[[f32; 4]]>,
        time: f32,
    ) -> H4FlareInput {
        let (position, forward) = posed_on(self.node, self.position, self.forward, bones);
        let tint = self
            .change_color
            .and_then(|channel| change_colors.get(channel))
            .copied()
            .unwrap_or([1.0; 3]);
        H4FlareInput {
            position,
            forward: unit_unless_under_micro(forward),
            scale: object_value(values, &self.scale_by) * object_value(values, &self.secondary_by),
            tint,
            time,
            age: 0.0,
            object_attached: true,
            effect_autofades: None,
        }
    }
}

impl H4LensFlare {
    /// `LensFlareEvaluateParameters` (X360 0x83AE9730) for `reflection`, at
    /// visibility `opacity`, the flare's centre at `placed.center` on screen.
    fn parameters(
        &self,
        reflection: &H4Reflection,
        placed: FlarePlaced,
        opacity: f32,
        values: Option<&FunctionValues>,
        view: &H4FlareView<'_>,
        input: H4FlareInput,
    ) -> Option<H4FlareParameters> {
        let FlarePlaced {
            scale,
            tint,
            position,
            forward,
            center,
        } = placed;
        let flare = self;
        let H4FlareInput { time: clock, age, object_attached, .. } = input;
        let to_flare: [f32; 3] = std::array::from_fn(|axis| position[axis] - view.eye[axis]);
        let depth = dot(view.forward, to_flare);
        let to_center: [f32; 3] =
            std::array::from_fn(|axis| 2.0 * (view.forward[axis] * depth - to_flare[axis]));
        let to_eye = unit_unless_under_micro(to_flare.map(|axis| -axis));
        let mut brightness = 1.0;
        let [near, far] = flare.far_fade;
        if near != far {
            brightness *= ((depth - far) / (near - far)).clamp(0.0, 1.0);
        }
        let [begin, end] = flare.near_fade;
        if begin != end && depth < end {
            brightness *= ((depth - begin) / (end - begin)).clamp(0.0, 1.0);
        }
        let angle = dot(forward, to_eye).clamp(-1.0, 1.0).acos();
        brightness *= flare.rules.cone.share(flare.falloff, flare.cutoff, angle);
        brightness *= opacity;
        if let Some(function) = &flare.time_brightness {
            brightness *= function.evaluate(clock, 0.0);
        }
        if let Some(function) = &flare.age_brightness {
            brightness *= function.evaluate(age, 0.0);
        }
        if brightness <= 0.0 {
            return None;
        }
        let frame = view.frame();
        let mut corona = corona_rotation(
            flare.rotation_function,
            flare.rotation_scale,
            position,
            forward,
            &frame,
        );
        let mut tint3 = [1.0; 3];
        for (curve, input) in [(&flare.time_color, clock), (&flare.age_color, age)] {
            if let Some(curve) = curve {
                // Named inputs, when the emitter has an owner, override the clock.
                let color = curve.at(input, object_attached, values);
                tint3 = std::array::from_fn(|channel| tint3[channel] * color[channel]);
            }
        }
        if let Some(function) = &flare.time_rotation {
            corona += PI * function.evaluate(clock, 0.0);
        }
        if let Some(function) = &flare.age_rotation {
            corona += PI * function.evaluate(age, 0.0);
        }
        let mut input = scale;
        if reflection.flags.proximity_input {
            let from_center = (center[0] * center[0] + center[1] * center[1]).sqrt();
            input *= ((std::f32::consts::SQRT_2 - from_center) / std::f32::consts::SQRT_2)
                .clamp(0.0, 1.0);
        }
        let reflected = reflection.brightness.evaluate(input, 0.0) * brightness;
        // The marker matrix's scale: the object's, 1.
        let mut radius = reflection.radius.evaluate(input, 0.0);
        let mut color = match &reflection.color {
            H4ReflectionColor::Curve(curve) => {
                let color = curve.evaluate_color(input, 0.0);
                [color.red, color.green, color.blue]
            }
            H4ReflectionColor::Constant(color) => *color,
        };
        let scale = [
            reflection.scale[0].evaluate(input, 0.0),
            reflection.scale[1].evaluate(input, 0.0),
        ];
        if reflected <= 0.0 || radius <= 0.0 {
            return None;
        }
        let mut rotation = reflection.rotation_offset.to_radians() + corona;
        color = std::array::from_fn(|channel| color[channel] * tint3[channel]);
        if !reflection.flags.ignore_external_color {
            color = std::array::from_fn(|channel| color[channel] * tint[channel]);
        }
        if reflection.flags.rotate_from_center {
            rotation += screen_angle(to_flare, &frame);
        }
        if reflection.flags.radius_by_occlusion {
            radius *= flare.rules.occluded_radius(opacity);
        }
        if reflection.flags.radius_by_distance {
            radius *= depth;
        }
        Some(H4FlareParameters {
            brightness: reflected,
            rotation,
            radius,
            scale,
            position: std::array::from_fn(|axis| {
                position[axis] + to_center[axis] * reflection.axis_offset
            }),
            color,
        })
    }

    /// `lens_flare_render_occlusion` (X360 0x83AE82E0): the occlusion
    /// reflection's quad facing the eye, sized by the inner share, pushed
    /// along the offset direction; none for a flare that tests nothing or
    /// shows nothing to test.
    pub fn occlusion_patch(
        &self,
        input: H4FlareInput,
        values: Option<&FunctionValues>,
        view: &H4FlareView<'_>,
    ) -> Option<H4OcclusionPatch> {
        let flare = self;
        if flare.flags.no_occlusion_test || flare.flags.first_person_only {
            return None;
        }
        let placed = input.project(view)?;
        let FlarePlaced { position, forward, .. } = placed;
        let depth = dot(
            view.forward,
            std::array::from_fn(|axis| position[axis] - view.eye[axis]),
        );
        let opacity = transition_function_evaluate(flare.falloff_function, 1.0);
        // Past the last, the last.
        let reflection = flare
            .occlusion_reflection
            .and_then(|at| flare.reflections.get(at))
            .or(flare.reflections.last())?;
        let parameters = self.parameters(reflection, placed, opacity, values, view, input)?;
        let rule = flare.rules.occlusion_box;
        let stretch = if rule.keeps_aspect { reflection.aspect } else { [1.0; 2] };
        // `LensFlareProjectBillboard` at radius 1: the half size in pixels,
        // before the projection's own scale.
        let half = [
            0.5 * view.viewport[0] * stretch[0] / depth,
            0.5 * view.viewport[1] * stretch[1] / depth,
        ];
        let across = ((2.0 * half[0] + 2.0 * half[1]) / OCCLUSION_PIXELS).clamp(0.0, 1.0);
        let share = if rule.always_simple || flare.flags.simple_occlusion_box {
            flare.inner_scale
        } else {
            flare.inner_scale + (1.0 - flare.inner_scale) * (1.0 - across)
        };
        let radius = parameters.radius * share;
        let half = [
            (half[0] * radius).min(view.viewport[0] / 2.0),
            (half[1] * radius).min(view.viewport[1] / 2.0),
        ];
        let expected = (2.5 * 2.0 * half[0] * 2.0 * half[1]).max(1.0);
        // The quad's own frame: facing the eye, upright on the screen, turned
        // counterclockwise by the flare's rotation when it asks (H3 Sapien
        // 0x140838810, H4 Sapien 0x140C2AC80).
        let (sine, cosine) = if rule.always_turned || flare.flags.rotate_occlusion_box {
            parameters.rotation.sin_cos()
        } else {
            (0.0, 1.0)
        };
        let toward_viewer =
            unit_unless_under_micro(std::array::from_fn(|axis| view.eye[axis] - position[axis]));
        let offset = match flare.offset_direction {
            OcclusionOffset::TowardViewer => toward_viewer,
            OcclusionOffset::MarkerForward => forward,
            OcclusionOffset::None => [0.0; 3],
        };
        let corners =
            [[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]].map(|[x, y]: [f32; 2]| {
                let (x, y) = (x * radius * stretch[0], y * radius * stretch[1]);
                let (x, y) = (x * cosine - y * sine, x * sine + y * cosine);
                std::array::from_fn(|axis| {
                    position[axis]
                        + view.right[axis] * x
                        + view.up[axis] * y
                        + offset[axis] * flare.occlusion_offset
                })
            });
        Some(H4OcclusionPatch { corners, expected })
    }
}

impl H4FlareAt {
    pub fn occlusion_patch(
        &self,
        values: Option<&FunctionValues>,
        change_colors: &[[f32; 3]; 4],
        bones: Option<&[[f32; 4]]>,
        view: &H4FlareView<'_>,
        time: f32,
    ) -> Option<H4OcclusionPatch> {
        self.flare.occlusion_patch(self.input(values, change_colors, bones, time), values, view)
    }

    /// `lens_flares_render`' share of the patch seen, from the samples that
    /// passed; 1 for a flare that tests nothing.
    #[cfg(any(test, feature = "test-support"))]
    pub fn visibility(&self, passed: Option<(f32, f32)>) -> f32 {
        if self.flare.flags.no_occlusion_test {
            return 1.0;
        }
        let Some((passed, expected)) = passed else {
            return 0.0;
        };
        let passed = if passed > 0.0 && passed < FEWEST_SAMPLES {
            FEWEST_SAMPLES
        } else {
            passed
        };
        passed / expected.max(FEWEST_SAMPLES)
    }

    /// `lens_flare_render_internal`'s reflections at `visibility`, none below
    /// the least visible share.
    #[cfg(any(test, feature = "test-support"))]
    pub fn draws(
        &self,
        values: Option<&FunctionValues>,
        change_colors: &[[f32; 3]; 4],
        bones: Option<&[[f32; 4]]>,
        view: &H4FlareView<'_>,
        time: f32,
        visibility: f32,
    ) -> Vec<H4FlareDraw> {
        let flare = &*self.flare;
        if visibility <= MINIMUM_VISIBLE || flare.flags.first_person_only {
            return Vec::new();
        }
        let input = self.input(values, change_colors, bones, time);
        let rule = flare.occlusion_rule();
        flare
            .reflections
            .iter()
            .enumerate()
            .filter_map(|(at, reflection)| {
                let opacity = (0..rule.steps(at))
                    .fold(visibility, |opacity, _| transition_function_evaluate(rule.falloff_function, opacity));
                if opacity <= SMALLEST {
                    return None;
                }
                flare.draw(reflection, opacity, input, values, view)
            })
            .collect()
    }

    /// The rule OF-H4's GPU resolve follows for this flare.
    pub fn occlusion_rule(&self) -> H4OcclusionRule {
        self.flare.occlusion_rule()
    }

    pub fn reflection_count(&self) -> usize {
        self.flare.reflections.len()
    }

    /// Reflection `reflection`'s image, by `images` place.
    pub fn reflection_image(&self, reflection: usize) -> Option<usize> {
        self.flare.reflection_image(reflection)
    }

    /// `lens_flare_render_internal`'s reflections at opacity 1, each by its
    /// place (OF-H4: the GPU applies the opacity chain; `object_flares::occluded`
    /// is its CPU twin, gated against `draws`).
    pub fn reflection_draws(
        &self,
        values: Option<&FunctionValues>,
        change_colors: &[[f32; 3]; 4],
        bones: Option<&[[f32; 4]]>,
        view: &H4FlareView<'_>,
        time: f32,
    ) -> Vec<H4ReflectionDraw> {
        self.flare.reflection_draws(self.input(values, change_colors, bones, time), values, view)
    }
}

impl H4LensFlare {
    /// The object functions its color curves name, empty for a curve that
    /// names none.
    pub fn color_inputs(&self) -> impl Iterator<Item = &str> {
        [&self.time_color, &self.age_color].into_iter().flatten().map(|curve| curve.input.as_str())
    }

    /// Whether its own curves change what it draws with time alone:
    /// `object_attached` lets an object function run its colors instead
    /// ([`H4FlareInput::object_attached`]), and `ages` that its age runs with
    /// the clock, as a light's flare's does.
    pub fn animates(&self, object_attached: bool, ages: bool) -> bool {
        let moving = |function: &Option<Arc<TagFunction>>| function.as_ref().is_some_and(|function| function.as_constant().is_none());
        let tinting = |curve: &Option<FlareColorCurve>| curve.as_ref().is_some_and(|curve| curve.runs_on_the_clock(object_attached));
        moving(&self.time_brightness)
            || moving(&self.time_rotation)
            || tinting(&self.time_color)
            || ages && (moving(&self.age_brightness) || moving(&self.age_rotation) || tinting(&self.age_color))
    }

    pub fn occlusion_rule(&self) -> H4OcclusionRule {
        H4OcclusionRule {
            falloff_function: self.falloff_function,
            feedback: !self.flags.no_opacity_feedback,
            transitions: self.rules.transitions,
            tests: !self.flags.no_occlusion_test,
        }
    }

    pub fn reflection_image(&self, reflection: usize) -> Option<usize> {
        self.reflections.get(reflection).map(|reflection| reflection.image)
    }

    /// The draws at opacity 1. The resolve applies occlusion to each reflection.
    pub fn reflection_draws(
        &self,
        input: H4FlareInput,
        values: Option<&FunctionValues>,
        view: &H4FlareView<'_>,
    ) -> Vec<H4ReflectionDraw> {
        (0..self.reflections.len()).filter_map(|at| self.reflection_draw(at, input, values, view)).collect()
    }

    /// Reflection `at`'s draw at opacity 1, one of [`Self::reflection_draws`];
    /// none when it has nothing to draw from this view.
    pub fn reflection_draw(
        &self,
        at: usize,
        input: H4FlareInput,
        values: Option<&FunctionValues>,
        view: &H4FlareView<'_>,
    ) -> Option<H4ReflectionDraw> {
        let reflection = self.reflections.get(at).filter(|_| !self.flags.first_person_only)?;
        Some(H4ReflectionDraw {
            reflection: at,
            radius_scalings: if reflection.flags.radius_by_occlusion { self.rules.radius_scalings } else { 0 },
            draw: self.draw(reflection, 1.0, input, values, view)?,
        })
    }

    /// `lens_flare_render_internal`'s constants for `reflection` at `opacity`.
    fn draw(
        &self,
        reflection: &H4Reflection,
        opacity: f32,
        input: H4FlareInput,
        values: Option<&FunctionValues>,
        view: &H4FlareView<'_>,
    ) -> Option<H4FlareDraw> {
        let placed = input.project(view)?;
        let center = placed.center;
        let parameters = self.parameters(reflection, placed, opacity, values, view, input)?;
        let (spot, focal) = (view.project)(parameters.position)?;
        let depth = dot(
            view.forward,
            std::array::from_fn(|axis| parameters.position[axis] - view.eye[axis]),
        );
        let size: [f32; 2] = std::array::from_fn(|axis| {
            reflection.aspect[axis] * parameters.scale[axis] * parameters.radius / depth
        });
        let (rotation, scale) = turned_quad(self.rules.quad, size, focal, parameters.rotation);
        let x = if reflection.flags.lock_x { center[0] } else { spot[0] };
        let y = if reflection.flags.lock_y { center[1] } else { spot[1] };
        let [lower, upper] = reflection.offset_bounds;
        let [r, g, b] = parameters.color;
        Some(H4FlareDraw {
            image: reflection.image,
            pass: reflection.pass,
            center_rotation: [x, y, rotation, 0.0],
            scale,
            origin_bounds: [center[0], center[1], lower, upper],
            // World-space axes (flag 0x800) are not read.
            axes: [1.0, 0.0, 0.0, 1.0],
            mirror: reflection.flags.mirror,
            modulation: [
                1.0 - reflection.modulation,
                reflection.tint_power,
                parameters.brightness,
                1.0 - reflection.modulation,
            ],
            tint: [r, g, b, 1.0],
            flip: [reflection.flags.flip_u, reflection.flags.flip_v],
        })
    }
}

/// `centerRotation.z` and `flareScale` for a quad of half size `size` at a
/// depth of 1 under the projection's `focal` scale. The pass sizes a corner
/// by the first two, turns it clockwise, then scales it by the last two: a
/// game that turns before it sizes puts the size with the focal scale.
fn turned_quad(quad: FlareQuad, size: [f32; 2], focal: [f32; 2], rotation: f32) -> (f32, [f32; 4]) {
    let on_screen = [size[0] * focal[0], size[1] * focal[1]];
    match quad {
        FlareQuad::SizedThenTurned => (rotation, [size[0], size[1], focal[0], focal[1]]),
        FlareQuad::TurnedThenSized => (-rotation, [1.0, 1.0, on_screen[0], on_screen[1]]),
        FlareQuad::TurnedBackThenSized => (rotation, [1.0, 1.0, on_screen[0], on_screen[1]]),
    }
}

// ---------------------------------------------------------------------------
// The flares of what a level's `structure_meta` places at its cutscene flags
// (`h4_level_flare_sources` finds the level's others).

/// The owner a `structure_meta` flag's flare carries: Halo 3's owners name
/// lights, objects and skies; a flag is none of them, so it is a "sky"
/// numbered past every sky, `attachment` its place in H4-A's list.
pub const FLAG_OWNER_SKY: u32 = u32::MAX;

/// The owner's object for a flare of an effect at a `structure_meta` flag:
/// no object.
pub const FLAG_OWNER_OBJECT: u32 = u32::MAX;

/// G-FL: the `lens_flare` parts of the effects `structure_meta` places at its
/// cutscene flags (H4-A's `Halo4LevelAssembly::effects`), added to
/// `flares`: each part of the effect's first event (`read_effect_flare_parts`,
/// Halo 3's `effect_generate_lens_flares` rule, `[inferred for Halo 4]`) at
/// its flag facing the flag's forward (an effect at a point has no markers:
/// every location is its origin `[inferred]`), scaled `1 − falloff(0)` when
/// its event lasts.
pub fn halo4_effect_flag_flares(flares: &mut Halo3Flares, effects: &[Halo4AttachedAtFlag], p: &BackendTags) {
    use crate::render::render_lens_flares::{effect_flare_scale, read_effect_flare_parts};
    for (place, flag) in effects.iter().enumerate() {
        if flag.tag.group != Some(u32::from_be_bytes(*b"effe")) {
            continue;
        }
        let parts = match p.read_tag("effect", &flag.tag.path) {
            Ok(file) => read_effect_flare_parts(&file.root(), SimRules::of_game(Some(p.game()))),
            Err(error) => {
                flares.warnings.push(format!("effect {}: {error}", flag.tag.path));
                continue;
            }
        };
        for (part_index, part) in parts.iter().enumerate() {
            let Some(tag) = flares.tag(p, &part.flare.path) else { continue };
            let scale = effect_flare_scale(flares.tags[tag as usize].falloff, part.lasts);
            if scale <= 0.0 {
                continue;
            }
            flares.sources.push(FlareSource {
                owner: FlareOwner::Effect { object: FLAG_OWNER_OBJECT, attachment: place as u32, part: part_index as u32 },
                tag,
                position: flag.position,
                forward: cone_forward(flag.facing),
                tint: [1.0; 3],
                scale,
                sky_follow: None,
                live: None,
                functions: None,
            });
        }
    }
}

/// For tests: a tested Halo 4 flare with no reflections, fades or curves.
#[cfg(any(test, feature = "test-support"))]
pub fn bare_flare() -> H4LensFlare {
    use crate::effects::lens_flares::{CoronaRotation, FlareRules};
    H4LensFlare {
        rules: &FlareRules::HALO4,
        flags: crate::effects::lens_flares_halo4::H4FlareFlags {
            rotate_occlusion_box: false,
            no_occlusion_test: false,
            first_person_only: false,
            simple_occlusion_box: false,
            no_opacity_feedback: false,
            autofades: true,
        },
        falloff: 0.0,
        cutoff: 0.0,
        near_fade: [0.0; 2],
        far_fade: [0.0; 2],
        occlusion_reflection: None,
        occlusion_offset: 0.0,
        offset_direction: OcclusionOffset::None,
        inner_scale: 0.0,
        falloff_function: 0,
        rotation_function: CoronaRotation::None,
        rotation_scale: 0.0,
        time_brightness: None,
        age_brightness: None,
        time_rotation: None,
        age_rotation: None,
        time_color: None,
        age_color: None,
        reflections: Vec::new(),
        images: Vec::new(),
    }
}

/// For tests: a white reflection of a flare's first map, a unit in radius
/// and at full brightness, that shows its map twice over (no modulation).
#[cfg(any(test, feature = "test-support"))]
pub fn bare_reflection() -> H4Reflection {
    use crate::effects::lens_flares::{FlareCurve, FlarePass};
    H4Reflection {
        flags: crate::effects::lens_flares_halo4::H4ReflectionFlags {
            rotate_from_center: false,
            radius_by_distance: false,
            radius_by_occlusion: false,
            ignore_external_color: false,
            lock_x: false,
            lock_y: false,
            proximity_input: false,
            mirror: false,
            flip_u: false,
            flip_v: false,
        },
        pass: FlarePass::Upright,
        image: 0,
        aspect: [1.0; 2],
        rotation_offset: 0.0,
        axis_offset: 0.0,
        offset_bounds: [0.0; 2],
        radius: FlareCurve::Bounds([1.0; 2]),
        scale: [FlareCurve::Bounds([1.0; 2]), FlareCurve::Bounds([1.0; 2])],
        brightness: FlareCurve::Fraction([1.0; 2]),
        color: H4ReflectionColor::Constant([1.0; 3]),
        modulation: 0.0,
        tint_power: 4.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effect_age_fades_only_the_packed_external_tint() {
        let forward = [1.0, 0.0, 0.0];
        let view = H4FlareView {
            eye: [0.0; 3], forward, right: [0.0, -1.0, 0.0], up: [0.0, 0.0, 1.0],
            viewport: [128.0, 128.0], project: &|_| Some(([0.0; 2], [1.0; 2])),
        };
        let input = H4FlareInput {
            position: [10.0, 0.0, 0.0], forward, scale: 1.0, tint: [1.0, 0.5, 0.25],
            time: 12.0, age: 0.5, object_attached: false, effect_autofades: Some(true),
        };
        let faded = input.project(&view).unwrap();
        let fixed = H4FlareInput { effect_autofades: Some(false), ..input }.project(&view).unwrap();
        assert_eq!(faded.tint, [127.0, 63.0, 31.0].map(|byte| byte / 255.0));
        assert_eq!(fixed.tint, [255.0, 127.0, 63.0].map(|byte| byte / 255.0));
        assert_eq!((faded.position, faded.scale), (fixed.position, fixed.scale));
        // A light's or an attachment's flare: the same bytes, the fraction
        // dropped (0.5 is 127, not 128), and no fade for its age.
        for object_attached in [false, true] {
            let other = H4FlareInput { effect_autofades: None, object_attached, ..input }.project(&view).unwrap();
            assert_eq!(other.tint, fixed.tint);
        }
        // A colour past 1 is divided by its brightest channel, the scale
        // taking the rest, before the bytes.
        let bright = H4FlareInput { effect_autofades: None, tint: [2.0, 1.0, 0.0], ..input }.project(&view).unwrap();
        assert_eq!((bright.tint, bright.scale), ([255.0, 127.0, 0.0].map(|byte| byte / 255.0), 2.0));
    }

    /// A flare with nothing to draw, at the origin: enough for the arithmetic
    /// that reads only its flags.
    pub(super) fn bare_flare_at() -> H4FlareAt {
        H4FlareAt {
            object: 0,
            node: 0,
            position: [0.0; 3],
            forward: [1.0, 0.0, 0.0],
            only_under: None,
            scale_by: String::new(),
            secondary_by: String::new(),
            change_color: None,
            flare: Arc::new(bare_flare()),
        }
    }

    #[test]
    fn visibility_counts_a_glimpse_as_ten_samples_and_expects_at_least_ten() {
        let at = bare_flare_at();
        assert_eq!(at.visibility(Some((5.0, 100.0))), 0.1);
        assert_eq!(at.visibility(Some((0.0, 100.0))), 0.0);
        assert_eq!(at.visibility(Some((20.0, 3.0))), 2.0);
        assert_eq!(at.visibility(None), 0.0, "no patch, nothing seen");
        let mut untested = (*at.flare).clone();
        untested.flags.no_occlusion_test = true;
        let untested = H4FlareAt {
            flare: Arc::new(untested),
            ..at
        };
        assert_eq!(untested.visibility(None), 1.0);
    }

    /// The tag's occlusion index still names its reflection once an earlier one
    /// is left out, names none when its own was, and stays past the end past it.
    #[test]
    fn the_occlusion_index_follows_its_reflection_past_those_left_out() {
        let kept = [None, Some(0), Some(1)];
        assert_eq!(crate::effects::lens_flares_halo4::kept_reflection(&kept, 2), Some(1));
        assert_eq!(crate::effects::lens_flares_halo4::kept_reflection(&kept, 0), None);
        assert_eq!(crate::effects::lens_flares_halo4::kept_reflection(&kept, -3), None);
        assert_eq!(crate::effects::lens_flares_halo4::kept_reflection(&kept, 7), Some(usize::MAX));
    }
}
