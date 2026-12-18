//! A flare's parameters for a frame: its view, occlusion and reflections.

use crate::effects::lens_flares_halo4::{
    H4FlareAt, H4FlareDraw, H4FlareView, H4OcclusionPatch, H4OcclusionRule, H4Reflection,
    H4ReflectionColor, H4ReflectionDraw, OCCLUSION_PIXELS, SMALLEST,
};
#[cfg(any(test, feature = "test-support"))]
use crate::effects::lens_flares_halo4::{FEWEST_SAMPLES, MINIMUM_VISIBLE};
use crate::effects::lens_flares::corona_rotation;
use crate::objects::object_functions::{FunctionValues, object_value};
use crate::effects::lens_flares::OcclusionOffset;
use blam_tags::math::real_math::{dot, unit_unless_under_micro};
use crate::render::render_view::posed_on;
use blam_tags::TagFunction;
use blam_tags::math::periodic_functions::transition_function_evaluate;
use std::f32::consts::PI;
use std::sync::Arc;
use crate::game::game_rules::SimRules;
use crate::objects::lights::Halo3Lights;
use crate::objects::object_placement::LevelObjects;
use crate::render::render_lens_flares::{FlareOwner, FlareSource, Halo3FlareTag, Halo3Flares, halo3_flare_sources};
use crate::render::render_lens_flares_reach::{FlareRide, push_object_light_flares, reach_flare_tag_at};
use crate::scenario::scenario_level_assembly_halo4::{Halo4AttachedAtFlag, cone_forward};
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::BackendTags;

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

impl H4FlareAt {
    pub fn inputs(&self) -> impl Iterator<Item = &str> {
        let flare = &self.flare;
        let curves = [&flare.time_color, &flare.age_color]
            .into_iter()
            .flatten()
            .map(|curve| curve.input.as_str());
        [self.scale_by.as_str(), self.secondary_by.as_str()]
            .into_iter()
            .chain(curves)
    }

    pub fn animates(&self) -> bool {
        let flare = &self.flare;
        let moving = |function: &Option<Arc<TagFunction>>| {
            function
                .as_ref()
                .is_some_and(|function| function.as_constant().is_none())
        };
        moving(&flare.time_brightness)
            || moving(&flare.time_rotation)
            || flare
                .time_color
                .as_ref()
                .is_some_and(|curve| curve.runs_on_the_clock(true))
    }

    /// `render_object_attachments`' `lens` and `lens_flares_create_internal`
    /// (X360 0x83AE7FC8): the scale both attachment functions give it, and
    /// the tint, brought down to at most 1 with the excess taken into the
    /// scale. None while the scale is off.
    fn created(
        &self,
        values: Option<&FunctionValues>,
        change_colors: &[[f32; 3]; 4],
    ) -> Option<(f32, [f32; 3])> {
        let mut scale =
            object_value(values, &self.scale_by) * object_value(values, &self.secondary_by);
        if scale <= 0.0 {
            return None;
        }
        let mut tint = self
            .change_color
            .and_then(|channel| change_colors.get(channel))
            .copied()
            .unwrap_or([1.0; 3]);
        let most = tint.iter().copied().fold(0.0, f32::max);
        if most > 1.0 {
            tint = tint.map(|channel| channel / most);
            scale *= most;
        }
        // `pixel32`: the tint is stored as bytes.
        Some((
            scale,
            tint.map(|channel| (channel.clamp(0.0, 1.0) * 255.0).round() / 255.0),
        ))
    }

    /// `LensFlareEvaluateParameters` (X360 0x83AE9730) for `reflection`, at
    /// visibility `opacity`, the flare's centre at `placed.center` on screen.
    fn parameters(
        &self,
        reflection: &H4Reflection,
        placed: FlarePlaced,
        opacity: f32,
        values: Option<&FunctionValues>,
        view: &H4FlareView<'_>,
        time: f32,
    ) -> Option<H4FlareParameters> {
        let FlarePlaced {
            scale,
            tint,
            position,
            forward,
            center,
        } = placed;
        let flare = &*self.flare;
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
        if flare.cutoff > SMALLEST {
            let angle = dot(forward, to_eye).clamp(-1.0, 1.0).acos();
            if angle > flare.cutoff {
                brightness = 0.0;
            } else if flare.cutoff > flare.falloff {
                brightness *= 1.0
                    - ((angle - flare.falloff) / (flare.cutoff - flare.falloff)).clamp(0.0, 1.0);
            }
        }
        brightness *= opacity;
        // `CurrentDissolveAmount`: game time. An unsynchronized flare's own
        // offset (a checksum of its slot) is not reproduced.
        let clock = time;
        let age = 0.0;
        if let Some(function) = &flare.time_brightness {
            brightness *= function.evaluate(clock, 0.0);
        }
        if let Some(function) = &flare.age_brightness {
            brightness *= function.evaluate(age, 0.0);
        }
        if brightness <= 0.0 {
            return None;
        }
        let mut corona = corona_rotation(
            flare.rotation_function,
            flare.rotation_scale,
            position,
            forward,
            &view.frame(),
        );
        let left = view.right.map(|axis| -axis);
        // [inferred, as Halo 3's: the projection's +56, +68 and +80 are its
        // forward, left and up.]
        let screen_angle = dot(to_flare, view.forward).atan2(dot(to_flare, left));
        let mut tint3 = [1.0; 3];
        for (curve, input) in [(&flare.time_color, clock), (&flare.age_color, age)] {
            if let Some(curve) = curve {
                // Every Halo 4 flare is an object's attachment.
                let color = curve.at(input, true, values);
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
            rotation += screen_angle;
        }
        if reflection.flags.radius_by_occlusion {
            radius *= (opacity * 0.5 + 0.5).clamp(0.0, 1.0);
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

    fn placed(&self, bones: Option<&[[f32; 4]]>) -> ([f32; 3], [f32; 3]) {
        let (position, forward) = posed_on(self.node, self.position, self.forward, bones);
        (position, unit_unless_under_micro(forward))
    }

    /// `lens_flare_render_occlusion` (X360 0x83AE82E0): the occlusion
    /// reflection's quad facing the eye, sized by the inner share, pushed
    /// along the offset direction; none for a flare that tests nothing or
    /// shows nothing to test.
    pub fn occlusion_patch(
        &self,
        values: Option<&FunctionValues>,
        change_colors: &[[f32; 3]; 4],
        bones: Option<&[[f32; 4]]>,
        view: &H4FlareView<'_>,
        time: f32,
    ) -> Option<H4OcclusionPatch> {
        let flare = &*self.flare;
        if flare.flags.no_occlusion_test || flare.flags.first_person_only {
            return None;
        }
        let (scale, tint) = self.created(values, change_colors)?;
        let (position, forward) = self.placed(bones);
        let (center, _) = (view.project)(position)?;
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
        let placed = FlarePlaced {
            scale,
            tint,
            position,
            forward,
            center,
        };
        let parameters = self.parameters(reflection, placed, opacity, values, view, time)?;
        // `LensFlareProjectBillboard` at radius 1: the half size in pixels,
        // before the projection's own scale.
        let half = [
            0.5 * view.viewport[0] / depth,
            0.5 * view.viewport[1] / depth,
        ];
        let across = ((2.0 * half[0] + 2.0 * half[1]) / OCCLUSION_PIXELS).clamp(0.0, 1.0);
        let share = if flare.flags.simple_occlusion_box {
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
        // by the flare's rotation when it asks.
        let (sine, cosine) = if flare.flags.rotate_occlusion_box {
            parameters.rotation.sin_cos()
        } else {
            (0.0, 1.0)
        };
        let left = view.right.map(|axis| -axis);
        let toward_viewer =
            unit_unless_under_micro(std::array::from_fn(|axis| view.eye[axis] - position[axis]));
        let offset = match flare.offset_direction {
            OcclusionOffset::TowardViewer => toward_viewer,
            OcclusionOffset::MarkerForward => forward,
            OcclusionOffset::None => [0.0; 3],
        };
        let corners =
            [[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]].map(|[x, y]: [f32; 2]| {
                let (x, y) = (x * radius, y * radius);
                let (x, y) = (x * cosine - y * sine, x * sine + y * cosine);
                std::array::from_fn(|axis| {
                    position[axis]
                        + left[axis] * x
                        + view.up[axis] * y
                        + offset[axis] * flare.occlusion_offset
                })
            });
        Some(H4OcclusionPatch { corners, expected })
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
        let Some((scale, tint)) = self.created(values, change_colors) else {
            return Vec::new();
        };
        let (position, forward) = self.placed(bones);
        let mut draws = Vec::new();
        let mut opacity = visibility;
        for reflection in &flare.reflections {
            // Each reflection eases the last one's opacity, unless the flare
            // turns that feedback off.
            let from = if flare.flags.no_opacity_feedback {
                visibility
            } else {
                opacity
            };
            opacity = transition_function_evaluate(flare.falloff_function, from);
            if opacity <= SMALLEST {
                continue;
            }
            let Some((center, _)) = (view.project)(position) else {
                continue;
            };
            let placed = FlarePlaced {
                scale,
                tint,
                position,
                forward,
                center,
            };
            let Some(parameters) = self.parameters(reflection, placed, opacity, values, view, time)
            else {
                continue;
            };
            let Some((at, focal)) = (view.project)(parameters.position) else {
                continue;
            };
            let depth = dot(
                view.forward,
                std::array::from_fn(|axis| parameters.position[axis] - view.eye[axis]),
            );
            let size = [
                reflection.aspect[0] * parameters.scale[0] * parameters.radius / depth,
                reflection.aspect[1] * parameters.scale[1] * parameters.radius / depth,
            ];
            let x = if reflection.flags.lock_x {
                center[0]
            } else {
                at[0]
            };
            let y = if reflection.flags.lock_y {
                center[1]
            } else {
                at[1]
            };
            let [lower, upper] = reflection.offset_bounds;
            let [r, g, b] = parameters.color;
            draws.push(H4FlareDraw {
                image: reflection.image,
                center_rotation: [x, y, parameters.rotation, 0.0],
                scale: [size[0], size[1], focal[0], focal[1]],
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
            });
        }
        draws
    }

    /// The rule OF-H4's GPU resolve follows for this flare.
    pub fn occlusion_rule(&self) -> H4OcclusionRule {
        let flags = self.flare.flags;
        H4OcclusionRule {
            falloff_function: self.flare.falloff_function,
            feedback: !flags.no_opacity_feedback,
            tests: !flags.no_occlusion_test,
        }
    }

    pub fn reflection_count(&self) -> usize {
        self.flare.reflections.len()
    }

    /// Reflection `reflection`'s image, by `images` place.
    pub fn reflection_image(&self, reflection: usize) -> Option<usize> {
        self.flare
            .reflections
            .get(reflection)
            .map(|reflection| reflection.image)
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
        let flare = &*self.flare;
        if flare.flags.first_person_only {
            return Vec::new();
        }
        let Some((scale, tint)) = self.created(values, change_colors) else {
            return Vec::new();
        };
        let (position, forward) = self.placed(bones);
        let Some((center, _)) = (view.project)(position) else {
            return Vec::new();
        };
        let placed = FlarePlaced {
            scale,
            tint,
            position,
            forward,
            center,
        };
        flare
            .reflections
            .iter()
            .enumerate()
            .filter_map(|(at, reflection)| {
                let parameters = self.parameters(reflection, placed, 1.0, values, view, time)?;
                let (spot, focal) = (view.project)(parameters.position)?;
                let depth = dot(
                    view.forward,
                    std::array::from_fn(|axis| parameters.position[axis] - view.eye[axis]),
                );
                let size = [
                    reflection.aspect[0] * parameters.scale[0] * parameters.radius / depth,
                    reflection.aspect[1] * parameters.scale[1] * parameters.radius / depth,
                ];
                let x = if reflection.flags.lock_x {
                    center[0]
                } else {
                    spot[0]
                };
                let y = if reflection.flags.lock_y {
                    center[1]
                } else {
                    spot[1]
                };
                let [lower, upper] = reflection.offset_bounds;
                let [r, g, b] = parameters.color;
                Some(H4ReflectionDraw {
                    reflection: at,
                    radius_by_occlusion: reflection.flags.radius_by_occlusion,
                    draw: H4FlareDraw {
                        image: reflection.image,
                        center_rotation: [x, y, parameters.rotation, 0.0],
                        scale: [size[0], size[1], focal[0], focal[1]],
                        origin_bounds: [center[0], center[1], lower, upper],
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
                    },
                })
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// A level's flares (from Baboon's Halo 4 level flares, which draw them):
// Halo 4's lens flares in a level (stage 17, [`H4Slot::Flares`]), through
// Halo 3's flare layer as Reach draws it (`reach::flares::ReachFlares`: the
// occlusion resolve, a texel per flare, and reflection 0's draw).
//
// The sources:
//
// - the `structure_meta` `attached lens flares` at their cutscene flags
//   (`CopyMarkers`, M `0x140162460`; H4-A's
//   `Halo4LevelAssembly::lens_flares`), facing the flag's forward
//   ([`super::light_cones::cone_forward`]);
// - objects' and the sky's `lens_flare` attachments and the `lens_flare`
//   parts of the effects objects' attachments start (G-FL), as Halo 3's
//   `halo3_flare_sources` finds them `[inferred for Halo 4]`.
//
// The tag is read as Reach's ([`reach_flare_tag`](crate::render::render_lens_flares_reach::reach_flare_tag)): Halo 4's reflections
// keep Reach's `radius curve` and `brightness curve` (taken at scale 1), and
// its occlusion box grows from the real `occlusion inner radius scale`
// toward the whole flare as the flare shrinks on screen unless `use simple
// occlusion box test` (`lens_flare_render_internal`, MCC `0x1408CF390`, as
// the GL preview's `h4::flares` reads it: `inner + (1 − inner)(1 −
// saturate((w + h) / 600))`, the same rule). Halo 4 names the reflection's
// own map `bitmap override` where Halo 3 says `bitmapOverride`.
//
// The draw adds `brightness × exposure` into the lit target, its exposure
// the executor's header (`scene.constants.view.exposure`), which the compose
// sets to the level's `E/8` at the starting camera fx (the scene's
// constants are fixed for a load: a camera moving between camera fx keeps
// that exposure on its flares) `[deviation, named]`.
//
// Not drawn here (the GL preview's `h4::flares` has them for objects):
// reflections past the first, explicit shader 46's own pixel rule, the
// near/far fades and the falloff/cutoff cone, the time and age functions.

/// The owner a `structure_meta` flag's flare carries: Halo 3's owners name
/// lights, objects and skies; a flag is none of them, so it is a "sky"
/// numbered past every sky, `attachment` its place in H4-A's list.
pub const FLAG_OWNER_SKY: u32 = u32::MAX;

/// A `lens_flare` tag as Halo 3's flare layer draws it, Halo 4's fields in
/// place of Halo 3's (module doc).
pub fn halo4_flare_tag(path: &str, root: &blam_tags::TagStruct<'_>) -> Halo3FlareTag {
    halo4_flare_tag_at(path, root, 1.0)
}

/// [`halo4_flare_tag`] with the curves taken at `scale`.
pub fn halo4_flare_tag_at(path: &str, root: &blam_tags::TagStruct<'_>, scale: f32) -> Halo3FlareTag {
    let mut tag = reach_flare_tag_at(path, root, scale);
    let reflection = root.field("reflections").and_then(|f| f.as_block()).and_then(|b| b.iter().next());
    if let Some(own) = reflection.and_then(|r| r.read_tag_ref_path("bitmap override")).filter(|p| !p.is_empty()) {
        tag.bitmap = Some(own);
    }
    tag
}

/// The source for one flag's flare (tag `tag` in the table).
pub fn flag_source(flag: &Halo4AttachedAtFlag, place: u32, tag: u32) -> FlareSource {
    FlareSource {
        owner: FlareOwner::Sky { sky: FLAG_OWNER_SKY, attachment: place },
        tag,
        position: flag.position,
        forward: cone_forward(flag.facing),
        tint: [1.0; 3],
        scale: 1.0,
    }
}

/// The level's flares: objects' and the sky's attachments (re-read as Halo
/// 4's), each `structure_meta` flag's, then the `light`s objects attach
/// ([`h4_object_light_flares`]); and per source what it rides (`None` but
/// for an object's light); `sim` the kit's simulation rules.
///
/// [`h4_object_light_flares`]: crate::objects::object_lights_halo4::h4_object_light_flares
pub fn halo4_flare_sources(
    level: &Level,
    objects: &LevelObjects,
    flags: &[Halo4AttachedAtFlag],
    p: &BackendTags,
    reader: &crate::tag_files::tag_loader::TagLoader,
    sim: &SimRules,
) -> (Halo3Flares, Vec<Option<FlareRide>>) {
    let mut flares = halo3_flare_sources(level, objects, &Halo3Lights::default(), 0.0, p, sim);
    for tag in &mut flares.tags {
        if let Ok(read) = p.read_tag("lens_flare", &tag.path) {
            *tag = halo4_flare_tag(&tag.path, &read.root());
        }
    }
    for (place, flag) in flags.iter().enumerate() {
        if flag.tag.group != Some(u32::from_be_bytes(*b"lens")) {
            continue;
        }
        let known = flares.tags.iter().position(|t| t.path.eq_ignore_ascii_case(&flag.tag.path));
        let tag = match known {
            Some(known) => known as u32,
            None => match p.read_tag("lens_flare", &flag.tag.path) {
                Ok(read) => {
                    let flare = halo4_flare_tag(&flag.tag.path, &read.root());
                    if flare.first_person_only {
                        continue;
                    }
                    flares.tags.push(flare);
                    (flares.tags.len() - 1) as u32
                }
                Err(error) => {
                    flares.warnings.push(format!("lens_flare {}: {error}", flag.tag.path));
                    continue;
                }
            },
        };
        if flares.tags.get(tag as usize).is_some_and(|t| t.first_person_only) {
            continue;
        }
        flares.sources.push(flag_source(flag, place as u32, tag));
    }
    let mut riding = Vec::new();
    push_object_light_flares(&mut flares, &mut riding, crate::objects::object_lights_halo4::h4_object_light_flares(objects, reader), p, halo4_flare_tag_at);
    (flares, riding)
}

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
            Ok(file) => read_effect_flare_parts(&file.root()),
            Err(error) => {
                flares.warnings.push(format!("effect {}: {error}", flag.tag.path));
                continue;
            }
        };
        for (part_index, part) in parts.iter().enumerate() {
            let known = flares.tags.iter().position(|t| t.path.eq_ignore_ascii_case(&part.flare.path));
            let tag = match known {
                Some(known) => known as u32,
                None => match p.read_tag("lens_flare", &part.flare.path) {
                    Ok(read) => {
                        flares.tags.push(halo4_flare_tag(&part.flare.path, &read.root()));
                        (flares.tags.len() - 1) as u32
                    }
                    Err(error) => {
                        flares.warnings.push(format!("lens_flare {}: {error}", part.flare.path));
                        continue;
                    }
                },
            };
            let Some(flare) = flares.tags.get(tag as usize) else { continue };
            if flare.first_person_only {
                continue;
            }
            let scale = effect_flare_scale(flare.falloff, part.lasts);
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
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flag's flare sits at the flag facing its forward, at scale 1, as
    /// no light and no object (the control: a turned flag faces elsewhere).
    #[test]
    fn a_flags_flare_faces_the_flag() {
        let flag = Halo4AttachedAtFlag {
            bsp: 0,
            position: [1.0, 2.0, 3.0],
            facing: [std::f32::consts::FRAC_PI_2, 0.0, 0.0],
            tag: blam_tags_definitions::runtime::TagReference { group: Some(u32::from_be_bytes(*b"lens")), path: "fx\\lens".to_owned() },
        };
        let source = flag_source(&flag, 4, 7);
        assert_eq!((source.position, source.tag, source.scale), ([1.0, 2.0, 3.0], 7, 1.0));
        assert!(source.forward[0].abs() < 1e-6 && (source.forward[1] - 1.0).abs() < 1e-6, "yaw 90° faces +y: {:?}", source.forward);
        assert_eq!(source.owner, FlareOwner::Sky { sky: FLAG_OWNER_SKY, attachment: 4 });
        let turned = flag_source(&Halo4AttachedAtFlag { facing: [0.0; 3], ..flag }, 4, 7);
        assert!((turned.forward[0] - 1.0).abs() < 1e-6);
    }

    use crate::effects::lens_flares_halo4::{H4FlareFlags, H4LensFlare};

    /// A flare with nothing to draw, at the origin: enough for the arithmetic
    /// that reads only its flags.
    fn bare_flare_at() -> H4FlareAt {
        let flare = H4LensFlare {
            flags: H4FlareFlags {
                rotate_occlusion_box: false,
                no_occlusion_test: false,
                first_person_only: false,
                simple_occlusion_box: false,
                no_opacity_feedback: false,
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
            rotation_function: crate::effects::lens_flares::CoronaRotation::None,
            rotation_scale: 0.0,
            time_brightness: None,
            age_brightness: None,
            time_rotation: None,
            age_rotation: None,
            time_color: None,
            age_color: None,
            reflections: Vec::new(),
            images: Vec::new(),
        };
        H4FlareAt {
            object: 0,
            node: 0,
            position: [0.0; 3],
            forward: [1.0, 0.0, 0.0],
            only_under: None,
            scale_by: String::new(),
            secondary_by: String::new(),
            change_color: None,
            flare: Arc::new(flare),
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
