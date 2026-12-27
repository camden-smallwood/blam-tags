//! Halo 2's lens flares (`rasterizer_lens_flares.cpp`), a level's, a light's,
//! an object's and an effect's alike: how their reflections are read, when one
//! is submitted, the sprites of one that is, and its occlusion squares.
//!
//! A flare is tested by a chain of two squares: the share of the outer one times
//! that of the inner one, if it has one, dims every reflection but those `not
//! affected by inner occlusion`.

use std::f32::consts::PI;

use blam_tags::math::real_math::{dot, plus, scaled};
use blam_tags::{TagReferenceAt, TagStruct};

use crate::effects::lens_flares::{
    FlareCamera, FlareCurve, FlareInput, FlarePass, FlareReflection, FlareSprite, FlareSquare, LensFlareDefinition, OcclusionSize,
    PictureOf, ReflectionColor, ReflectionFlags, as_byte, corona_rotation, screen_angle,
};
use crate::objects::lights_halo1::level_flare::moved_square;

/// The reflections of the `lens_flare` in `root`, whose map is `bitmap`. One
/// whose image the map does not have draws nothing (0x9373A0 refuses to bind
/// it); it is kept, as only the first of the tag's takes the corona's turn.
pub(crate) fn read_reflections(root: &TagStruct<'_>, bitmap: Option<TagReferenceAt<'_>>, picture_of: &PictureOf<'_>) -> Vec<FlareReflection> {
    root.elements("reflections")
        .into_iter()
        .map(|reflection| {
            let image = bitmap.and_then(|bitmap| picture_of(bitmap, reflection.int("bitmap index") as u16));
            let set = |option: &str| reflection.has_flag("flags", option);
            FlareReflection {
                flags: ReflectionFlags {
                    rotate_from_center: set("align rotation with screen center"),
                    radius_by_distance: set("radius NOT scaled by distance"),
                    radius_by_occlusion: set("radius scaled by occlusion factor"),
                    occluded_by_solid_objects: set("occluded by solid objects"),
                    ignore_light_color: set("ignore light color"),
                    not_affected_by_inner_occlusion: set("not affected by inner occlusion"),
                    ..ReflectionFlags::default()
                },
                pass: FlarePass::Upright,
                bitmap: None,
                image: image.map(|(image, _)| image),
                frame: None,
                aspect: [1.0; 2],
                position: reflection.real("position"),
                offset_bounds: [0.0; 2],
                rotation_offset: reflection.real("rotation offset").to_radians(),
                radius: FlareCurve::Bounds(reflection.bounds("radius")),
                scale: [FlareCurve::WHOLE, FlareCurve::WHOLE],
                brightness: FlareCurve::Fraction(reflection.bounds("brightness")),
                color: ReflectionColor::Constant(reflection.rgb("color")),
                modulation: reflection.real("modulation factor"),
                tint_power: 0.0,
            }
        })
        .collect()
}

/// A component of a direction through the submit's byte and back.
fn through_direction_byte(component: f32) -> f32 {
    f32::from(((component + 1.0) * 128.0).clamp(0.0, 255.0) as u8) / 127.5 - 1.0
}

/// A brightness or scale through the submit's byte and back.
fn through_unit_byte(value: f32) -> f32 {
    f32::from((value * 256.0).clamp(0.0, 255.0) as u8) / 255.0
}

/// Whether no reflection shows anything at a scale of 0.
fn dark_at_zero(flare: &LensFlareDefinition) -> bool {
    flare.reflections.iter().all(|reflection| reflection.brightness.evaluate(0.0, 0.0) == 0.0 || reflection.radius.evaluate(0.0, 0.0) == 0.0)
}

/// `lens_flare_submit`: it is not faded out, shows something at its scale, and
/// is nearer than its far fade.
pub(crate) fn accepts(flare: &LensFlareDefinition, input: &FlareInput, camera: &FlareCamera) -> bool {
    let [near, far] = flare.far_fade;
    input.age < 1.0 && (input.scale > 0.0 || !dark_at_zero(flare)) && (near == far || far > camera.depth_of(input.position))
}

/// The sprites of a submitted flare (`lens_flare_draw_callback`, MCC Sapien
/// 0xA98030). The shares are the outer square's times the inner's, then the
/// outer's alone.
pub(crate) fn sprites(
    flare: &LensFlareDefinition, input: &FlareInput, camera: &FlareCamera, time: f64, [share, outer]: [f32; 2], out: &mut Vec<FlareSprite>,
) {
    let frame = &camera.frame;
    let forward = input.forward.map(through_direction_byte);
    // With `scale by marker` the marker's scale takes the place of the flare's
    // own, and of its color.
    let brightness = 1.0 - input.age;
    let (external, brightness, value, radius_scale) = if flare.flags.scale_by_marker {
        ([1.0; 3], through_unit_byte(brightness), 1.0, input.light_scale)
    } else {
        (input.color, as_byte(brightness), through_unit_byte(input.scale), 1.0)
    };
    let to_flare = camera.to(input.position);
    let depth = dot(frame.forward, to_flare);
    let [near, far] = flare.far_fade;
    let mut fade = if near == far { 1.0 } else { ((depth - far) / (near - far)).clamp(0.0, 1.0) };
    let [falloff, cutoff] = flare.cones_cos;
    if falloff != cutoff {
        // The angles' cosines against the whole way to the flare, in world
        // units: the game takes no length.
        let slope = 1.0 / (falloff - cutoff);
        fade *= (-(cutoff * slope) - dot(forward, to_flare) * slope).clamp(0.0, 1.0);
    }
    let seen = brightness * fade;
    if seen <= 0.0 {
        return;
    }
    // The clock of the animations is the caller's, who knows whether every
    // flare of the tag runs on the same.
    let clock = time as f32;
    let animated = flare.brightness[0].as_ref().map_or(1.0, |curve| curve.evaluate(clock, 0.0));
    let tint = flare.color[0].as_ref().map_or([1.0; 3], |curve| {
        let color = curve.function.evaluate_color(clock, 0.0);
        [color.red, color.green, color.blue]
    });
    let axis = camera.axis_from(input.position);
    for (at, reflection) in flare.reflections.iter().enumerate() {
        // The animation leaves the reflections alone that the inner square does
        // not dim.
        let kept = reflection.flags.not_affected_by_inner_occlusion;
        let reflection_share = if kept { outer } else { share * animated };
        let alpha = reflection.brightness.evaluate(value, 0.0) * seen * reflection_share;
        let mut radius = reflection.radius.evaluate(value, 0.0) * radius_scale;
        let ReflectionColor::Constant(own) = reflection.color else {
            continue;
        };
        let Some(image) = reflection.image.filter(|_| alpha > 0.0 && radius > 0.0) else {
            continue;
        };
        if reflection.flags.radius_by_occlusion {
            radius *= flare.rules.occluded_radius(share);
        }
        if reflection.flags.radius_by_distance {
            radius *= depth;
        }
        let mut rotation = reflection.rotation_offset;
        let mut stretch = [1.0; 2];
        if at == 0 {
            rotation += corona_rotation(flare, input.position, forward, frame);
            rotation += PI * flare.turn[0].as_ref().map_or(0.0, |curve| curve.evaluate(clock, 0.0));
            stretch = flare.corona_scale;
        }
        if reflection.flags.rotate_from_center {
            rotation += screen_angle(to_flare, frame);
        }
        out.push(FlareSprite {
            center: plus(input.position, scaled(axis, reflection.position)),
            extent: stretch.map(|side| side * radius),
            rotation,
            world_axes: None,
            color: std::array::from_fn(|channel| {
                own[channel] * tint[channel] * if reflection.flags.ignore_light_color { 1.0 } else { external[channel] }
            }),
            alpha,
            image: usize::from(image),
            highlight: Some((1.0 - reflection.modulation).clamp(0.0, 1.0)),
            tint: None,
            depth_tested: reflection.flags.occluded_by_solid_objects,
            reflection: at as u16,
        });
    }
}

/// The squares `lens_flare_occlusion_callback` tests (MCC 0x92DCD0): the outer
/// one and, where the tag has an `occlusion inner radius scale`, one of that
/// share of it. A `sun` is not moved: it is tested on the far plane behind its
/// place, where only the sky leaves it uncovered.
pub(crate) fn squares(flare: &LensFlareDefinition, input: &FlareInput, camera: &FlareCamera) -> [Option<FlareSquare>; 2] {
    let OcclusionSize::Radius(radius) = flare.occlusion.size else {
        return [None; 2];
    };
    let outer = if flare.flags.scale_by_marker { radius * input.light_scale } else { radius };
    let square = |radius: f32| {
        if flare.flags.sun {
            return FlareSquare { center: input.position, radius, offset: 0.0 };
        }
        moved_square(flare, input.position, input.forward.map(through_direction_byte), radius, camera)
    };
    let inner = flare.occlusion.inner_scale;
    [Some(square(outer)), (0.0 < inner && inner < 1.0).then(|| square(outer * inner))]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::lens_flares::{FlareColorCurve, FlareRules, OcclusionOffset, view_ahead, white_at};
    use crate::objects::object_functions::{FunctionName, FunctionsAt};
    use blam_tags::tag_function::{FunctionEncoding, FunctionType, H2Function};
    use blam_tags::TagFunction;
    use std::sync::Arc;

    fn drawn(flare: &LensFlareDefinition, input: &FlareInput, time: f64, share: f32) -> Vec<FlareSprite> {
        let mut out = Vec::new();
        flare.sprites(input, FunctionsAt::EMPTY, &view_ahead(), time, share, &mut out);
        out
    }

    /// H2-Q9: the cone takes the whole way to the flare, not its direction, so a
    /// flare seen from the side is whole far away and gone close by.
    #[test]
    fn the_cone_takes_the_way_to_the_flare_with_its_length() {
        let flare = LensFlareDefinition { cones_cos: [1.0, 0.5], ..LensFlareDefinition::bare(&FlareRules::HALO2, vec![FlareReflection::bare()]) };
        // Its forward leans 60 degrees and more off the line to the eye.
        let leaning = |distance: f32| FlareInput { forward: [-0.25, 0.968_245_8, 0.0], ..white_at([distance, 0.0, 0.0]) };
        assert_eq!(drawn(&flare, &leaning(10.0), 0.0, 1.0)[0].alpha, 1.0);
        assert!(drawn(&flare, &leaning(1.0), 0.0, 1.0).is_empty());
    }

    /// H2-B17: the tag's `brightness`, `rotation` and `color` run a flare by the
    /// clock. A reflection `not affected by inner occlusion` keeps its
    /// brightness.
    #[test]
    fn a_flares_animations_run_by_the_clock() {
        let mut identity = H2Function::new(FunctionType::Identity);
        identity.set_clamp_range(0.0, 1.0).unwrap();
        let ramp = Arc::new(TagFunction::parse_encoded(FunctionEncoding::H2, &identity.to_bytes()).unwrap());
        let mut kept = FlareReflection::bare();
        kept.flags.not_affected_by_inner_occlusion = true;
        let flare = LensFlareDefinition {
            brightness: [Some(Arc::clone(&ramp)), None],
            turn: [Some(Arc::clone(&ramp)), None],
            color: [Some(FlareColorCurve { function: ramp, input: FunctionName::NONE }), None],
            ..LensFlareDefinition::bare(&FlareRules::HALO2, vec![FlareReflection::bare(), kept])
        };
        let sprites = drawn(&flare, &white_at([10.0, 0.0, 0.0]), 0.5, 1.0);
        assert!((sprites[0].alpha - 0.5).abs() < 1e-3 && sprites[1].alpha == 1.0, "{sprites:?}");
        assert!((sprites[0].rotation - PI * 0.5).abs() < 1e-2 && sprites[1].rotation == 0.0, "the corona alone turns: {sprites:?}");
        let dark = drawn(&flare, &white_at([10.0, 0.0, 0.0]), 0.0, 1.0);
        assert_eq!(dark.len(), 1);
        assert_eq!(dark[0].reflection, 1);
    }

    #[test]
    fn a_reflection_can_ignore_the_inner_square_even_when_no_inner_samples_pass() {
        let mut kept = FlareReflection::bare();
        kept.flags.not_affected_by_inner_occlusion = true;
        let flare = LensFlareDefinition::bare(&FlareRules::HALO2, vec![FlareReflection::bare(), kept]);
        let mut out = Vec::new();
        flare.sprites_read_by(&white_at([10.0, 0.0, 0.0]), None, &view_ahead(), 0.0, [0.0, 0.5], &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!((out[0].reflection, out[0].alpha), (1, 0.5));
    }

    /// `scale by marker`: the marker's scale is in the size, and the flare is
    /// white at its reflections' upper bounds.
    #[test]
    fn a_marker_scaled_flare_ignores_its_own_scale_and_color() {
        let growing = FlareReflection { radius: FlareCurve::Bounds([1.0, 3.0]), ..FlareReflection::bare() };
        let mut flare = LensFlareDefinition::bare(&FlareRules::HALO2, vec![growing]);
        let input = FlareInput { scale: 0.0, color: [1.0, 0.0, 0.0], light_scale: 2.0, ..white_at([10.0, 0.0, 0.0]) };
        let plain = drawn(&flare, &input, 0.0, 1.0)[0];
        assert_eq!((plain.extent, plain.color), ([1.0; 2], [1.0, 0.0, 0.0]));
        flare.flags.scale_by_marker = true;
        let scaled = drawn(&flare, &input, 0.0, 1.0)[0];
        assert_eq!((scaled.extent, scaled.color), ([6.0; 2], [1.0; 3]));
        flare.occlusion.direction = OcclusionOffset::TowardViewer;
        assert_eq!(flare.patches(&input, &view_ahead())[0], Some(FlareSquare { center: [8.0, 0.0, 0.0], radius: 2.0, offset: 2.0 }));
    }

    /// A reflection's curves run between their bounds by the flare's value
    /// (here 0, which the submit's byte keeps whole), the corona takes the
    /// flare's own stretch, and its highlight is 1 less its modulation.
    #[test]
    fn a_function_runs_a_reflection_between_its_bounds() {
        let ranged = FlareReflection { radius: FlareCurve::Bounds([0.1, 0.3]), brightness: FlareCurve::Bounds([0.5, 1.0]), modulation: 0.25, ..FlareReflection::bare() };
        let flare = LensFlareDefinition { corona_scale: [2.0, 3.0], ..LensFlareDefinition::bare(&FlareRules::HALO2, vec![ranged.clone(), ranged]) };
        let sprites = drawn(&flare, &FlareInput { scale: 0.0, ..white_at([10.0, 0.0, 0.0]) }, 0.0, 1.0);
        assert_eq!(sprites.len(), 2);
        assert!((sprites[0].alpha - 0.5).abs() < 1e-5, "{sprites:?}");
        assert!((sprites[0].extent[0] - 0.2).abs() < 1e-5 && (sprites[0].extent[1] - 0.3).abs() < 1e-5, "0.1, then the corona's stretch: {sprites:?}");
        assert!((sprites[1].extent[0] - 0.1).abs() < 1e-5, "the others keep their radius: {sprites:?}");
        assert_eq!(sprites[0].highlight, Some(0.75));
    }

    /// The light's color, or the attachment's change color, tints every
    /// reflection but one that `ignore light color` keeps to its own.
    #[test]
    fn a_change_color_tints_unless_a_reflection_ignores_it() {
        let own = FlareReflection { color: ReflectionColor::Constant([1.0, 0.5, 0.25]), ..FlareReflection::bare() };
        let mut ignoring = own.clone();
        ignoring.flags.ignore_light_color = true;
        let flare = LensFlareDefinition::bare(&FlareRules::HALO2, vec![own, ignoring]);
        let sprites = drawn(&flare, &FlareInput { color: [0.5; 3], ..white_at([10.0, 0.0, 0.0]) }, 0.0, 1.0);
        assert_eq!(sprites[0].color, [0.5, 0.25, 0.125]);
        assert_eq!(sprites[1].color, [1.0, 0.5, 0.25]);
    }
}
