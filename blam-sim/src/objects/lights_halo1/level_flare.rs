//! Halo CE's lens flares (`rasterizer_lens_flares_draw` MCC tag_test
//! 0x839E40), a level's and an object's lights' alike: how their reflections
//! are read, when one is submitted, the sprites of one that is, and the
//! occlusion square (`rasterizer_lens_flares_submit_occlusion_tests` MCC
//! 0x83A9A0).
//!
//! Where a level's own flares hang is the level's to say; an object's lights
//! submit theirs through
//! [`FlareWorld`](crate::effects::flare_world::FlareWorld).

use blam_tags::math::color_math::{RgbInterpolation, rgb_colors_interpolate_halo1};
use blam_tags::math::real_math::{dot, lerp, plus, scaled, unit_unless_tiny};
use blam_tags::{TagReferenceAt, TagStruct};

use crate::effects::lens_flares::{
    FlareCamera, FlareCurve, FlareInput, FlarePass, FlareReflection, FlareSprite, FlareSquare, LensFlareDefinition, OcclusionOffset,
    OcclusionSize, PictureOf, ReflectionColor, ReflectionFlags, as_byte, corona_rotation, screen_angle,
};
use crate::math::periodic_functions_halo1::periodic_evaluate;
use crate::tag_files::tag_fields::has_flag_in_any;
use crate::tag_files::tag_options_halo1::{CeOption as _, PeriodicFunction};

/// The power the sprite's program takes the map to for its hot center
/// (`fx/widget_sprite.psh` `main_T0_P0`).
const TINT_POWER: f32 = 6.0;

/// The reflections of the `lens_flare` in `root`, whose map is `bitmap`. One
/// without a picture is kept: it draws nothing, but the first still dims those
/// after it.
pub(crate) fn read_reflections(root: &TagStruct<'_>, bitmap: Option<TagReferenceAt<'_>>, picture_of: &PictureOf<'_>) -> Vec<FlareReflection> {
    root.elements("reflections")
        .into_iter()
        .map(|reflection| {
            let image = bitmap.and_then(|bitmap| picture_of(bitmap, reflection.int("bitmap index") as u16));
            // The animation's flags are a second field of the name.
            let interpolates = |option: &str| has_flag_in_any(reflection, "flags", option);
            let period = reflection.real("animation period");
            FlareReflection {
                flags: ReflectionFlags {
                    rotate_from_center: reflection.has_flag("flags", "align rotation with screen center"),
                    radius_by_distance: reflection.has_flag("flags", "radius NOT scaled by distance"),
                    radius_by_occlusion: reflection.has_flag("flags", "radius scaled by occlusion factor"),
                    occluded_by_solid_objects: reflection.has_flag("flags", "occluded by solid objects"),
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
                brightness: FlareCurve::Bounds(reflection.bounds("brightness")),
                color: ReflectionColor::Halo1 {
                    tint: reflection.argb("tint color"),
                    lower: reflection.argb("color lower bound"),
                    upper: reflection.argb("color upper bound"),
                    interpolation: RgbInterpolation {
                        hsv: interpolates("interpolate color in hsv"),
                        long_way: interpolates("...more colors"),
                    },
                    function: PeriodicFunction::read(reflection, "animation function").unwrap_or_default(),
                    // The load step 0x5A4040.
                    period: if period == 0.0 { 1.0 } else { period },
                    phase: reflection.real("animation phase"),
                    brightness_scaled_by: match &*reflection.option("brightness scaled by") {
                        "rotation" => 1,
                        "rotation and strafing" => 2,
                        "distance from center" => 3,
                        _ => 0,
                    },
                },
                modulation: 0.0,
                tint_power: TINT_POWER,
            }
        })
        .collect()
}

/// `rasterizer_lens_flare_submit`: not past the far fade, and not black, as a
/// light that is out is (`lights_preprocess_scene`).
pub(crate) fn accepts(flare: &LensFlareDefinition, input: &FlareInput, camera: &FlareCamera) -> bool {
    let far = flare.far_fade[1];
    (far == 0.0 || camera.depth_of(input.position) < far) && input.color != [0.0; 3]
}

/// A reflection's color: its color, the tint factor, and what is left of its
/// alpha. Only a reflection whose tint is all zero takes the flare's color
/// (its bounds are not asked). An animated one multiplies the tint by the
/// color between its bounds, and its alpha by the alpha between them.
///
/// `animated` is the draw's color on the stack, which a blend in HSV that
/// lands on a hue of exactly 1 leaves at the last animated reflection's (MCC
/// 0x83A4E0).
fn reflection_color(color: &ReflectionColor, external: [f32; 3], time: f64, animated: &mut [f32; 3]) -> ([f32; 3], f32, f32) {
    let ReflectionColor::Halo1 { tint: [red, green, blue, factor], lower, upper, interpolation, function, period, phase, .. } = color else {
        return (external, 1.0, 1.0);
    };
    let mut own = [*red, *green, *blue];
    if own == [0.0; 3] && *factor == 0.0 {
        return (external.map(|channel| channel.clamp(0.0, 1.0)), 1.0, 1.0);
    }
    let mut dimmed = 1.0;
    if !function.is_constant() {
        let at = periodic_evaluate(*function, (f64::from(*phase) + time) / f64::from(*period));
        let [[r0, g0, b0, a0], [r1, g1, b1, a1]] = [*lower, *upper];
        rgb_colors_interpolate_halo1(*interpolation, [r0, g0, b0], [r1, g1, b1], at, animated);
        dimmed = lerp(a0, a1, at);
        own = std::array::from_fn(|channel| own[channel] * animated[channel]);
    }
    (own.map(|channel| channel.clamp(0.0, 1.0)), factor.clamp(0.0, 1.0), dimmed)
}

/// The sprites of a submitted flare.
pub(crate) fn sprites(flare: &LensFlareDefinition, input: &FlareInput, camera: &FlareCamera, time: f64, share: f32, out: &mut Vec<FlareSprite>) {
    let frame = &camera.frame;
    let to_flare = camera.to(input.position);
    let depth = dot(frame.forward, to_flare);
    let [near, far] = flare.far_fade;
    let fade = if far <= 0.0 { 1.0 } else { ((depth - far) / (near - far)).clamp(0.0, 1.0) };
    // `running` starts as what is seen of the flare; the first reflection's
    // alpha takes its place for those after it.
    let mut running = fade * share;
    if running <= 0.0 {
        return;
    }
    // What a reflection's `brightness scaled by` picks from.
    let [falloff, cutoff] = flare.cones_cos;
    let slope = if falloff == cutoff { 0.0 } else { 1.0 / (falloff - cutoff) };
    let offset = -(cutoff * slope);
    let toward = unit_unless_tiny(to_flare);
    let scales = [
        1.0,
        (offset - dot(frame.forward, input.forward) * slope).clamp(0.0, 1.0),
        (offset - dot(input.forward, toward) * slope).clamp(0.0, 1.0),
        (offset + dot(frame.forward, toward) * slope).clamp(0.0, 1.0),
    ];
    // The submit packs the color and the value into bytes.
    let external = input.color.map(as_byte);
    let value = as_byte(input.scale);
    let axis = camera.axis_from(input.position);
    // Undefined before the first animated reflection; black here.
    let mut animated = [0.0; 3];
    for (at, reflection) in flare.reflections.iter().enumerate() {
        let scaled_by = match reflection.color {
            ReflectionColor::Halo1 { brightness_scaled_by, .. } => brightness_scaled_by.min(scales.len() - 1),
            ReflectionColor::Constant(_) | ReflectionColor::Curve(_) => 0,
        };
        let alpha = reflection.brightness.evaluate(value, 0.0) * scales[scaled_by] * running;
        if at == 0 {
            running = alpha;
        }
        if alpha <= 0.0 {
            continue;
        }
        let (color, factor, dimmed) = reflection_color(&reflection.color, external, time, &mut animated);
        let mut radius = reflection.radius.evaluate(value, 0.0) * input.light_scale;
        if reflection.flags.radius_by_occlusion {
            radius *= flare.rules.occluded_radius(share);
        }
        if reflection.flags.radius_by_distance {
            radius *= depth;
        }
        let Some(image) = reflection.image.filter(|_| radius > 0.0) else {
            continue;
        };
        let mut rotation = reflection.rotation_offset;
        let mut stretch = [1.0; 2];
        if at == 0 {
            rotation += corona_rotation(flare, input.position, input.forward, frame);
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
            color,
            alpha: alpha * dimmed,
            image: usize::from(image),
            highlight: None,
            tint: Some([factor, reflection.tint_power]),
            depth_tested: false,
            reflection: at as u16,
        });
    }
}

/// The occlusion square: against the view's forward by its radius, or along the
/// marker's by its diagonal's half.
pub(crate) fn square(flare: &LensFlareDefinition, input: &FlareInput, camera: &FlareCamera) -> Option<FlareSquare> {
    let OcclusionSize::Radius(radius) = flare.occlusion.size else {
        return None;
    };
    Some(moved_square(flare, input.position, input.forward, radius, camera))
}

/// A square of `radius` at `position`, moved as Halo CE and Halo 2 move it.
pub(crate) fn moved_square(flare: &LensFlareDefinition, position: [f32; 3], forward: [f32; 3], radius: f32, camera: &FlareCamera) -> FlareSquare {
    let (direction, offset) = match flare.occlusion.direction {
        OcclusionOffset::TowardViewer => (camera.frame.forward.map(|axis| -axis), radius),
        OcclusionOffset::MarkerForward => (forward, radius * std::f32::consts::SQRT_2),
        OcclusionOffset::None => ([0.0; 3], 0.0),
    };
    FlareSquare { center: plus(position, scaled(direction, offset)), radius, offset }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::lens_flares::{FlareRules, view_ahead, white_at};
    use crate::objects::object_functions::FunctionsAt;

    /// How far out a sky's flare sits.
    const SKY: [f32; 3] = [1023.875, 0.0, 0.0];

    fn reflection(position: f32, brightness: [f32; 2], brightness_scaled_by: usize) -> FlareReflection {
        FlareReflection {
            position,
            radius: FlareCurve::Bounds([1.0, 2.0]),
            brightness: FlareCurve::Bounds(brightness),
            color: ReflectionColor::Halo1 {
                tint: [0.0; 4],
                lower: [0.0; 4],
                upper: [0.0; 4],
                interpolation: RgbInterpolation::default(),
                function: PeriodicFunction::One,
                period: 1.0,
                phase: 0.0,
                brightness_scaled_by,
            },
            tint_power: TINT_POWER,
            ..FlareReflection::bare()
        }
    }

    fn flare(reflections: Vec<FlareReflection>) -> LensFlareDefinition {
        LensFlareDefinition::bare(&FlareRules::HALO1, reflections)
    }

    fn drawn(flare: &LensFlareDefinition, input: &FlareInput, share: f32) -> Vec<FlareSprite> {
        let mut out = Vec::new();
        flare.sprites(input, FunctionsAt::EMPTY, &view_ahead(), 0.0, share, &mut out);
        out
    }

    /// Straight ahead every reflection sits on the flare (the axis through the
    /// middle has no length); a value of 1 takes the bounds' upper ends; the
    /// first reflection's brightness dims the second.
    #[test]
    fn a_flare_ahead_draws_at_the_middle_with_its_upper_bounds() {
        let flare = flare(vec![reflection(0.0, [0.2, 0.5], 0), reflection(1.0, [0.4, 0.8], 0)]);
        let sprites = drawn(&flare, &white_at(SKY), 1.0);
        assert_eq!(sprites.iter().map(|sprite| (sprite.center, sprite.extent)).collect::<Vec<_>>(), [(SKY, [2.0; 2]); 2]);
        assert!((sprites[0].alpha - 0.5).abs() < 1e-6, "{}", sprites[0].alpha);
        assert!((sprites[1].alpha - 0.4).abs() < 1e-6, "0.8 of the first's 0.5: {}", sprites[1].alpha);
        let lower = drawn(&flare, &FlareInput { scale: 0.0, ..white_at(SKY) }, 1.0);
        assert!((lower[0].alpha - 0.2).abs() < 1e-6);
        let half = drawn(&flare, &white_at(SKY), 0.5);
        assert!((half[1].alpha - 0.2).abs() < 1e-6, "the share once, through the first: {}", half[1].alpha);
    }

    /// Off to the side the second reflection lies across the middle and
    /// `distance from center` dims away from the view's axis; a flare behind
    /// the eye, or past its far fade, draws nothing.
    #[test]
    fn reflections_mirror_through_the_middle_and_scales_fade() {
        let mut flare = flare(vec![reflection(0.0, [1.0; 2], 0), reflection(1.0, [1.0; 2], 0), reflection(0.0, [1.0; 2], 3)]);
        flare.cones_cos = [1.0, 0.9];
        let input = FlareInput { scale: 0.0, ..white_at([10.0, 2.0, 1.0]) };
        let sprites = drawn(&flare, &input, 1.0);
        assert_eq!((sprites[0].center, sprites[1].center), ([10.0, 2.0, 1.0], [10.0, -2.0, -1.0]));
        let cosine = 10.0 / 105.0f32.sqrt();
        assert!((sprites[2].alpha - (cosine - 0.9) / 0.1).abs() < 1e-4, "{}", sprites[2].alpha);
        assert!(drawn(&flare, &white_at([-10.0, 0.0, 0.0]), 1.0).is_empty());
        flare.far_fade = [0.0, 5.0];
        assert!(drawn(&flare, &input, 1.0).is_empty(), "past the far fade");
        flare.far_fade = [0.0, 20.0];
        assert!((drawn(&flare, &input, 1.0)[0].alpha - 0.5).abs() < 1e-4, "half way from 20 to 0");
    }

    /// The color: the flare's with a factor of 1 when the reflection has no
    /// tint; otherwise its tint, and the tint's alpha as the factor.
    #[test]
    fn a_tinted_reflection_takes_its_own_color() {
        let mut tinted = reflection(0.0, [1.0; 2], 0);
        if let ReflectionColor::Halo1 { tint, .. } = &mut tinted.color {
            *tint = [0.2, 0.4, 0.6, 0.3];
        }
        let flare = flare(vec![reflection(0.0, [1.0; 2], 0), tinted]);
        let sprites = drawn(&flare, &FlareInput { color: [1.0, 0.5, 0.25], ..white_at(SKY) }, 1.0);
        assert_eq!((sprites[0].color, sprites[0].tint), ([1.0, 127.0 / 255.0, 63.0 / 255.0], Some([1.0, 6.0])), "bytes, cut");
        assert_eq!((sprites[1].color, sprites[1].tint), ([0.2, 0.4, 0.6], Some([0.3, 6.0])));
    }

    /// `lights_preprocess_scene`: a light that is out is black and submits
    /// nothing; the marker's scale is in the size of what it does submit.
    #[test]
    fn a_black_light_submits_no_flare() {
        let flare = flare(vec![reflection(0.0, [1.0; 2], 0)]);
        assert!(!flare.accepts(&FlareInput { color: [0.0; 3], ..white_at(SKY) }, &view_ahead()));
        let scaled = drawn(&flare, &FlareInput { light_scale: 2.0, ..white_at(SKY) }, 1.0);
        assert_eq!(scaled[0].extent, [4.0; 2]);
    }

    /// The square moves toward the viewer by its radius, or along the marker's
    /// forward by the square root of 2 times it.
    #[test]
    fn the_occlusion_square_moves_by_its_offset() {
        let mut flare = flare(Vec::new());
        flare.occlusion.size = OcclusionSize::Radius(0.5);
        let input = FlareInput { forward: [0.0, 0.0, 1.0], ..white_at([10.0, 0.0, 0.0]) };
        let square = |flare: &LensFlareDefinition| flare.patches(&input, &view_ahead())[0].unwrap();
        assert_eq!(square(&flare), FlareSquare { center: [10.0, 0.0, 0.0], radius: 0.5, offset: 0.0 });
        flare.occlusion.direction = OcclusionOffset::TowardViewer;
        assert_eq!(square(&flare).center, [9.5, 0.0, 0.0]);
        flare.occlusion.direction = OcclusionOffset::MarkerForward;
        assert!((square(&flare).center[2] - 0.5 * std::f32::consts::SQRT_2).abs() < 1e-6);
    }
}
