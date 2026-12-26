//! What a lens flare of Halo 3, ODST, Reach, Halo 4 or Halo 2 Anniversary's
//! multiplayer draws and tests: `LensFlareEvaluateParameters` (Halo 3
//! 0x1408357D0, ODST 0x1408C31B0, Reach 0x140B92DE0, X360 Halo 4 0x83AE9730),
//! the draw and the occlusion square. One body for the five; what a game does
//! its own way is in its [`FlareRules`](crate::effects::lens_flares::FlareRules).
//!
//! The draw places a reflection on screen: it may lock it to its flare's column
//! or row, keep it within two distances from the flare, or draw it a second
//! time across the flare. All of that lies in the plane at the flare's depth,
//! so it is done here in world space.

use std::f32::consts::{PI, SQRT_2};

use blam_tags::math::periodic_functions::transition_function_evaluate;
use blam_tags::math::real_math::{dot, plus, scaled, unit_unless_under_micro};

use crate::effects::lens_flares::{
    FlareCamera, FlareInput, FlarePass, FlareReflection, FlareSprite, FlareSquare, LensFlareDefinition, OcclusionOffset, OcclusionSize,
    ReflectionColor, SMALLEST, as_byte, corona_rotation, screen_angle, split_color,
};
use crate::game::game_clock::{TimeWrap, game_time_input};
use crate::objects::object_functions::FunctionsAt;

/// Width plus height, in pixels, past which a square tests its inner share
/// alone.
const OCCLUSION_PIXELS: f32 = 600.0;

/// What a flare's distance and angle leave of its brightness: the far fade
/// where its two distances differ, the near one nearer than its end, the cone.
fn seen_from(flare: &LensFlareDefinition, input: &FlareInput, camera: &FlareCamera) -> f32 {
    let to_flare = camera.to(input.position);
    let depth = dot(camera.frame.forward, to_flare);
    let mut brightness = 1.0;
    let [near, far] = flare.far_fade;
    if near != far {
        brightness *= ((depth - far) / (near - far)).clamp(0.0, 1.0);
    }
    let [begin, end] = flare.near_fade;
    if begin != end && depth < end {
        brightness *= ((depth - begin) / (end - begin)).clamp(0.0, 1.0);
    }
    let to_eye = unit_unless_under_micro(to_flare.map(|axis| -axis));
    let angle = dot(input.forward, to_eye).clamp(-1.0, 1.0).acos();
    let [falloff, cutoff] = flare.cones;
    brightness * flare.rules.cone.share(falloff, cutoff, angle)
}

pub(crate) fn accepts(flare: &LensFlareDefinition, input: &FlareInput, camera: &FlareCamera) -> bool {
    input.scale > 0.0 && !flare.reflections.is_empty() && seen_from(flare, input, camera) > 0.0
}

/// A reflection's radius and brightness before what is seen of the flare
/// touches them.
struct Lit {
    /// What its curves read: the flare's scale, less where its place on screen
    /// says so.
    input: f32,
    brightness: f32,
    radius: f32,
}

/// `center` is the flare's place on screen, `scale` its scale. None for a
/// reflection that is dark or has no size.
fn lit(reflection: &FlareReflection, center: [f32; 2], scale: f32, light_scale: f32) -> Option<Lit> {
    let mut input = scale;
    if reflection.flags.proximity_input {
        let from_center = center[0].hypot(center[1]);
        input *= ((SQRT_2 - from_center) / SQRT_2).clamp(0.0, 1.0);
    }
    let brightness = reflection.brightness.evaluate(input, 0.0);
    let radius = reflection.radius.evaluate(input, 0.0) * light_scale;
    (brightness > 0.0 && radius > 0.0).then_some(Lit { input, brightness, radius })
}

/// The flare's sprites. `functions`: those its color curves may read; none for
/// a flare that is no attachment.
pub(crate) fn sprites(
    flare: &LensFlareDefinition,
    input: &FlareInput,
    functions: Option<FunctionsAt<'_>>,
    camera: &FlareCamera,
    time: f64,
    share: f32,
    out: &mut Vec<FlareSprite>,
) {
    let Some((center, _)) = camera.on_screen(input.position) else {
        return;
    };
    let clock = game_time_input(TimeWrap::Seconds7200, time);
    let clocks = [clock, input.age];
    let mut brightness = seen_from(flare, input, camera);
    for (function, at) in flare.brightness.iter().zip(clocks) {
        if let Some(function) = function {
            brightness *= function.evaluate(at, 0.0);
        }
    }
    if brightness <= 0.0 {
        return;
    }
    let (color, scale) = split_color(input.color, input.scale);
    // The submit packs the color into bytes that drop the fraction (Halo 4
    // 0x1404FB5E0, Halo 2 Anniversary 0x1404F9770).
    let external = color.map(as_byte);
    let mut turn = corona_rotation(flare, input.position, input.forward, &camera.frame);
    for (function, at) in flare.turn.iter().zip(clocks) {
        if let Some(function) = function {
            turn += PI * function.evaluate(at, 0.0);
        }
    }
    let mut tint = [1.0; 3];
    for (curve, at) in flare.color.iter().zip(clocks) {
        if let Some(curve) = curve {
            let color = curve.at(at, functions);
            tint = std::array::from_fn(|channel| tint[channel] * color[channel]);
        }
    }
    let to_flare = camera.to(input.position);
    let depth = dot(camera.frame.forward, to_flare);
    let axis = camera.axis_from(input.position);
    let mut opacity = share;
    let count = if flare.rules.every_reflection { flare.reflections.len() } else { 1 };
    for (at, reflection) in flare.reflections.iter().take(count).enumerate() {
        // Each reflection eases the opacity of the one before it, the first
        // the share that is seen.
        if share < 1.0 {
            let steps = if flare.flags.no_opacity_feedback {
                opacity = share;
                1
            } else {
                flare.rules.transitions
            };
            opacity = (0..steps).fold(opacity, |opacity, _| transition_function_evaluate(flare.falloff, opacity));
        }
        let Some(image) = reflection.image.filter(|_| opacity > SMALLEST) else {
            continue;
        };
        let Some(lit) = lit(reflection, center, scale, input.light_scale) else {
            continue;
        };
        let mut color = match &reflection.color {
            ReflectionColor::Curve(curve) => {
                let color = curve.evaluate_color(lit.input, 0.0);
                [color.red, color.green, color.blue]
            }
            ReflectionColor::Constant(color) => *color,
            // No reader of these games makes one.
            ReflectionColor::Halo1 { .. } => continue,
        };
        color = std::array::from_fn(|channel| color[channel] * tint[channel]);
        if !reflection.flags.ignore_light_color {
            color = std::array::from_fn(|channel| color[channel] * external[channel]);
        }
        let mut rotation = reflection.rotation_offset + turn;
        if reflection.flags.rotate_from_center {
            rotation += screen_angle(to_flare, &camera.frame);
        }
        let mut radius = lit.radius;
        if reflection.flags.radius_by_occlusion {
            radius *= flare.rules.occluded_radius(opacity);
        }
        if reflection.flags.radius_by_distance {
            radius *= depth;
        }
        // The legacy pass lays its map on its side and flips none.
        let side = |flipped: bool| if flipped && reflection.pass == FlarePass::Upright { -1.0 } else { 1.0 };
        let flips = [side(reflection.flags.flip_u), side(reflection.flags.flip_v)];
        let position = plus(input.position, scaled(axis, reflection.position));
        let Some((place, w)) = placed_on_screen(reflection, position, center, camera) else {
            continue;
        };
        let on_plane = |to: [f32; 2]| on_plane(position, w, to, camera);
        let extent = std::array::from_fn(|side| flips[side] * reflection.aspect[side] * reflection.scale[side].evaluate(lit.input, 0.0) * radius);
        let sprite = FlareSprite {
            center: on_plane(place),
            extent,
            rotation,
            world_axes: reflection.flags.world_space.then(|| in_marker_plane(flare.rules.quad.axes(extent, rotation), input, camera)),
            color,
            alpha: lit.brightness * brightness * opacity,
            image: usize::from(image),
            highlight: None,
            tint: Some([1.0 - reflection.modulation, reflection.tint_power]),
            depth_tested: false,
            reflection: at as u16,
        };
        out.push(sprite);
        if reflection.flags.mirror {
            let across = std::array::from_fn(|side| 2.0 * center[side] - place[side]);
            let world_axes = sprite.world_axes.map(|axes| axes.map(|axis| axis.map(|along| -along)));
            out.push(FlareSprite { center: on_plane(across), rotation: rotation + PI, world_axes, ..sprite });
        }
    }
}

/// The `axes` of a quad that faces the view, laid into the plane of the marker
/// of `input`: the shader (`lens_flare.fx`, `transformedAxes`) takes a corner's
/// place on screen, right and up, along the two ways of
/// [`FlareCamera::marker_plane`] instead.
fn in_marker_plane(axes: [[f32; 2]; 2], input: &FlareInput, camera: &FlareCamera) -> [[f32; 2]; 2] {
    let [across, upward] = camera.marker_plane(input.position, input.forward, input.up);
    let [wide, high] = camera.focal;
    axes.map(|[right, up]| {
        let on_screen: [f32; 2] = std::array::from_fn(|side| right * wide * across[side] + up * high * upward[side]);
        [on_screen[0] / wide, on_screen[1] / high]
    })
}

/// Where the draw puts a reflection that lies at `position`, the flare on
/// screen at `center`: its place there, and the clip w of the plane it is in.
/// None behind the eye.
fn placed_on_screen(reflection: &FlareReflection, position: [f32; 3], center: [f32; 2], camera: &FlareCamera) -> Option<([f32; 2], f32)> {
    let (mut place, w) = camera.on_screen(position)?;
    if reflection.flags.lock_x {
        place[0] = center[0];
    }
    if reflection.flags.lock_y {
        place[1] = center[1];
    }
    let [lower, upper] = reflection.offset_bounds;
    if lower > 0.0 || upper > 0.0 {
        let from_flare = [place[0] - center[0], place[1] - center[1]];
        let span = from_flare[0].hypot(from_flare[1]);
        // Two places in one have no direction to keep a distance along.
        if span > 0.0 {
            let kept = span.max(lower).min(upper) / span;
            place = std::array::from_fn(|side| center[side] + from_flare[side] * kept);
        }
    }
    Some((place, w))
}

/// The point that is on screen at `to`, in the plane facing the view through
/// `position`, whose clip w is `w`.
fn on_plane(position: [f32; 3], w: f32, to: [f32; 2], camera: &FlareCamera) -> [f32; 3] {
    let Some((from, _)) = camera.on_screen(position) else {
        return position;
    };
    let along = |side: usize, axis: [f32; 3]| {
        let focal = camera.focal[side];
        if focal == 0.0 { [0.0; 3] } else { scaled(axis, (to[side] - from[side]) * w / focal) }
    };
    plus(position, plus(along(0, camera.frame.right), along(1, camera.frame.up)))
}

/// `lens_flare_render_occlusion` (Halo 3 0x140836330, ODST 0x1408C3900, Reach
/// 0x140B93860, Halo 4 X360 0x83AE82E0): a square as large as the occlusion
/// reflection, or as the inner share of it, moved along the offset direction.
/// Between the two it goes by how large a flare of radius 1 would be there: far
/// away the whole is tested, over [`OCCLUSION_PIXELS`] the inner share. The
/// flare's own radius takes no part (Halo 3 0x140836BB0, Reach 0x140B93F27,
/// Halo 4 0x140C2C79D), and half the view caps only the expected count.
///
/// It is made without the clock, so a flare that only its `time brightness` has
/// put out is still tested.
pub(crate) fn square(flare: &LensFlareDefinition, input: &FlareInput, camera: &FlareCamera) -> Option<FlareSquare> {
    let reflection = match flare.occlusion.size {
        OcclusionSize::Reflection(Some(at)) => flare.reflections.get(usize::from(at)),
        OcclusionSize::Reflection(None) | OcclusionSize::Radius(_) => None,
    }
    .or(flare.reflections.last())?;
    let (center, w) = camera.on_screen(input.position)?;
    let (_, scale) = split_color(input.color, input.scale);
    let mut radius = lit(reflection, center, scale, input.light_scale)?.radius;
    if reflection.flags.radius_by_occlusion {
        radius *= flare.rules.occluded_radius(transition_function_evaluate(flare.falloff, 1.0));
    }
    if reflection.flags.radius_by_distance {
        radius *= camera.depth_of(input.position);
    }
    let rule = flare.rules.occlusion_box;
    // Half the sides in pixels of one with a radius of 1.
    let half: [f32; 2] = std::array::from_fn(|side| {
        let stretch = if rule.keeps_aspect { reflection.aspect[side] } else { 1.0 };
        let focal = if rule.projected { camera.focal[side] } else { 1.0 };
        0.5 * camera.size[side] * stretch * focal / w
    });
    let inner = flare.occlusion.inner_scale;
    radius *= if flare.flags.simple_occlusion_box {
        inner
    } else {
        let sides = 2.0 * (half[0] + half[1]);
        inner + (1.0 - inner) * (1.0 - (sides / OCCLUSION_PIXELS).clamp(0.0, 1.0))
    };
    let direction = match flare.occlusion.direction {
        OcclusionOffset::TowardViewer => unit_unless_under_micro(camera.to(input.position).map(|axis| -axis)),
        OcclusionOffset::MarkerForward => input.forward,
        OcclusionOffset::None => [0.0; 3],
    };
    let offset = match flare.occlusion.direction {
        OcclusionOffset::None => 0.0,
        OcclusionOffset::TowardViewer | OcclusionOffset::MarkerForward => flare.occlusion.offset,
    };
    Some(FlareSquare { center: plus(input.position, scaled(direction, offset)), radius, offset })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::lens_flares::{FlareBox, FlareCurve, FlareOcclusion, FlareRules, ReflectionFlags, view_ahead, white_at};
    use crate::render::render_view::View;

    fn drawn(flare: &LensFlareDefinition, input: &FlareInput, share: f32) -> Vec<FlareSprite> {
        let mut out = Vec::new();
        flare.sprites(input, FunctionsAt::EMPTY, &view_ahead(), 0.0, share, &mut out);
        out
    }

    fn on_screen(sprite: &FlareSprite) -> [f32; 2] {
        FlareCamera::of(&view_ahead()).on_screen(sprite.center).unwrap().0
    }

    /// A color past 1 is divided by its brightest channel, the scale taking the
    /// rest, and then cut to bytes that drop the fraction (0.5 is 127, not
    /// 128).
    #[test]
    fn a_flares_color_is_split_and_packed_into_bytes() {
        let growing = FlareReflection { radius: FlareCurve::Bounds([0.0, 1.0]), ..FlareReflection::bare() };
        let flare = LensFlareDefinition::bare(&FlareRules::HALO4, vec![growing]);
        let sprites = drawn(&flare, &FlareInput { color: [2.0, 1.0, 0.0], ..white_at([10.0, 0.0, 0.0]) }, 1.0);
        assert_eq!(sprites[0].color, [255.0, 127.0, 0.0].map(|byte| byte / 255.0));
        assert_eq!(sprites[0].extent, [2.0, 2.0]);
    }

    /// The reflections run along the axis through the middle of the screen, and
    /// a flare's marker scale is in their size.
    #[test]
    fn reflections_run_through_the_middle_of_the_screen() {
        let across = FlareReflection { position: 1.0, ..FlareReflection::bare() };
        let flare = LensFlareDefinition::bare(&FlareRules::HALO3, vec![FlareReflection::bare(), across]);
        let sprites = drawn(&flare, &FlareInput { light_scale: 7.0, ..white_at([10.0, 2.0, 1.0]) }, 1.0);
        let [here, there] = [on_screen(&sprites[0]), on_screen(&sprites[1])];
        assert!((here[0] + there[0]).abs() < 1e-5 && (here[1] + there[1]).abs() < 1e-5, "{here:?} {there:?}");
        assert_eq!(sprites[0].extent, [7.0; 2]);
    }

    /// Halo 4 Sapien 0x140C2BA80: a reflection in the world takes its marker's
    /// left and up on screen as its axes. A marker that faces the eye, 10 away,
    /// has its left to the right of the screen and both ends a tenth of the
    /// focal length off; seen edge on, the picture has no width.
    #[test]
    fn a_reflection_in_the_world_lies_in_its_markers_plane() {
        let camera = FlareCamera::of(&view_ahead());
        let world = FlareReflection { flags: ReflectionFlags { world_space: true, mirror: true, ..ReflectionFlags::default() }, ..FlareReflection::bare() };
        let flare = LensFlareDefinition::bare(&FlareRules::HALO4, vec![world]);
        let near = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4;

        let facing = drawn(&flare, &white_at([10.0, 0.0, 0.0]), 1.0);
        let [right, top] = facing[0].world_axes.expect("in the world");
        assert!(near(right, [camera.focal[0] / 10.0, 0.0]) && near(top, [0.0, camera.focal[1] / 10.0]), "{right:?} {top:?}");
        let [right_mirrored, top_mirrored] = facing[1].world_axes.expect("in the world");
        assert_eq!((right_mirrored, top_mirrored), (right.map(|along| -along), top.map(|along| -along)));

        let edge_on = drawn(&flare, &FlareInput { forward: [0.0, 1.0, 0.0], ..white_at([10.0, 0.0, 0.0]) }, 1.0);
        let [right, _] = edge_on[0].world_axes.expect("in the world");
        assert!(near(right, [0.0; 2]), "{right:?}");

        let plain = LensFlareDefinition::bare(&FlareRules::HALO4, vec![FlareReflection::bare()]);
        assert_eq!(drawn(&plain, &white_at([10.0, 0.0, 0.0]), 1.0)[0].world_axes, None, "the control");
    }

    /// What the draw does on screen: a locked column, the nearest place an
    /// offset may have, and a second sprite across the flare.
    #[test]
    fn a_reflection_is_locked_kept_off_and_mirrored_on_screen() {
        let with = |flags, offset_bounds| {
            let across = FlareReflection { flags, offset_bounds, position: 1.0, ..FlareReflection::bare() };
            let flare = LensFlareDefinition::bare(&FlareRules::HALO4, vec![across]);
            drawn(&flare, &white_at([10.0, 2.0, 1.0]), 1.0)
        };
        let camera = FlareCamera::of(&view_ahead());
        let (flare, _) = camera.on_screen([10.0, 2.0, 1.0]).unwrap();
        let close = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4;
        let plain = ReflectionFlags::default();

        let locked = with(ReflectionFlags { lock_x: true, ..plain }, [0.0; 2]);
        assert!(close(on_screen(&locked[0]), [flare[0], -flare[1]]), "{:?}", on_screen(&locked[0]));

        let kept = on_screen(&with(plain, [0.0, 0.1])[0]);
        assert!(((kept[0] - flare[0]).hypot(kept[1] - flare[1]) - 0.1).abs() < 1e-4, "{kept:?}");

        let mirrored = with(ReflectionFlags { mirror: true, ..plain }, [0.0; 2]);
        assert_eq!(mirrored.len(), 2);
        let middle = std::array::from_fn(|side| (on_screen(&mirrored[0])[side] + on_screen(&mirrored[1])[side]) / 2.0);
        assert!(close(middle, flare), "{middle:?}");
        assert_eq!(mirrored[1].rotation, mirrored[0].rotation + PI);
    }

    /// The share seen dims each reflection once more than the one before it:
    /// twice a step in Halo 3, once in Halo 4, and all alike without feedback.
    #[test]
    fn each_reflection_eases_the_last_ones_opacity() {
        // `late`: below the opacity everywhere between 0 and 1.
        let falloff = 3;
        let alphas = |rules, no_opacity_feedback| {
            let mut flare = LensFlareDefinition { falloff, ..LensFlareDefinition::bare(rules, vec![FlareReflection::bare(); 2]) };
            flare.flags.no_opacity_feedback = no_opacity_feedback;
            drawn(&flare, &white_at([10.0, 0.0, 0.0]), 0.9).iter().map(|sprite| sprite.alpha).collect::<Vec<_>>()
        };
        let eased = |times: usize| (0..times).fold(0.9, |opacity, _| transition_function_evaluate(falloff, opacity));
        assert!(eased(1) < 0.9);
        assert_eq!(alphas(&FlareRules::HALO3, false), [eased(2), eased(4)]);
        assert_eq!(alphas(&FlareRules::HALO4, false), [eased(1), eased(2)]);
        assert_eq!(alphas(&FlareRules::HALO4, true), [eased(1), eased(1)]);
    }

    /// ODST and Reach ease the share seen once a step, as Halo 4 does; ODST
    /// draws only the first reflection. A falloff function of 0 takes no table:
    /// the share is the opacity. Row 4 of the table is the game's (`halo3.dll`
    /// `0x1808A0E70`): 10 of 255 at entry 460.
    #[test]
    fn a_half_hidden_flare_follows_its_falloff_table() {
        let hidden = transition_function_evaluate(4, 460.0 / 1023.0);
        assert!((hidden - 10.0 / 255.0).abs() < 0.01, "{hidden}");
        let alphas = |rules, falloff, share| {
            let flare = LensFlareDefinition { falloff, ..LensFlareDefinition::bare(rules, vec![FlareReflection::bare(); 2]) };
            drawn(&flare, &white_at([10.0, 0.0, 0.0]), share).iter().map(|sprite| sprite.alpha).collect::<Vec<_>>()
        };
        let eased = |times: usize| (0..times).fold(0.75, |opacity, _| transition_function_evaluate(4, opacity));
        assert_eq!(alphas(&FlareRules::ODST, 4, 0.75), [eased(1)]);
        assert_eq!(alphas(&FlareRules::REACH, 4, 0.75), [eased(1), eased(2)]);
        for rules in [&FlareRules::ODST, &FlareRules::REACH] {
            assert_eq!(alphas(rules, 0, 0.5)[0], 0.5, "linear takes no table: {rules:?}");
            assert_eq!(alphas(rules, 4, 1.0)[0], 1.0, "a flare seen whole is not eased: {rules:?}");
        }
    }

    /// Halo 3 0x140836BB0: small on screen a flare tests its whole radius, over
    /// 600 pixels the inner share alone. Reach measures it with the
    /// projection's scale, ODST always tests the inner share.
    #[test]
    fn a_large_flare_tests_its_inner_square() {
        static BY_SCREEN: FlareRules =
            FlareRules { occlusion_box: FlareBox { projected: true, ..FlareRules::HALO3.occlusion_box }, ..FlareRules::HALO3 };
        let radius = |rules, position| {
            let mut flare = LensFlareDefinition::bare(rules, vec![FlareReflection::bare()]);
            flare.flags.simple_occlusion_box = rules.occlusion_box.always_simple;
            flare.occlusion = FlareOcclusion { inner_scale: 0.25, ..flare.occlusion };
            flare.patches(&white_at(position), &view_ahead())[0].unwrap().radius
        };
        // 320 + 240 pixels over the distance, twice.
        let share = |sides: f32| 0.25 + 0.75 * (1.0 - (sides / 600.0).min(1.0));
        assert!((radius(&FlareRules::HALO3, [10.0, 0.0, 0.0]) - share(112.0)).abs() < 1e-4);
        assert!((radius(&FlareRules::HALO3, [1.5, 0.0, 0.0]) - 0.25).abs() < 1e-4);
        assert!((radius(&FlareRules::ODST, [10.0, 0.0, 0.0]) - 0.25).abs() < 1e-4);
        assert!(radius(&BY_SCREEN, [10.0, 0.0, 0.0]) < share(112.0));
        // Half as large a flare tests half as large a square: its own radius
        // does not choose the share.
        for rules in [&FlareRules::HALO3, &FlareRules::REACH, &FlareRules::HALO4] {
            let tested = |light_scale| {
                let mut flare = LensFlareDefinition::bare(rules, vec![FlareReflection::bare()]);
                flare.occlusion = FlareOcclusion { inner_scale: 0.25, ..flare.occlusion };
                flare.patches(&FlareInput { light_scale, ..white_at([4.0, 0.0, 0.0]) }, &view_ahead())[0].unwrap().radius
            };
            assert!((tested(0.5) - 0.5 * tested(1.0)).abs() < 1e-5, "{rules:?}");
        }
    }

    /// The square lies the offset away from the flare, and there is none for a
    /// flare that takes no test or is behind the eye.
    #[test]
    fn the_square_moves_by_its_offset() {
        let mut flare = LensFlareDefinition::bare(&FlareRules::HALO3, vec![FlareReflection::bare()]);
        flare.occlusion.offset = 2.0;
        let ahead = |flare: &LensFlareDefinition, x| flare.patches(&white_at([x, 0.0, 0.0]), &view_ahead())[0];
        let center = |flare: &LensFlareDefinition| ahead(flare, 10.0).unwrap().center;
        assert_eq!(center(&flare), [10.0, 0.0, 0.0]);
        for direction in [OcclusionOffset::TowardViewer, OcclusionOffset::MarkerForward] {
            flare.occlusion.direction = direction;
            assert_eq!(center(&flare), [8.0, 0.0, 0.0], "{direction:?}");
        }
        assert_eq!(ahead(&flare, -10.0), None);
        flare.flags.no_occlusion_test = true;
        assert_eq!(ahead(&flare, 10.0), None);
    }

    /// The two distance fades and the cone refuse a flare whole.
    #[test]
    fn a_flare_past_its_limits_is_refused() {
        let accepts = |flare: &LensFlareDefinition, view: &View| flare.accepts(&white_at([10.0, 0.0, 0.0]), view);
        let bare = LensFlareDefinition::bare(&FlareRules::HALO4, vec![FlareReflection::bare()]);
        let view = view_ahead();
        assert!(accepts(&bare, &view));
        assert!(!accepts(&LensFlareDefinition { far_fade: [2.0, 5.0], ..bare.clone() }, &view));
        assert!(!accepts(&LensFlareDefinition { near_fade: [10.0, 20.0], ..bare.clone() }, &view));
        let behind = FlareInput { forward: [1.0, 0.0, 0.0], ..white_at([10.0, 0.0, 0.0]) };
        assert!(!LensFlareDefinition { cones: [0.5, 1.0], ..bare.clone() }.accepts(&behind, &view));
        assert!(!bare.accepts(&FlareInput { scale: 0.0, ..behind }, &view));
    }

    /// The square of a flare whose radius grows with its distance is as wide
    /// as the reflection it draws: half a unit times its 10 units of depth.
    #[test]
    fn an_occlusion_patch_is_as_wide_as_the_flare_it_gates() {
        for rules in [&FlareRules::HALO3, &FlareRules::ODST, &FlareRules::REACH, &FlareRules::HALO4] {
            let mut reflection = FlareReflection { radius: FlareCurve::Bounds([0.5; 2]), ..FlareReflection::bare() };
            reflection.flags.radius_by_distance = true;
            let mut flare = LensFlareDefinition::bare(rules, vec![reflection]);
            flare.flags.simple_occlusion_box = rules.occlusion_box.always_simple;
            let input = white_at([10.0, 0.0, 0.0]);
            let square = flare.patches(&input, &view_ahead())[0].expect("a square");
            assert!((square.radius - 5.0).abs() < 1e-4, "the radius times the distance: {rules:?}: {}", square.radius);
            let sprites = drawn(&flare, &input, 1.0);
            assert_eq!(sprites.len(), 1, "{rules:?}");
            assert!(sprites[0].extent.iter().all(|half| (half - square.radius).abs() < 1e-4), "{rules:?}: {:?}", sprites[0].extent);
        }
    }

    /// With `BLAM_TEST_H4EK`: the storm Jackal's sniper eye has `use simple
    /// occlusion box test`, so near or far its square is the inner share of its
    /// occlusion reflection's radius.
    #[test]
    fn a_simple_box_occludes_against_its_inner_share() {
        let Some(kit) = crate::tag_files::test_kits::kit(blam_tags::game::GameId::Halo4) else { return };
        let path = r"objects\characters\storm_jackal\fx\sniper_eye";
        let flare = kit.tags().runtime::<LensFlareDefinition>((b"lens", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        assert!(flare.flags.simple_occlusion_box);
        assert_eq!(flare.occlusion.inner_scale, 0.05);
        let reflection = &flare.reflections[0];
        let whole = reflection.radius.evaluate(1.0, 0.0) * flare.rules.occluded_radius(transition_function_evaluate(flare.falloff, 1.0));
        for distance in [2.0, 40.0] {
            let square = flare.patches(&white_at([distance, 0.0, 0.0]), &view_ahead())[0].expect("a square");
            assert!((square.radius - whole * 0.05).abs() < 1e-5, "at {distance}: {} against {whole} times 0.05", square.radius);
        }
    }
}
