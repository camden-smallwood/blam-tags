//! Halo CE's lights: the load step of the tag, how one shines, and the rows a
//! model takes of it. Its lens flares have their tests beside them.

use crate::effects::effect_world::CarriedNow;
use crate::objects::lights::tests::now;
use crate::objects::lights_halo1::dynamic_light::CeLitLight;
use crate::objects::lights_halo1::light::{CeLightDefinition, light_postprocess};
use crate::objects::lights_halo1::point::point_light_rows;
use crate::objects::object_functions::names::{FunctionValue, FunctionsAt};
use crate::render::render_globals_dx9::CE_POINT_LIGHT_ROWS;
use crate::render::render_view::ViewFrame;
use crate::tag_files::tag_options_halo1::{PeriodicFunction, TransitionFunction};
use blam_tags::math::color_math::RgbInterpolation;
use blam_tags::math::{RealArgbColor, RealBounds};
use blam_tags::{TagFieldData, TagFile};
use blam_tags_definitions::runtime::TagReference;
use std::f32::consts::{FRAC_PI_2, FRAC_PI_3, PI};

/// A view from 10 units down -y, looking along +y.
pub(crate) const VIEW: ViewFrame = ViewFrame {
    eye: [0.0, -10.0, 0.0],
    forward: [0.0, 1.0, 0.0],
    right: [1.0, 0.0, 0.0],
    up: [0.0, 0.0, 1.0],
};

/// The definition of a `light` with these fields set.
fn made(fields: &[(&str, TagFieldData)]) -> CeLightDefinition {
    let mut tag = TagFile::new(blam_tags::test_kits::definition("haloce_mcc/light.json")).expect("a definition");
    for (name, value) in fields {
        let mut root = tag.root_mut();
        root.field_path_mut(name).expect("a field of the light").set(value.clone()).expect("a value");
    }
    light_postprocess(TagReference::default(), tag.root(), None)
}

fn color(red: f32, green: f32, blue: f32, alpha: f32) -> TagFieldData {
    TagFieldData::RealArgbColor(RealArgbColor { alpha, red, green, blue })
}

/// A dynamic light of radius 2 from black to orange.
fn light() -> CeLightDefinition {
    CeLightDefinition {
        dynamic: true,
        radius: 2.0,
        radius_modifier: [1.0; 2],
        falloff_angle: PI,
        cutoff_angle: PI,
        cos_falloff: -1.0,
        cos_cutoff: -1.0,
        color_lower: [0.0, 0.0, 0.0, 1.0],
        color_upper: [1.0, 0.5, 0.0, 1.0],
        ..CeLightDefinition::default()
    }
}

/// On an object without a change color, its `primary scale` at `value`.
fn attached(value: f32) -> CarriedNow<'static> {
    CarriedNow { change_color: None, scales: [FunctionValue { value, on: value > 0.0 }, FunctionValue::ON], ..now(FunctionsAt::EMPTY, false) }
}

/// `ticks` after an effect scaled by a half made it.
fn made_by_effect(ticks: u8) -> CarriedNow<'static> {
    CarriedNow {
        change_color: Some([0.0; 3]),
        scales: [FunctionValue { value: 0.5, on: true }, FunctionValue::ON],
        age: f32::from(ticks) / 30.0,
        ..now(FunctionsAt::EMPTY, true)
    }
}

/// A white light of `strength` at `x`, 10 wide, that shines all ways.
fn lit(x: f32, strength: f32) -> CeLitLight {
    CeLitLight {
        position: [x, 0.0, 0.0],
        forward: [0.0, -1.0, 0.0],
        up: [0.0, 0.0, 1.0],
        radius: 10.0,
        color: [strength; 3],
        gel: None,
        gel_frame: 0.0,
        angles: [PI; 2],
    }
}

/// The load step (Sapien `0x5A3E00`) of a tag with nothing in it: 1 wide, all
/// ways, white, its alphas left at 0, a gel that takes a second to turn.
#[test]
fn an_empty_tag_is_a_white_light_all_ways() {
    let empty = made(&[]);
    assert_eq!((empty.radius, empty.radius_modifier), (1.0, [1.0, 1.0]));
    assert_eq!([empty.falloff_angle, empty.cutoff_angle], [PI; 2]);
    assert_eq!([empty.cos_falloff, empty.cos_cutoff], [-1.0; 2]);
    assert_eq!([empty.color_lower, empty.color_upper], [[1.0, 1.0, 1.0, 0.0]; 2]);
    assert_eq!([empty.yaw, empty.pitch, empty.roll], [(PeriodicFunction::One, 1.0); 3]);
    assert!(!empty.dynamic && !empty.animates());
}

/// An angle is at most a half turn, a falloff past its cutoff starts from
/// straight ahead, and a cutoff of nothing takes the falloff with it.
#[test]
fn the_load_step_orders_a_cone() {
    let cone = |falloff: f32, cutoff: f32| {
        let light = made(&[("falloff angle", TagFieldData::Angle(falloff)), ("cutoff angle", TagFieldData::Angle(cutoff))]);
        ([light.falloff_angle, light.cutoff_angle], [light.cos_falloff, light.cos_cutoff])
    };
    assert_eq!(cone(FRAC_PI_2, 0.0), ([PI; 2], [-1.0; 2]));
    assert_eq!(cone(4.0, 5.0), ([PI; 2], [-1.0; 2]));
    assert_eq!(cone(FRAC_PI_2, FRAC_PI_3), ([0.0, FRAC_PI_3], [1.0, f64::from(FRAC_PI_3).cos() as f32]));
}

/// The lower color alone is held to 0 to 1, its alpha too; the upper one is
/// taken as it stands, and neither is white where one of them has a color.
#[test]
fn the_load_step_clamps_the_lower_color_alone() {
    let light = made(&[("color lower bound", color(2.0, -1.0, 0.0, 3.0)), ("color upper bound", color(2.0, -1.0, 0.0, 3.0))]);
    assert_eq!(light.color_lower, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(light.color_upper, [2.0, -1.0, 0.0, 3.0]);
}

/// Bounds of nothing are 1; a duration becomes ticks.
#[test]
fn the_load_step_counts_in_ticks() {
    let light = made(&[
        ("radius modifier", TagFieldData::RealBounds(RealBounds { lower: 0.0, upper: 0.5 })),
        ("duration", TagFieldData::Real(2.0)),
    ]);
    assert_eq!((light.radius_modifier, light.duration_ticks), ([0.0, 0.5], 60.0));
}

/// A light at a black color gives nothing, neither itself nor a flare. One that
/// is not `dynamic` shows its flare alone.
#[test]
fn a_black_light_and_one_for_its_flare_alone_do_not_shine() {
    let light = light();
    assert!(light.lit(&attached(0.0)).is_none() && light.flare_glow(&attached(0.0), [0.0; 3]).is_none());
    let shining = light.lit(&attached(1.0)).expect("lit");
    assert_eq!((shining.position, shining.color, shining.radius), ([5.0, 6.0, 7.0], [1.0, 0.5, 0.0], 2.0));
    let flare_only = CeLightDefinition { dynamic: false, ..light };
    assert!(flare_only.lit(&attached(1.0)).is_none());
    assert_eq!(flare_only.flare_glow(&attached(1.0), [0.0; 3]), Some(([1.0, 0.5, 0.0], 1.0)));
}

/// The value is the output's, whether the function is on or not
/// (`object_get_function_value`), and it scales the radius too.
#[test]
fn a_light_takes_the_output_of_a_function_that_is_off() {
    let off = CarriedNow { scales: [FunctionValue { value: 0.5, on: false }, FunctionValue::ON], ..attached(1.0) };
    let light = CeLightDefinition { radius_modifier: [0.0, 1.0], ..light() };
    let lit = light.lit(&off).expect("lit");
    assert_eq!((lit.color, lit.radius), ([0.5, 0.25, 0.0], 1.0));
}

/// The change color tints by the alphas of the two colors: wholly without any,
/// not at all at 1.
#[test]
fn a_change_color_tints_by_the_alphas() {
    let tinted = |alpha: f32| {
        let bound = [1.0, 0.5, 0.0, alpha];
        let light = CeLightDefinition { color_lower: bound, color_upper: bound, ..light() };
        light.lit(&CarriedNow { change_color: Some([0.5, 1.0, 1.0]), ..attached(0.5) }).expect("lit").color
    };
    assert_eq!(tinted(0.0), [0.5, 0.5, 0.0]);
    assert_eq!(tinted(1.0), [1.0, 0.5, 0.0]);
}

/// One that an effect made goes out over its duration, is there in its last tick
/// and gone in the next. Its color is that of the two bounds alone, and it
/// shines though the tag is not `dynamic`.
#[test]
fn an_effects_light_fades_by_its_age_and_then_is_gone() {
    let light = CeLightDefinition { dynamic: false, duration_ticks: 30.0, falloff: TransitionFunction::Linear, ..light() };
    let color = |ticks| light.lit(&made_by_effect(ticks)).map(|lit| lit.color);
    assert_eq!(color(0), Some([0.5, 0.25, 0.0]));
    assert!(color(15).is_some_and(|color| (color[0] - 0.25).abs() < 1e-6), "{:?}", color(15));
    assert!(light.flare_glow(&made_by_effect(29), [0.0; 3]).is_some());
    let steady = CeLightDefinition { color_lower: [1.0; 4], color_upper: [1.0; 4], ..light };
    assert!(steady.lit(&made_by_effect(30)).is_some() && steady.lit(&made_by_effect(31)).is_none());
}

/// A blend that lands on a hue of exactly 1 writes nothing into the light's own
/// color: a new light is black there, one that was lit keeps the color of the
/// frame before. The control: at any other hue what it had does not count.
#[test]
fn a_hue_of_one_keeps_the_color_of_the_frame_before() {
    let light = CeLightDefinition {
        color_lower: [1.0, 0.0, 1.0, 1.0],
        color_upper: [1.0, 1.0, 0.0, 1.0],
        interpolation: RgbInterpolation { hsv: true, long_way: false },
        ..light()
    };
    assert!(light.lit(&attached(0.5)).is_none(), "a new light starts black");
    let before = light.lit(&attached(0.25)).expect("another hue is written");
    let after = light.lit_after(&attached(0.5), Some(&before)).expect("kept");
    assert_eq!(after.color, before.color);
    assert_eq!(light.lit_after(&attached(0.25), Some(&after)), Some(before));
}

/// It is looked for twice as far as it shines where it has a specular light,
/// and as far as its flare alone is seen where that is farther.
#[test]
fn the_specular_light_and_the_flare_widen_its_reach() {
    let here = attached(0.0);
    let both = CeLightDefinition { radius_modifier: [3.0, 1.0], ..light() };
    assert_eq!(both.reach(&here).radius, 12.0);
    let plain = CeLightDefinition { no_specular: true, ..both.clone() };
    assert_eq!((plain.reach(&here).center, plain.reach(&here).radius), ([5.0, 6.0, 7.0], 6.0));
    assert_eq!(CeLightDefinition { flare_only_radius: 7.0, ..plain }.reach(&here).radius, 7.0);
    assert_eq!(CeLightDefinition { flare_only_radius: 7.0, ..both }.reach(&here).radius, 12.0);
}

/// `rasterizer_set_model_lighting_point_light`'s constants: with a cone the
/// slope and offset between its cosines, without one 0 and 1.
#[test]
fn a_point_light_has_the_games_constants() {
    let round = CeLitLight { radius: 2.0, color: [1.0, 0.5, 0.0], ..lit(1.0, 1.0) };
    assert_eq!(round.point_rows(), [[1.0, 0.0, 0.0, 0.25], [0.0, -1.0, 0.0, 0.0], [1.0, 0.5, 0.0, 1.0]]);
    let cone = CeLitLight { angles: [0.0, FRAC_PI_3], ..round };
    let [_, forward, color] = cone.point_rows();
    assert!((forward[3] - 2.0).abs() < 1e-6 && (color[3] + 1.0).abs() < 1e-6, "{forward:?} {color:?}");
}

/// An object takes two lights that reach it, in the order found; a third that
/// scores higher takes the weakest's place, and one out of reach none.
#[test]
fn an_object_takes_the_two_strongest_lights_in_reach() {
    let rows = |lights: &[CeLitLight]| point_light_rows(lights, [0.0; 3], 0.5);
    let (dim, near) = (lit(1.0, 0.2), lit(2.0, 1.0));
    let far = CeLitLight { radius: 1.0, ..lit(50.0, 1.0) };
    assert_eq!(rows(std::slice::from_ref(&far)), [[0.0; 4]; CE_POINT_LIGHT_ROWS]);
    let both = rows(&[dim.clone(), far, near.clone()]);
    assert_eq!((both[0][0], both[3][0], both[3][3]), (1.0, 2.0, 0.01), "the dim one, found first, keeps slot 0");
    let third = rows(&[dim.clone(), near.clone(), lit(0.0, 1.0)]);
    assert_eq!((third[0][0], third[3][0]), (0.0, 2.0));
    let dimmer = rows(&[near, dim, lit(0.5, 0.1)]);
    assert_eq!((dimmer[0][0], dimmer[3][0]), (2.0, 1.0));
}

#[test]
fn an_object_can_take_a_light_that_was_dark_on_the_first_frame() {
    let flicker = light();
    let steady = [lit(1.0, 0.2), lit(2.0, 1.0)];
    let rows = |value| {
        let candidate = flicker.lit(&attached(value));
        point_light_rows(steady.iter().chain(&candidate), [5.0, 6.0, 7.0], 0.5)
    };
    let dark = rows(0.0);
    let lit = rows(1.0);
    assert_ne!(dark, lit);
    assert_eq!(lit[2][..3], [1.0, 0.5, 0.0]);
    assert_eq!(dark, rows(0.0));
}
