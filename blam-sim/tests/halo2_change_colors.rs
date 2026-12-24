//! Change colors from outside the crate: the blend they are made with, the
//! pick, the functions, and Halo 2's elite as the kit has it.
//!
//! The kit's root comes from `BLAM_TEST_H2EK` through
//! `blam_tags::test_kits`; without it the elite is left out.

use blam_sim::objects::object_change_colors::{ChangeColorFunction, ChangeColors, ColorPick, InitialColor, change_colors_at};
use blam_sim::objects::object_functions::{FunctionName, FunctionsAt};
use blam_sim::tag_files::TagKit;
use blam_tags::game::GameId;
use blam_tags::math::RealRgbColor;
use blam_tags::math::color_math::{RgbInterpolation, hsv_to_rgb_halo2, rgb_colors_interpolate_halo2, rgb_to_hsv};
use blam_tags::tag_file_backends::TagSource;
use blam_tags::test_kits::{definitions_root, kit_tags};

fn close(a: [f32; 3], b: [f32; 3]) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() < 1e-4)
}

#[test]
fn hsv_round_trips_and_takes_the_short_way() {
    for c in [[0.2, 0.5, 0.9], [1.0, 0.0, 0.0], [0.3, 0.3, 0.3], [0.9, 0.8, 0.1]] {
        assert!(close(hsv_to_rgb_halo2(rgb_to_hsv(c)), c), "{c:?}");
    }
    // Magenta-ish (hue 0.9) to orange (hue 0.08): the short way passes
    // through red (hue 0), the long way through green and blue.
    let a = hsv_to_rgb_halo2([0.9, 1.0, 1.0]);
    let b = hsv_to_rgb_halo2([0.08, 1.0, 1.0]);
    let flags = |hsv, long_way| RgbInterpolation { hsv, long_way };
    let short = rgb_colors_interpolate_halo2(flags(true, false), a, b, 0.5);
    let long = rgb_colors_interpolate_halo2(flags(true, true), a, b, 0.5);
    let hue = |c| rgb_to_hsv(c)[0];
    assert!(hue(short) < 0.02 || hue(short) > 0.98, "short way through red: {short:?}");
    assert!((hue(long) - 0.49).abs() < 0.02, "long way through cyan: {long:?}");
    // Linear (no HSV) is the plain mix.
    assert!(close(rgb_colors_interpolate_halo2(flags(false, false), [0.0; 3], [1.0, 0.5, 0.0], 0.5), [0.5, 0.25, 0.0]));
}

fn initial(value: f32, variant: &str) -> InitialColor {
    InitialColor { channel: 0, weight: 1.0, lower: [value, 0.0, 0.0], upper: [value, 0.0, 0.0], variant: variant.to_owned() }
}

fn made_at(origin: [f32; 3], variant: Option<&str>) -> ColorPick<'_> {
    ColorPick { game: GameId::Halo2, origin, variant, placed: None }
}

#[test]
fn overrides_win_and_white_without_permutations() {
    let colors = ChangeColors { initial: vec![initial(0.5, "")], ..ChangeColors::default() };
    let color = |red, green, blue| RealRgbColor { red, green, blue };
    let placed = [color(0.1, 0.2, 0.3), color(1.0, 1.0, 1.0), color(1.0, 1.0, 1.0), color(1.0, 1.0, 1.0)];
    let by = made_at([1.0, 2.0, 3.0], None);
    let overridden = colors.pick(&ColorPick { placed: Some(&placed), ..by });
    assert_eq!(overridden, [[0.1, 0.2, 0.3], [1.0; 3], [1.0; 3], [1.0; 3]]);
    // Without the override the permutation is taken.
    let picked = colors.pick(&by);
    assert!(close(picked[0], [0.5, 0.0, 0.0]), "{:?}", picked[0]);
}

#[test]
fn the_pick_follows_the_origin_and_the_variant() {
    let colors = ChangeColors { initial: vec![initial(0.1, "red"), initial(0.2, "red"), initial(0.9, "blue")], ..ChangeColors::default() };
    let first = |origin, variant| colors.pick(&made_at(origin, variant))[0];
    // The hash of (0, 0, 0) is 0 for the first color: the first fitting one.
    assert!(close(first([0.0; 3], Some("red")), [0.1, 0.0, 0.0]));
    // An origin whose hash lands past half the weight takes the second.
    let x = 0.75 / 315.89313;
    let hash = (x * 315.89313f32).abs() % 1.0;
    assert!(hash > 0.5, "{hash}");
    assert!(close(first([x, 0.0, 0.0], Some("red")), [0.2, 0.0, 0.0]));
    // Another variant never takes a red permutation; no variant takes none
    // of them (all are named) and stays white.
    assert!(close(first([x, 0.0, 0.0], Some("blue")), [0.9, 0.0, 0.0]));
    assert_eq!(first([x, 0.0, 0.0], None), [1.0; 3]);
}

#[test]
fn functions_scale_and_darken() {
    let function = |scale: &str, darken: &str| ChangeColorFunction {
        lower: [0.0, 0.0, 1.0],
        upper: [1.0, 0.0, 0.0],
        darken_by: FunctionName::of(darken),
        scale_by: FunctionName::of(scale),
        ..ChangeColorFunction::default()
    };
    let functions = [vec![function("", "dim"), function("heat", "")], Vec::new(), vec![function("", "")]];
    let chosen = [[0.5; 3]; 4];
    let values = [(FunctionName::of("heat"), 0.25), (FunctionName::of("dim"), 0.5)];
    let out = change_colors_at(chosen, &functions, FunctionsAt::fixed(&values));
    assert!(close(out[0], [0.125, 0.0, 0.375]), "every scale before every darkening: {:?}", out[0]);
    assert_eq!(out[1..], [[0.5; 3]; 3], "a color without functions, or whose functions name none, stays as chosen");
    // A function the object does not have reads 0: `dim` missing blacks it out.
    let missing = change_colors_at(chosen, &functions, FunctionsAt::fixed(&values[..1]));
    assert_eq!(missing[0], [0.0; 3]);
}

#[test]
fn kit_elite_change_colors() {
    let Some(root) = kit_tags("BLAM_TEST_H2EK") else { return };
    // A Halo 2 tag is classic: it reads through its group's layout, as stored.
    let source = TagSource::LooseFolder { root, game: Some(GameId::Halo2), definitions_root: definitions_root() };
    let tags = TagKit::of_source(&source, &definitions_root()).tags();
    let elite = tags.raw((b"bipd", r"objects\characters\elite\elite")).expect("the elite");
    let colors = ChangeColors::read(&elite.root(), GameId::Halo2);
    let of_first: Vec<&InitialColor> = colors.initial.iter().filter(|color| color.channel == 0).collect();
    assert_eq!((of_first.len(), of_first[0].variant.as_str()), (19, "minor_scl"));
    // The elite's block has four colors (the shader counts them all); only
    // the first two have initial permutations, 19 each (read from the tag).
    assert_eq!((colors.count, colors.shader_count()), (4, 4));
    let of_channel = |channel| colors.initial.iter().filter(|color| color.channel == channel).count();
    assert_eq!([1, 2, 3].map(of_channel), [19, 0, 0]);
    assert_eq!(colors.pick(&made_at([10.0, 20.0, 3.0], Some("minor_scl")))[2..], [[1.0; 3]; 2], "a color without permutations stays white");
    // Only its own permutation fits `minor_scl`, and y = 20 puts the share
    // between its bounds at 0: its lower bound.
    let picked = colors.pick(&made_at([10.0, 20.0, 3.0], Some("minor_scl")))[0];
    assert!(close(picked, of_first[0].lower), "{picked:?}, not {:?}", of_first[0].lower);
    assert_ne!(picked, [1.0; 3]);
    // No variant fits none of the named permutations.
    assert_eq!(colors.pick(&made_at([10.0, 20.0, 3.0], None))[0], [1.0; 3]);
}
