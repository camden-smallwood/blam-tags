//! W9b's change colour gates (`object_change_colors`):
//!
//! - the HSV pair round-trips, and the short-way hue interpolation crosses
//!   red where the long way does not (the control);
//! - a placement's override wins over the pick; a colour with no
//!   permutation stays white (the control: a permutation moves it);
//! - the pick follows the origin's hash and the variant (a permutation for
//!   another variant is never taken);
//! - the functions: `scale by` moves the colour by the function's value,
//!   `darken by` scales it, a missing function reads 0;
//! - the kit's elite: four change colours, its permutations named by
//!   variant, its model's variants read; an elite placed as `minor_scl`
//!   picks a `minor_scl` permutation, and two origins differ.
//!
//! Kit from `BLAM_TEST_H2EK` (root) through `blam_tags::test_kits`. Release
//! only.

use blam_sim::objects::object_change_colors::{
    ChangeColorDefinition, ChangeColorFunction, Halo2ChangeColors, choose_change_colors, compute_change_colors, halo2_change_colors_load,
};
use blam_tags::math::color_math::{RgbInterpolation, hsv_to_rgb_halo2, rgb_colors_interpolate_halo2, rgb_to_hsv};
use blam_sim::objects::object_definitions::InitialPermutation;
use blam_sim::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::game::GameId;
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

fn permutation(weight: f32, value: f32, variant: &str) -> InitialPermutation {
    InitialPermutation { weight, lower: [value, 0.0, 0.0], upper: [value, 0.0, 0.0], variant: variant.to_owned() }
}

#[test]
fn overrides_win_and_white_without_permutations() {
    let definition = Halo2ChangeColors {
        colors: vec![
            ChangeColorDefinition { permutations: vec![permutation(1.0, 0.5, "")], functions: Vec::new() },
            ChangeColorDefinition::default(),
        ],
        ..Halo2ChangeColors::default()
    };
    let overrides = [[0.1, 0.2, 0.3], [0.0; 3], [0.0; 3], [0.0; 3]];
    let out = choose_change_colors(&definition, [1.0, 2.0, 3.0], None, 0b0001, &overrides);
    assert_eq!(out[0], [0.1, 0.2, 0.3], "the override");
    assert_eq!(out[1], [1.0; 3], "no permutation: white");
    assert_eq!(out[2], [1.0; 3], "no change colour at all: white");
    // The control: without the override the permutation is taken.
    let picked = choose_change_colors(&definition, [1.0, 2.0, 3.0], None, 0, &overrides);
    assert!(close(picked[0], [0.5, 0.0, 0.0]), "{:?}", picked[0]);
}

#[test]
fn the_pick_follows_the_origin_and_the_variant() {
    let definition = Halo2ChangeColors {
        colors: vec![ChangeColorDefinition {
            permutations: vec![permutation(1.0, 0.1, "red"), permutation(1.0, 0.2, "red"), permutation(1.0, 0.9, "blue")],
            functions: Vec::new(),
        }],
        ..Halo2ChangeColors::default()
    };
    let none = [[0.0; 3]; 4];
    // r₁ for origin (0, 0, 0), colour 0 is 0: the first fitting one.
    assert!(close(choose_change_colors(&definition, [0.0; 3], Some("red"), 0, &none)[0], [0.1, 0.0, 0.0]));
    // An origin whose hash lands past half the weight takes the second.
    let x = 0.75 / 315.89313;
    let r1 = (x * 315.89313f32).abs() % 1.0;
    assert!(r1 > 0.5, "{r1}");
    assert!(close(choose_change_colors(&definition, [x, 0.0, 0.0], Some("red"), 0, &none)[0], [0.2, 0.0, 0.0]));
    // Another variant never takes a red permutation; no variant takes none
    // of them (all are named) and stays white.
    assert!(close(choose_change_colors(&definition, [x, 0.0, 0.0], Some("blue"), 0, &none)[0], [0.9, 0.0, 0.0]));
    assert_eq!(choose_change_colors(&definition, [x, 0.0, 0.0], None, 0, &none)[0], [1.0; 3]);
}

#[test]
fn functions_scale_and_darken() {
    let function = |scale: Option<&str>, darken: Option<&str>| ChangeColorFunction {
        blend_in_hsv: false,
        more_colors: false,
        lower: [0.0, 0.0, 1.0],
        upper: [1.0, 0.0, 0.0],
        darken_by: darken.map(str::to_owned),
        scale_by: scale.map(str::to_owned),
    };
    let definition = Halo2ChangeColors {
        colors: vec![ChangeColorDefinition { permutations: Vec::new(), functions: vec![function(Some("heat"), None), function(None, Some("dim"))] }],
        ..Halo2ChangeColors::default()
    };
    let chosen = [[0.5; 3]; 4];
    let values = |name: &str| match name {
        "heat" => Some(0.25),
        "dim" => Some(0.5),
        _ => None,
    };
    let out = compute_change_colors(&definition, &chosen, &values);
    assert!(close(out[0], [0.125, 0.0, 0.375]), "{:?}", out[0]);
    assert_eq!(out[1], [0.5; 3], "a colour the definition lacks keeps its chosen value");
    // A function the object does not have reads 0: `dim` missing blacks it out.
    let missing = compute_change_colors(&definition, &chosen, &|name| (name == "heat").then_some(0.25));
    assert_eq!(missing[0], [0.0; 3]);
    // The control: no functions, no change.
    let plain = Halo2ChangeColors { colors: vec![ChangeColorDefinition::default()], ..Halo2ChangeColors::default() };
    assert_eq!(compute_change_colors(&plain, &chosen, &values), chosen);
}

#[test]
fn kit_elite_change_colors() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let kit = BackendTags::kit_folder(GameId::Halo2, tags, definitions_root());
    let mut warnings = Vec::new();
    let elite = TagReference { group: Some(u32::from_be_bytes(*b"bipd")), path: "objects\\characters\\elite\\elite".to_owned() };
    let colors = halo2_change_colors_load(&kit, &elite, &mut warnings).expect("the elite");
    eprintln!("elite: {} change colours, variants {:?}, default {:?}, warnings {warnings:?}", colors.colors.len(), colors.model_variants, colors.default_variant);
    assert_eq!(colors.colors.len(), 4);
    assert_eq!(colors.colors[0].permutations.len(), 19);
    assert_eq!(colors.colors[0].permutations[0].variant, "minor_scl");
    assert!(colors.model_variants.iter().any(|v| v == "minor_scl"), "the model declares minor_scl");
    assert_eq!(colors.variant(Some("minor_scl")), Some("minor_scl"));
    assert_eq!(colors.variant(Some("no_such_variant")), colors.default_variant.as_deref().filter(|d| colors.model_variants.iter().any(|v| v.eq_ignore_ascii_case(d))));
    let none = [[0.0; 3]; 4];
    let a = choose_change_colors(&colors, [10.0, 20.0, 3.0], Some("minor_scl"), 0, &none);
    // minor_scl's own permutation is the only one fitting colour 0, and y =
    // 20 puts r₂ at 0: its lower bound (through the HSV round trip).
    let p = &colors.colors[0].permutations[0];
    assert!(close(a[0], p.lower), "{:?} vs {:?}", a[0], p.lower);
    assert_ne!(a[0], [1.0; 3]);
    // The control: an unknown variant fits none of the named permutations.
    let other = choose_change_colors(&colors, [10.0, 20.0, 3.0], None, 0, &none);
    assert_eq!(other[0], [1.0; 3]);
    // The kit's tag: missing is an error.
    assert!(halo2_change_colors_load(&kit, &TagReference { group: Some(u32::from_be_bytes(*b"bipd")), path: "objects\\characters\\elite\\no_such".to_owned() }, &mut warnings).is_none());
}
