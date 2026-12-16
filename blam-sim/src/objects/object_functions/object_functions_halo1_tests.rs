//! Tests of `object_functions_halo1` (moved from Baboon's ce/functions).


// The imports the module these tests were written in had.
#[allow(unused_imports)]
use blam_tags::{TagFieldData, TagFile, TagStruct};
#[allow(unused_imports)]
use blam_tags::math::color_math::hsv_interpolate;
#[allow(unused_imports)]
use crate::tag_files::tag_fields::has_flag;
#[allow(unused_imports)]
use crate::game::game_time::TICKS_PER_SECOND;
#[allow(unused_imports)]
use crate::objects::object_functions::ChangeColors;
#[allow(unused_imports)]
use crate::objects::object_functions::ChangePermutation;
#[allow(unused_imports)]
use crate::tag_files::tag_options_halo1::CeOption;
#[allow(unused_imports)]
use crate::tag_files::tag_options_halo1::PeriodicFunction;
#[allow(unused_imports)]
use crate::tag_files::tag_options_halo1::TransitionFunction;
#[allow(unused_imports)]
use crate::tag_files::tag_options_halo1::ce_options;
#[allow(unused_imports)]
use crate::math::periodic_functions_halo1::periodic_evaluate;
#[allow(unused_imports)]
use crate::math::function_definitions_halo1::transition_evaluate;

#[allow(unused_imports)]
use crate::objects::object_functions::object_functions_halo1::*;

use PeriodicFunction::{One, Slide, Spark};

/// Values with the object's inputs at `inputs` and no outputs yet.
fn inputs(inputs: [f32; 4]) -> SourceValues {
    SourceValues {
        inputs,
        outputs: [0.0; 4],
    }
}

fn function(function: PeriodicFunction) -> CeFunction {
    CeFunction {
        invert: false,
        additive: false,
        rate: 1.0,
        scale_period_by: Source::None,
        function,
        scale_function_by: Source::None,
        wobble_function: One,
        wobble_rate: 0.0,
        wobble_magnitude: 0.0,
        square_threshold: 0.0,
        steps: 0,
        sawtooth: 0,
        add: Source::None,
        scale_result_by: Source::None,
        map_to: TransitionFunction::Linear,
        bounds_mode: BoundsMode::Clip,
        bounds: [0.0, 1.0],
        scale_by: 0.0,
        usage: String::new(),
        always_active: false,
        turn_off_with: None,
    }
}

#[test]
fn a_source_option_names_an_input_or_an_output() {
    assert_eq!(Source::of(SourceOption::None), Source::None);
    assert_eq!(Source::of(SourceOption::AIn), Source::In(0));
    assert_eq!(Source::of(SourceOption::DIn), Source::In(3));
    assert_eq!(Source::of(SourceOption::AOut), Source::Out(0));
    assert_eq!(Source::of(SourceOption::DOut), Source::Out(3));
}

#[test]
fn a_shield_glow_rests_at_nothing_and_rises_with_its_input() {
    let glow = CeFunction {
        scale_function_by: Source::In(0),
        map_to: TransitionFunction::VeryEarly,
        ..function(One)
    };
    let objects = CeObjectFunctions {
        functions: vec![glow],
        ..Default::default()
    };
    assert_eq!(objects.outputs(&[0.0; 4], 3.0)[0], 0.0);
    // `transition_function_evaluate` reads a byte table: within a step of it.
    assert!(
        (objects.outputs(&[0.5, 0.0, 0.0, 0.0], 3.0)[0] - 0.5f32.powf(0.25)).abs()
            < 1.0 / 255.0
    );
}

#[test]
fn a_function_goes_off_at_its_lower_bound_or_with_the_one_it_names() {
    let input = CeFunction {
        scale_function_by: Source::In(0),
        ..function(One)
    };
    let lasting = CeFunction {
        always_active: true,
        ..input.clone()
    };
    let follower = CeFunction {
        turn_off_with: Some(0),
        ..function(One)
    };
    let objects = CeObjectFunctions {
        functions: vec![input, lasting, follower],
        ..Default::default()
    };
    let (_, rested) = objects.outputs_active(&[0.0; 4], 0.0);
    assert_eq!(rested, [false, true, false, false]);
    let (_, raised) = objects.outputs_active(&[0.5, 0.0, 0.0, 0.0], 0.0);
    assert_eq!(raised, [true, true, true, false]);
}

#[test]
fn a_sawtooth_wraps_at_one_over_one_less_than_its_count() {
    let values = inputs([0.7, 0.0, 0.0, 0.0]);
    let input = CeFunction {
        scale_function_by: Source::In(0),
        ..function(One)
    };
    let three = CeFunction {
        sawtooth: 3,
        ..input.clone()
    };
    assert!((three.evaluate(&values, 0.0) - 0.2).abs() < 1e-5);
    // One tooth is no sawtooth at all.
    let one = CeFunction {
        sawtooth: 1,
        ..input
    };
    assert!((one.evaluate(&values, 0.0) - 0.7).abs() < 1e-5);
}

#[test]
fn a_later_function_can_read_an_earlier_output() {
    let first = CeFunction {
        scale_function_by: Source::In(0),
        ..function(One)
    };
    let second = CeFunction {
        scale_function_by: Source::Out(0),
        invert: true,
        ..function(One)
    };
    let objects = CeObjectFunctions {
        functions: vec![first, second],
        ..Default::default()
    };
    assert_eq!(objects.outputs(&[1.0, 0.0, 0.0, 0.0], 0.0)[..2], [1.0, 0.0]);
}

#[test]
fn square_steps_and_normalized_bounds_shape_the_value() {
    let values = inputs([0.7, 0.0, 0.0, 0.0]);
    let input = CeFunction {
        scale_function_by: Source::In(0),
        ..function(One)
    };
    let square = CeFunction {
        square_threshold: 0.5,
        ..input.clone()
    };
    assert_eq!(square.evaluate(&values, 0.0), 1.0);
    let steps = CeFunction {
        steps: 3,
        ..input.clone()
    };
    assert_eq!(steps.evaluate(&values, 0.0), 1.0);
    let normalized = CeFunction {
        bounds_mode: BoundsMode::ClipAndNormalize,
        bounds: [0.5, 1.0],
        ..input
    };
    assert!((normalized.evaluate(&values, 0.0) - 0.4).abs() < 1e-5);
}

/// The crewman's `blinking`, as an Xbox map bakes it: bounds 0.8 to 1 that
/// normalize, so its spark only shows at the top of each cycle.
#[test]
fn a_blink_rests_shut_off_and_peaks_at_one() {
    let blink = CeFunction {
        scale_function_by: Source::In(0),
        bounds_mode: BoundsMode::ClipAndNormalize,
        bounds: [0.8, 1.0],
        ..function(Spark)
    };
    let values = inputs([1.0, 0.0, 0.0, 0.0]);
    assert_eq!(blink.evaluate(&values, 0.0), 0.0);
    let top = (0..4000)
        .map(|step| blink.evaluate(&values, step as f32 * 0.01))
        .fold(0.0, f32::max);
    assert!(top > 0.9, "{top}");
}

#[test]
fn an_additive_function_wraps_as_its_ticks_add_up() {
    let values = inputs([0.25, 0.0, 0.0, 0.0]);
    let adding = CeFunction {
        additive: true,
        scale_function_by: Source::In(0),
        ..function(One)
    };
    assert!((adding.output(&values, 1.0 / 30.0).0 - 0.25).abs() < 1e-4);
    assert!((adding.output(&values, 3.0 / 30.0).0 - 0.75).abs() < 1e-4);
    assert!(adding.output(&values, 5.0 / 30.0).0 < 0.26);
    assert!(
        CeFunction {
            additive: true,
            ..function(One)
        }
        .moves()
    );
}

#[test]
fn inputs_set_on_one_object_do_not_carry_to_another() {
    let objects = CeObjectFunctions {
        inputs: [1.0, 0.0, 0.0, 0.0],
        ..Default::default()
    };
    let set = CeFunctionInputs::from([((7, 0), [0.25; 4])]);
    assert_eq!(objects.inputs_for(&set, (7, 0)), [0.25; 4]);
    assert_eq!(objects.inputs_for(&set, (8, 0)), [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(objects.inputs_for(&set, (7, 1)), [1.0, 0.0, 0.0, 0.0]);
}

#[test]
fn an_input_reaches_a_read_output_through_another_output() {
    let first = CeFunction {
        scale_function_by: Source::In(1),
        ..function(One)
    };
    let second = CeFunction {
        add: Source::Out(0),
        ..function(One)
    };
    let third = CeFunction {
        scale_result_by: Source::In(2),
        ..function(One)
    };
    let objects = CeObjectFunctions {
        functions: vec![first, second, third],
        ..Default::default()
    };
    assert_eq!(
        objects.inputs_reaching([false, true, false, false]),
        [false, true, false, false]
    );
    assert_eq!(
        objects.inputs_reaching([false, false, true, false]),
        [false, false, true, false]
    );
    assert_eq!(objects.inputs_reaching([false; 4]), [false; 4]);
}

#[test]
fn only_a_running_function_moves() {
    let objects = CeObjectFunctions {
        functions: vec![function(One)],
        ..Default::default()
    };
    assert!(!objects.move_at_rest());
    let objects = CeObjectFunctions {
        functions: vec![function(Slide)],
        ..Default::default()
    };
    assert!(objects.move_at_rest());
}

fn permutation(weight: f32, lower: [f32; 3], upper: [f32; 3]) -> ChangePermutation {
    ChangePermutation {
        weight,
        lower,
        upper,
        variant: String::new(),
    }
}

#[test]
fn a_ce_object_at_the_origin_picks_by_channel() {
    let red = [1.0, 0.0, 0.0];
    let blue = [0.0, 0.0, 1.0];
    let list = [permutation(0.3, red, red), permutation(0.7, blue, blue)];
    // Channel 0 hashes to 0, and 1 to 0.129: both inside the first share.
    assert_eq!(ce_change_color(&list, 0), red);
    assert_eq!(ce_change_color(&list, 1), red);
    // Channel 3 hashes to 0.387, into the second.
    assert_eq!(ce_change_color(&list, 3), blue);
    assert_eq!(ce_change_color(&[], 3), [1.0; 3]);
    // No weights shares evenly: 0.387 is the first of two.
    let even = [permutation(0.0, red, red), permutation(0.0, blue, blue)];
    assert_eq!(ce_change_color(&even, 3), red);
}
