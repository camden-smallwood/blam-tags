//! Tests of [`object_functions_halo1`](super).

use std::sync::Arc;

use blam_tags::TagOptions;

use PeriodicFunction::{One, Slide, Spark};

use super::*;
use crate::objects::object_functions::read::ObjectFunctions;
use crate::objects::object_functions::state::{ObjectFunctionState, OnSpan};
use crate::objects::object_placement::ObjectIndex;

/// A definition with these functions, whose `A in` to `D in` are `alive`,
/// `power`, `position` and nothing.
fn definition(functions: Vec<CeObjectFunction>) -> CeObjectFunctions {
    let inputs = ["alive", "power", "position", "none"].map(CeFunctionSource::of);
    let mut functions = functions.into_iter();
    CeObjectFunctions::new(inputs, [1.0, 1.0, 0.0, 0.0], std::array::from_fn(|_| functions.next()))
}

/// Object 0 of that definition with `A in` to `C in` at `inputs`.
fn object(functions: Vec<CeObjectFunction>, inputs: [f32; 3]) -> ObjectFunctionState {
    ObjectFunctionState::new(Some(Arc::new(ObjectFunctions::Ce(Box::new(definition(functions))))), set(inputs), ObjectIndex(0))
}

fn set(values: [f32; 3]) -> FunctionInputs {
    let mut inputs = FunctionInputs::default();
    for (name, value) in ["alive", "power", "position"].into_iter().zip(values) {
        inputs.set(FunctionName::of(name), Some(value));
    }
    inputs
}

fn output(state: &ObjectFunctionState, slot: usize, time: f64) -> f32 {
    state.value_at(FunctionName::HALO1_OUTPUTS[slot], time).value
}

/// `function`'s value for `A in` at `input`, `time` seconds in.
fn evaluate(function: &CeObjectFunction, input: f32, time: f64) -> f32 {
    let inputs = [input, 0.0, 0.0, 0.0];
    function.evaluate(Values { inputs: &inputs, outputs: &[FunctionValue::OFF; 4] }, time).value
}

/// Its input as it is.
fn through() -> CeObjectFunction {
    CeObjectFunction { scale_function_by: ReadsFrom::Input(0), ..test_function(One) }
}

#[test]
fn a_source_option_names_an_input_or_an_output() {
    assert_eq!(ReadsFrom::of(SourceOption::None), ReadsFrom::Nothing);
    assert_eq!([SourceOption::AIn, SourceOption::DIn].map(ReadsFrom::of), [ReadsFrom::Input(0), ReadsFrom::Input(3)]);
    assert_eq!([SourceOption::AOut, SourceOption::DOut].map(ReadsFrom::of), [ReadsFrom::Output(0), ReadsFrom::Output(3)]);
}

/// Every name an `A in` can list in any type is one the crate knows, so that
/// none is taken for `none`.
#[test]
fn every_export_a_type_lists_has_a_name() {
    let definitions = blam_tags::test_kits::definitions_root().join("haloce_mcc");
    let groups = ["biped", "vehicle", "weapon", "equipment", "garbage", "projectile", "scenery", "device_machine", "device_control"];
    for group in groups {
        let tag = TagFile::new(definitions.join(format!("{group}.json"))).expect(group);
        for level in struct_chain(&tag).expect(group) {
            let Some(TagOptions::Enum { names, .. }) = level.field("A in").and_then(|field| field.options()) else { continue };
            for option in names.into_iter().filter(|option| *option != "none") {
                assert!(CeFunctionSource::of(option).name().is_some(), "{group}: {option}");
            }
        }
    }
    assert_eq!(CeFunctionSource::of("none"), CeFunctionSource(None));
    assert_eq!(CeFunctionSource::of("body vitality").name(), Some(FunctionName::BODY_VITALITY));
}

#[test]
fn a_shield_glow_rests_at_nothing_and_rises_with_its_input() {
    let glow = CeObjectFunction { map_to: TransitionFunction::VeryEarly, ..through() };
    assert_eq!(evaluate(&glow, 0.0, 3.0), 0.0);
    // `transition_function_evaluate` reads a byte table: within a step of it.
    assert!((evaluate(&glow, 0.5, 3.0) - 0.5f32.powf(0.25)).abs() < 1.0 / 255.0);
}

#[test]
fn a_function_goes_off_at_its_lower_bound_or_with_the_one_it_names() {
    let lasting = CeObjectFunction { always_active: true, ..through() };
    let follower = CeObjectFunction { turn_off_with: Some(0), ..test_function(One) };
    let functions = || vec![through(), lasting.clone(), follower.clone()];
    let on = |input: f32| {
        let object = object(functions(), [input, 0.0, 0.0]);
        FunctionName::HALO1_OUTPUTS.map(|name| object.value_at(name, 0.0).on)
    };
    assert_eq!([on(0.0), on(0.5)], [[false, true, false, false], [true, true, true, false]]);
    let followed = definition(functions()).reaching([false, false, true, false]);
    assert_eq!(followed.0, [true, false, false, false], "the follower's value never changes, whether it is on does");
}

#[test]
fn a_sawtooth_wraps_at_one_over_one_less_than_its_count() {
    let three = CeObjectFunction { sawtooth: 3, ..through() };
    assert!((evaluate(&three, 0.7, 0.0) - 0.2).abs() < 1e-5);
    // One tooth is no sawtooth at all.
    let one = CeObjectFunction { sawtooth: 1, ..through() };
    assert!((evaluate(&one, 0.7, 0.0) - 0.7).abs() < 1e-5);
}

#[test]
fn a_later_function_can_read_an_earlier_output() {
    let second = CeObjectFunction { scale_function_by: ReadsFrom::Output(0), invert: true, ..test_function(One) };
    let object = object(vec![through(), second], [1.0, 0.0, 0.0]);
    assert_eq!([output(&object, 0, 0.0), output(&object, 1, 0.0)], [1.0, 0.0]);
}

#[test]
fn square_steps_and_normalized_bounds_shape_the_value() {
    let square = CeObjectFunction { square_threshold: 0.5, ..through() };
    assert_eq!(evaluate(&square, 0.7, 0.0), 1.0);
    let steps = CeObjectFunction { steps: 3, ..through() };
    assert_eq!(evaluate(&steps, 0.7, 0.0), 1.0);
    let normalized = CeObjectFunction { bounds_mode: BoundsMode::ClipAndNormalize, bounds: [0.5, 1.0], ..through() };
    assert!((evaluate(&normalized, 0.7, 0.0) - 0.4).abs() < 1e-5);
}

/// The crewman's `blinking`, as an Xbox map bakes it: bounds 0.8 to 1 that
/// normalize, so its spark only shows at the top of each cycle.
#[test]
fn a_blink_rests_shut_off_and_peaks_at_one() {
    let blink = CeObjectFunction {
        scale_function_by: ReadsFrom::Input(0),
        bounds_mode: BoundsMode::ClipAndNormalize,
        bounds: [0.8, 1.0],
        ..test_function(Spark)
    };
    assert_eq!(evaluate(&blink, 1.0, 0.0), 0.0);
    let top = (0..4000).map(|step| evaluate(&blink, 1.0, f64::from(step) * 0.01)).fold(0.0, f32::max);
    assert!(top > 0.9, "{top}");
}

/// Added once as the object is made and once each tick after, wrapping at 1;
/// any moment can be asked, in any order.
#[test]
fn an_additive_function_wraps_as_its_ticks_add_up() {
    let adding = CeObjectFunction { additive: true, ..through() };
    let object = object(vec![adding], [0.25, 0.0, 0.0]);
    let after = |ticks: u32| output(&object, 0, f64::from(ticks) / 30.0);
    assert_eq!([0, 2, 3, 4, 1, 108_002].map(after), [0.25, 0.75, 0.0, 0.25, 0.5, 0.75]);
    assert!(object.moves(FunctionName::A_OUT));
}

/// What an additive function came to stays when its input changes.
#[test]
fn an_additive_function_keeps_its_sum() {
    let adding = CeObjectFunction { additive: true, ..through() };
    let raised = object(vec![adding], [0.25, 0.0, 0.0]);
    let rested = raised.with_inputs(set([0.0; 3]), 2.0 / 30.0);
    assert_eq!([0.1, 7.0].map(|time| output(&rested, 0, time)), [0.75, 0.75]);
    assert!(!rested.moves(FunctionName::A_OUT));
    let again = rested.with_inputs(set([0.125, 0.0, 0.0]), 10.0);
    assert_eq!(output(&again, 0, 10.0 + 1.0 / 30.0), 0.875);
}

/// One that adds what another function runs through is summed tick by tick,
/// the same for one long look as for many short ones.
#[test]
fn an_additive_function_can_add_what_moves() {
    let adding = || vec![
        test_function(Slide),
        CeObjectFunction { additive: true, scale_function_by: ReadsFrom::Output(0), scale_by: 0.125, ..test_function(One) },
    ];
    let functions = definition(adding());
    let mut outputs = [FunctionValue::OFF; 4];
    let ticks: Vec<f32> = (0..100u32)
        .map(|tick| {
            functions.tick(&[0.0; 4], f64::from(tick) / 30.0, &mut outputs);
            outputs[1].value
        })
        .collect();
    let object = object(adding(), [0.0; 3]);
    for tick in [99usize, 3, 31, 60, 29, 0] {
        assert_eq!(output(&object, 1, tick as f64 / 30.0), ticks[tick], "tick {tick}");
    }
}

#[test]
fn like_objects_run_out_of_step() {
    let functions = Arc::new(ObjectFunctions::Ce(Box::new(definition(vec![test_function(Slide)]))));
    let of = |index: u32| ObjectFunctionState::new(Some(Arc::clone(&functions)), FunctionInputs::default(), ObjectIndex(index));
    // 57 ticks are 1.9 periods.
    assert!((output(&of(1), 0, 0.0) - output(&of(0), 0, 1.9)).abs() < 1e-5);
    assert!((output(&of(1), 0, 0.0) - output(&of(0), 0, 0.0)).abs() > 0.1);
}

#[test]
fn an_input_reaches_a_read_output_through_another_output() {
    let first = CeObjectFunction { scale_function_by: ReadsFrom::Input(1), ..test_function(One) };
    let second = CeObjectFunction { add: ReadsFrom::Output(0), ..test_function(One) };
    let third = CeObjectFunction { scale_result_by: ReadsFrom::Input(2), ..test_function(One) };
    let functions = definition(vec![first, second, third]);
    assert_eq!(functions.reaching([false, true, false, false]).0, [false, true, false, false]);
    assert_eq!(functions.reaching([false, false, true, false]).0, [false, false, true, false]);
    assert_eq!(functions.reaching([false; 4]).0, [false; 4]);
    assert_eq!(functions.imports(), [FunctionName::POWER, FunctionName::POSITION]);
    assert_eq!(functions.made(), &FunctionName::HALO1_OUTPUTS[..3]);
}

#[test]
fn only_a_running_function_moves() {
    let moves = |function: CeObjectFunction, input: f32| object(vec![function], [input, 0.0, 0.0]).moves(FunctionName::A_OUT);
    assert_eq!([moves(test_function(One), 1.0), moves(test_function(Slide), 1.0)], [false, true]);
    let scaled = || CeObjectFunction { scale_function_by: ReadsFrom::Input(0), ..test_function(Slide) };
    assert_eq!([moves(scaled(), 0.0), moves(scaled(), 1.0)], [false, true], "scaled by nothing it stands");
}

/// The panel and others read what the type exports by its name, too; Halo CE
/// asks no parent for any.
#[test]
fn an_export_is_read_by_name() {
    let object = object(vec![through()], [1.0, 0.25, 0.0]);
    let unset = ObjectFunctionState::new(object.functions().cloned(), FunctionInputs::default(), ObjectIndex(1));
    let read = |state: &ObjectFunctionState, name: &str| state.value_at(FunctionName::of(name), 0.0).value;
    assert_eq!([read(&object, "power"), read(&unset, "power"), read(&unset, "heat")], [0.25, 1.0, 0.0]);
    let child = unset.child_of(Arc::new(object), 0.0);
    assert_eq!([read(&child, "power"), read(&child, "B out")], [1.0, 0.0]);
    assert_eq!(child.last_on(FunctionName::A_OUT, 1.0), Some(OnSpan { begins: 0.0, ends: None }));
}

/// The object of `group` at `path` in the kit, its functions
/// as the definition reads them, and its tag.
fn kit_functions(tags: &crate::tag_files::Tags, group: [u8; 4], path: &str) -> (CeObjectFunctions, crate::tag_files::LoadedTag) {
    let group = &group;
    let tag = tags.tag((group, path)).unwrap_or_else(|error| panic!("{path}: {error}"));
    let functions = CeObjectFunctions::read(&tag.root()).unwrap_or_else(|| panic!("{path}: no functions"));
    (functions, tag)
}

/// Its four outputs at rest, `time` seconds in.
fn at_rest(functions: &CeObjectFunctions, time: f64) -> [f32; 4] {
    functions.outputs(&functions.input_values(&FunctionInputs::default()), time, &[0.0; 4]).map(|output| output.value)
}

/// With `BLAM_TEST_HCEEK`: a function's `invert` is read by the option's name,
/// though the tag stores it with help after a `#`; the plasma rifle has
/// functions with it and without.
#[test]
fn kit_functions_read_their_invert_flag() {
    let Some(kit) = crate::tag_files::test_kits::kit(blam_tags::game::GameId::HaloCe) else { return };
    let tags = kit.tags();
    let (rifle, _) = kit_functions(&tags, *b"weap", r"weapons\plasma rifle\plasma rifle");
    let functions: Vec<&CeObjectFunction> = rifle.functions.iter().flatten().collect();
    assert!(functions.iter().any(|function| function.invert), "the plasma rifle inverts a function");
    assert!(functions.iter().any(|function| !function.invert));
}

/// With `BLAM_TEST_HCEEK`: real objects at rest, by what their tags say.
#[test]
fn kit_objects_rest_where_their_inputs_put_them() {
    let Some(kit) = crate::tag_files::test_kits::kit(blam_tags::game::GameId::HaloCe) else { return };
    let tags = kit.tags();
    let biped = |path: &str| kit_functions(&tags, *b"bipd", path);
    let (cyborg, tag) = biped(r"characters\cyborg\cyborg");
    // Only the shield hit reads an output, the second, off one input.
    assert_eq!(cyborg.reaching([false, true, false, false]).0, [true, false, false, false]);
    let (group, path) = read_ce_modifier_shader(&tag).expect("a modifier shader");
    assert_eq!(group, u32::from_be_bytes(*b"spla"));
    assert!(path.ends_with("shield hit"), "{path}");
    // `recent shield damage` drives the glow a shield hit's plasma reads.
    assert_eq!(at_rest(&cyborg, 1.0)[1], 0.0);
    assert_eq!(cyborg.inputs[0].name(), Some(FunctionName::of("recent shield damage")));
    // `transition_function_evaluate` reads 1.0 from its table's entry 1022, a
    // byte short of full.
    let full = cyborg.outputs(&[1.0, 1.0, 0.0, 0.0], 1.0, &[0.0; 4])[1].value;
    assert!((full - 254.0 / 255.0).abs() < 1e-6, "{full}");
    assert_eq!(at_rest(&biped(r"characters\elite\elite").0, 1.0)[0], 0.0);
    // The sentinel's last function runs off `alive`.
    assert_eq!(at_rest(&biped(r"characters\sentinel\sentinel").0, 1.0)[3], 1.0);
    // The monitor's idle animation has no input to hold it still.
    let (monitor, _) = biped(r"characters\monitor\monitor");
    assert!(monitor.moves(&[FunctionName::HALO1_OUTPUTS[2]], &FunctionInputs::default()));
}

/// With `BLAM_TEST_HCEEK`: firing the assault rifle's trigger lights its
/// `illumination`, which one of the rifle's functions reads, and that goes
/// dark again over the trigger's illumination recovery time. Unfired, it is
/// dark.
#[test]
fn firing_the_held_rifle_lights_its_muzzle_flash() {
    use crate::items::weapons::{WeaponDefinition, WeaponShots};
    use crate::math::random_math_halo1::CeRandom;
    let Some(kit) = crate::tag_files::test_kits::kit(blam_tags::game::GameId::HaloCe) else { return };
    let tags = kit.tags();
    let (rifle, tag) = kit_functions(&tags, *b"weap", r"weapons\assault rifle\assault rifle");
    let illumination = FunctionName::of("illumination");
    assert!(rifle.inputs.iter().any(|source| source.name() == Some(illumination)), "a function reads the illumination");
    let weapon = WeaponDefinition::read(&tag.root(), blam_tags::game::GameId::HaloCe);
    let mut shots = WeaponShots::default();
    let outputs = |shots: &WeaponShots, time: f64| {
        let mut inputs = FunctionInputs::default();
        inputs.set(illumination, shots.input(&weapon, illumination, time));
        rifle.outputs(&rifle.input_values(&inputs), time, &[0.0; 4]).map(|output| output.value)
    };
    let dark = |time: f64| at_rest(&rifle, time);
    assert_eq!(shots.input(&weapon, illumination, 10.0), None, "unfired, the muzzle is dark");
    assert!(shots.fire(&weapon, 0, 1.0, 10.0, &mut CeRandom::default()).is_some(), "the trigger plays a firing effect");
    assert!(shots.input(&weapon, illumination, 10.01).is_some_and(|value| value > 0.0), "the shot lights the rifle");
    assert_ne!(outputs(&shots, 10.01), dark(10.01), "and a function with it");
    assert_eq!(shots.input(&weapon, illumination, 15.0), None, "and it goes dark");
    assert_eq!(outputs(&shots, 15.0), dark(15.0));
}
