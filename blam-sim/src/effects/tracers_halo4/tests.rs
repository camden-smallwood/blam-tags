#[allow(unused_imports)]
use crate::effects::effects::EffectTimes;
#[allow(unused_imports)]
use crate::render::render_view::{PartFollow, PlacementTurn};
#[allow(unused_imports)]
use crate::tag_files::tag_fields::{elements, has_flag};
#[allow(unused_imports)]
use crate::effects::tracer_properties_halo4::TracerPropertyExt;
use crate::effects::tracer_properties_halo4::INVALID;
use crate::effects::tracer_properties_halo4::MOST_PROFILES;
use crate::effects::tracer_properties_halo4::ORIGIN_FADED;
use crate::effects::tracer_properties_halo4::PROFILE_RANDOM;
use crate::effects::tracer_properties_halo4::TRACER_RANDOM;
use crate::effects::tracer_properties_halo4::TRACER_SEED_1;
use crate::effects::tracer_properties_halo4::TRACER_SEED_2;
use crate::effects::tracer_properties_halo4::TracerInput;
use crate::effects::tracer_properties_halo4::TracerProperty;
use crate::effects::tracer_properties_halo4::TracerState;
use crate::effects::tracer_properties_halo4::state_named;
use super::*;
use crate::math::random_math::indexed_seeds;
use blam_tags::TagFunction;
use blam_tags::tag_function::{FunctionEncoding, FunctionType, H2Function};
use std::sync::Arc;

fn function(kind: FunctionType, low: f32, high: f32) -> TagFunction {
    let mut function = H2Function::new(kind);
    function.set_clamp_range(low, high).unwrap();
    TagFunction::parse_encoded(FunctionEncoding::H2, &function.to_bytes()).unwrap()
}

fn property(kind: FunctionType, input: u8, range: u8) -> TracerProperty {
    TracerProperty {
        input: TracerInput(input),
        range: TracerInput(range),
        adds: None,
        modifier: TracerInput(0),
        function: std::sync::Arc::new(function(kind, 0.0, 1.0)),
        ends: [[0.0; 3]; 2],
        scale: 1.0,
    }
}

#[test]
fn inputs_read_by_their_names() {
    assert_eq!(state_named("profile position"), 1);
    assert_eq!(state_named("tracer random"), TRACER_RANDOM);
    assert_eq!(state_named("effect b scale"), 17);
    assert_eq!(state_named("invalid state --- please set again"), INVALID);
}

/// `profile random` takes the correlation above the highest used, and
/// `tracer random` the first free of two; a constant takes none.
#[test]
fn randoms_take_seeds_as_the_postprocess_hands_them_out() {
    let mut used = 0;
    let mut first = property(FunctionType::Identity, PROFILE_RANDOM, 0);
    first.allocate_seeds(&mut used);
    assert_eq!(first.input.0, 4);
    let mut second = property(FunctionType::Identity, PROFILE_RANDOM, 0);
    second.allocate_seeds(&mut used);
    assert_eq!(second.input.0, 5);
    let mut tracer = property(FunctionType::Identity, TRACER_RANDOM, 0);
    tracer.allocate_seeds(&mut used);
    assert_eq!(tracer.input.0, TRACER_SEED_1);
    let mut again = property(FunctionType::Identity, TRACER_RANDOM, 0);
    again.allocate_seeds(&mut used);
    assert_eq!(again.input.0, TRACER_SEED_2);
    let mut constant = property(FunctionType::Constant, PROFILE_RANDOM, 0);
    constant.allocate_seeds(&mut used);
    assert_eq!(constant.input.0, PROFILE_RANDOM, "a constant reads nothing");
    // A tag that names correlation 3 itself pushes the next past it.
    let mut named = 1 << 6;
    let mut after = property(FunctionType::Identity, PROFILE_RANDOM, 0);
    after.allocate_seeds(&mut named);
    assert_eq!(after.input.0, 7);
}

/// `numProfiles`: at least two, at most a strip's 128; the step between
/// them the inverse of the product, held to 1.
#[test]
fn a_beam_has_two_profiles_at_least_and_a_strip_at_most() {
    assert_eq!(profile_count(0.1, 1.0), 2);
    assert_eq!(profile_count(2.5, 2.0), 5);
    assert_eq!(profile_count(1000.0, 1.0), MOST_PROFILES);
    assert_eq!(percentile_step(2.5, 2.0), 0.2);
    assert_eq!(percentile_step(0.1, 1.0), 1.0);
    assert_eq!(percentile_step(0.0, 1.0), 1.0, "an infinite step is 1");
    assert_eq!(percentile_step(-1.0, 1.0), 0.0);
}

/// The far LOD runs from its start value to its end value between its
/// distances; with neither value set it is 1 near and 0 far.
#[test]
fn the_far_lod_ramps_between_its_distances() {
    let [start_value, end_value] = TracerLod::defaulted(0.0, 0.0);
    assert_eq!([start_value, end_value], [1.0, 0.0], "neither value set");
    assert_eq!(TracerLod::defaulted(0.5, 0.0), [0.5, 0.0], "one set stays");
    let lod = TracerLod {
        start: 10.0,
        end: 20.0,
        start_value,
        end_value,
    };
    assert_eq!(lod.at(5.0), 1.0);
    assert_eq!(lod.at(15.0), 0.5);
    assert_eq!(lod.at(25.0), 0.0);
}

fn fixed(value: f32) -> TracerProperty {
    TracerProperty {
        function: std::sync::Arc::new(function(FunctionType::Constant, value, value)),
        ..property(FunctionType::Constant, INVALID, INVALID)
    }
}

/// A ribbon two profiles a unit, each living `lifespan`.
fn trail(lifespan: f32, origin_fade: Option<[f32; 2]>) -> TracerDefinition {
    TracerDefinition {
        shape: crate::effects::tracers_halo4::TracerShape::Ribbon,
        ngon_sides: 0,
        appearance: 0,
        fade: [0.0; 4],
        origin_fade,
        lifespan: fixed(lifespan),
        acceleration: fixed(0.0),
        length: fixed(1.0),
        offset: fixed(0.0),
        density: fixed(2.0),
        size: fixed(1.0),
        profile_offset: fixed(0.0),
        rotation: fixed(0.0),
        color: fixed(1.0),
        alpha: fixed(1.0),
        alpha2: fixed(1.0),
        black_point: fixed(0.0),
        palette: fixed(0.0),
        intensity: fixed(1.0),
        uv_tiling: [1.0; 2],
        uv_scroll: [0.0; 2],
        sort_bias: 0.0,
        most_profiles: 2,
    }
}

/// Run `running` along `path`, a frame of `dt` at each point.
fn run(tracer: &TracerDefinition, running: &mut RunningTracer, path: &[[f32; 3]], dt: f32) {
    let state = TracerState {
        effect_a: 1.0,
        ..Default::default()
    };
    for &at in path {
        if running.location.replace(at).is_none() {
            running.last_placed = at;
        }
        let mut spawned = 0;
        running.place_to(tracer, &state, at, &mut spawned);
        running.update(tracer, &state, dt);
    }
}

/// At rest only the temporary leading profile sits at the origin, so
/// `Render` has one profile and draws nothing.
#[test]
fn a_trail_at_rest_keeps_one_profile() {
    let tracer = trail(1.0, None);
    let mut running = RunningTracer {
        random: 1,
        ..Default::default()
    };
    run(&tracer, &mut running, &[[0.0; 3]; 10], 0.1);
    assert_eq!(running.count(), 1);
    assert!(running.leading_temporary);
}

/// Moving lays profiles a density apart behind the location, oldest
/// first along the trail, with the leading one written over each frame.
#[test]
fn a_moving_trail_lays_profiles_behind_it() {
    let tracer = trail(10.0, None);
    let mut running = RunningTracer {
        random: 1,
        ..Default::default()
    };
    let path: Vec<[f32; 3]> = (0..4).map(|step| [step as f32, 0.0, 0.0]).collect();
    run(&tracer, &mut running, &path, 0.1);
    // The tiny first stretch over the leading profile, two in the first
    // unit, then one (1.9996 a unit, floored) and two: the floor drops
    // what a frame's distance falls short of.
    assert_eq!(running.count(), 6);
    assert!((running.length - 3.0).abs() < 1e-3, "{}", running.length);
    let lengths: Vec<f32> = running
        .rows
        .iter()
        .flat_map(|row| &row.slots)
        .map(|profile| profile.length)
        .collect();
    assert!(
        lengths.windows(2).all(|pair| pair[0] <= pair[1]),
        "{lengths:?}"
    );
    let x = running.rows.last().unwrap().slots.last().unwrap().position[0];
    assert!((x - 3.0).abs() < 1e-3, "the newest is at the location: {x}");
}

/// An origin fade gets real profiles at both its ends, so the fade runs
/// straight between them. Before the first real one a profile's length
/// stays 0 (`InitializeProfile`), so the first lands at the cutoff with
/// none.
#[test]
fn an_origin_fade_gets_profiles_at_its_ends() {
    let tracer = TracerDefinition {
        density: fixed(0.1),
        ..trail(10.0, Some([1.0, 0.5]))
    };
    let mut running = RunningTracer {
        random: 1,
        ..Default::default()
    };
    run(&tracer, &mut running, &[[0.0; 3], [3.0, 0.0, 0.0]], 0.1);
    let profiles: Vec<&ProfileState> = running.rows.iter().flat_map(|row| &row.slots).collect();
    let places: Vec<f32> = profiles.iter().map(|profile| profile.position[0]).collect();
    assert_eq!(places.len(), 3, "{places:?}");
    assert!(
        (places[0] - 1.0).abs() < 1e-4 && (places[1] - 1.5).abs() < 1e-4,
        "{places:?}"
    );
    let lengths: Vec<f32> = profiles.iter().map(|profile| profile.length).collect();
    assert_eq!(lengths, [0.0, 0.5, 2.0]);
    assert!(
        running.leading_temporary,
        "the last reaches the location for now"
    );
}

/// No more than ten profiles a frame, two once the frame has had 25.
#[test]
fn a_frame_lays_down_no_more_than_its_allowance() {
    let tracer = TracerDefinition {
        density: fixed(100.0),
        ..trail(10.0, None)
    };
    let state = TracerState {
        effect_a: 1.0,
        ..Default::default()
    };
    let mut running = RunningTracer {
        random: 1,
        placed_real: true,
        ..Default::default()
    };
    let mut spawned = 0;
    running.place_to(&tracer, &state, [5.0, 0.0, 0.0], &mut spawned);
    assert_eq!(spawned, 10);
    // The counter is bumped before anything is laid, so what was laid is
    // checked too: the allowance, and at most the one leading profile.
    assert!(
        (10..=11).contains(&running.count()),
        "{} profiles",
        running.count()
    );
    let mut late = RunningTracer {
        random: 1,
        placed_real: true,
        ..Default::default()
    };
    let mut spawned = 30;
    late.place_to(&tracer, &state, [5.0, 0.0, 0.0], &mut spawned);
    assert_eq!(spawned, 32);
    assert!((2..=3).contains(&late.count()), "{} profiles", late.count());
}

/// A row goes as a whole once its longest lifespan has run; until then a
/// dead profile stays, aged past 1, for the vertex shader to drop.
#[test]
fn profiles_die_a_row_at_a_time() {
    let tracer = trail(0.5, None);
    let mut running = RunningTracer {
        random: 1,
        ..Default::default()
    };
    run(&tracer, &mut running, &[[0.0; 3], [2.0, 0.0, 0.0]], 0.1);
    let laid = running.count();
    assert!(laid > 1);
    let state = TracerState::default();
    for _ in 0..5 {
        running.update(&tracer, &state, 0.1);
    }
    assert_eq!(running.count(), laid, "still within the row's time");
    assert!(running.rows[0].slots[0].age >= 1.0);
    for _ in 0..3 {
        running.update(&tracer, &state, 0.1);
    }
    assert_eq!(running.count(), 0);
}

#[test]
fn two_tracers_get_different_seeds_inside_the_unit_range() {
    let (first, second) = (indexed_seeds::<2>(0), indexed_seeds::<2>(1));
    assert_ne!(first, second);
    assert!(
        first
            .iter()
            .chain(&second)
            .all(|seed| (0.0..1.0).contains(seed))
    );
}

/// Each appearance flag the tracer reads by name is an option of Halo 4's
/// `tracerAppearanceFlags`, at the bit its place gives, so the word packed
/// by name is the word the game packs (WP17b-04). A misspelt or misplaced
/// name fails here; `has_flag` alone would read it as never set.
#[test]
fn appearance_flags_are_the_definitions_options_at_their_places() {
    let path = crate::core::bundled::locate_definitions_root().join("halo4_mcc/tracer_system.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("the tracer definitions"))
            .expect("JSON");
    let options: Vec<&str> = json
        .pointer("/enums_flags/tracerAppearanceFlags/options")
        .and_then(serde_json::Value::as_array)
        .expect("tracerAppearanceFlags")
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect();
    for (name, bit) in crate::effects::tracer_properties_halo4::APPEARANCE_FLAGS {
        let place = options.iter().position(|option| *option == name);
        assert_eq!(place.map(|place| 1u32 << place), Some(bit), "{name}");
    }
    assert_eq!(options.len(), crate::effects::tracer_properties_halo4::APPEARANCE_FLAGS.len(), "every option is read");
}
