use crate::effects::particles::seeds::{SeedRule, allocate_seeds};
use crate::effects::particles::shader::SpriteShader;
use crate::effects::sort_bias::SortBias;
use crate::effects::tracer_properties_halo4::INVALID;
use crate::effects::tracer_properties_halo4::MOST_PROFILES;
use crate::effects::tracer_properties_halo4::PROFILE_RANDOM;
use crate::effects::tracer_properties_halo4::TRACER_RANDOM;
use crate::effects::tracer_properties_halo4::TRACER_SEED_1;
use crate::effects::tracer_properties_halo4::TRACER_SEED_2;
use crate::effects::tracer_properties_halo4::TracerInput;
use crate::effects::tracer_properties_halo4::TracerProperty;
use crate::effects::tracer_properties_halo4::state_named;
use super::*;
use crate::math::random_math::indexed_seeds;
use blam_tags::TagFunction;
use blam_tags::tag_function::{FunctionEncoding, FunctionType, H2Function};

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
    let mut first = property(FunctionType::Identity, PROFILE_RANDOM, 0);
    let mut second = property(FunctionType::Identity, PROFILE_RANDOM, 0);
    let mut tracer = property(FunctionType::Identity, TRACER_RANDOM, 0);
    let mut again = property(FunctionType::Identity, TRACER_RANDOM, 0);
    let mut constant = property(FunctionType::Constant, PROFILE_RANDOM, 0);
    allocate_seeds(&mut [&mut first, &mut second, &mut tracer, &mut again, &mut constant], SeedRule::AfterHighest, 0);
    assert_eq!([first.input.0, second.input.0], [4, 5]);
    assert_eq!([tracer.input.0, again.input.0], [TRACER_SEED_1, TRACER_SEED_2]);
    assert_eq!(constant.input.0, PROFILE_RANDOM, "a constant reads nothing");
    // A tag that names correlation 3 itself pushes the next past it.
    let mut named = property(FunctionType::Identity, 6, 0);
    let mut after = property(FunctionType::Identity, PROFILE_RANDOM, 0);
    allocate_seeds(&mut [&mut after, &mut named], SeedRule::AfterHighest, 0);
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
    assert_eq!(TracerLod { start: 0.0, end: 0.0, ..lod }.at(5.0), 0.0, "neither distance set");
    assert_eq!(TracerLod { start: 0.0, end: 10.0, ..lod }.at(5.0), 0.5, "the control: one is");
}

/// The far lod counts by the observer's own scale, 1 at rest, not by the one of
/// the view's distance tests, and takes the greatest of all views, whichever
/// pane comes first (Halo 4 Sapien 0x1409BD4D0, 0x140600C10).
#[test]
fn the_far_lod_is_the_greatest_of_all_eyes_by_the_observers_scale() {
    let lod = TracerLod { start: 10.0, end: 20.0, start_value: 1.0, end_value: 0.0 };
    let tracer = TracerElement { lod: Some(lod), ..trail(1.0, None) };
    let eye = |x, observer_scale| View { position: [x, 0.0, 0.0], fov_scale: 0.785, observer_scale, ..View::default() };
    let at = [30.0, 0.0, 0.0];
    assert_eq!(tracer.lod_from(&[eye(15.0, 1.0)], at), 0.5, "15 away at rest");
    assert_eq!(tracer.lod_from(&[eye(0.0, 0.5)], at), 0.5, "30 away zoomed in counts as 15");
    assert_eq!(tracer.lod_from(&[eye(0.0, 1.0), eye(25.0, 1.0)], at), 1.0, "the second pane is near");
    assert_eq!(tracer.lod_from(&[], at), 0.0, "no view");
    assert_eq!(trail(1.0, None).lod_from(&[], at), 1.0, "one without a lod");
}

/// A system has one lod for all its locations: a marker far from the camera
/// takes that of the near one. Another part's and another effect's markers have
/// no say, nor has another tracer on the same object.
#[test]
fn a_far_marker_takes_the_lod_of_the_near_one() {
    let lod = TracerLod { start: 10.0, end: 20.0, start_value: 1.0, end_value: 0.0 };
    let tracer = TracerElement { lod: Some(lod), ..trail(1.0, None) };
    let (near, far) = ([0.0; 3], [100.0, 0.0, 0.0]);
    let eyes = [View { observer_scale: 1.0, ..View::default() }];
    let marker = |run, part: u32, marker| PartKey { run, slot: 1 << 16 | part << 4 | marker };
    let of = |places: &[(PartKey, [f32; 3])], key| system_lod(&tracer, &eyes, places, key, far);
    assert_eq!(of(&[(marker(1, 2, 0), near), (marker(1, 2, 1), far)], marker(1, 2, 1)), 1.0);
    assert_eq!(of(&[(marker(1, 3, 0), near), (marker(1, 2, 1), far)], marker(1, 2, 1)), 0.0, "another part");
    assert_eq!(of(&[(marker(2, 2, 0), near), (marker(1, 2, 1), far)], marker(1, 2, 1)), 0.0, "another effect");
    let hung = |slot| attachment_key(ObjectIndex(1), slot);
    assert_eq!(of(&[(hung(0), near), (hung(1), far)], hung(1)), 0.0, "another attachment");
}

/// A trail keeps how far its location is past the last real profile, as its
/// sphere reaches over that too (`Tracer+64`, Halo 4 Sapien 0x1409BE2E0): all of
/// the way while a profile is not yet due, nothing once they reach the location.
#[test]
fn a_trail_keeps_what_remains_past_its_last_profile() {
    let reach = |density| {
        let tracer = TracerElement { density: fixed(density), ..trail(10.0, None) };
        let mut running = RunningTracer { random: 1, ..Default::default() };
        run(&tracer, &mut running, &[[0.0; 3], [4.0, 0.0, 0.0]], 0.1);
        [running.length, running.remaining]
    };
    let near = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).abs() < 1e-3 && (a[1] - b[1]).abs() < 1e-3;
    assert!(near(reach(0.2), [0.0, 4.0]), "{:?}", reach(0.2));
    assert!(near(reach(2.0), [4.0, 0.0]), "{:?}", reach(2.0));
}

#[test]
fn a_tracer_reads_fractional_time_and_live_scales() {
    use crate::effects::effect_world::CarriedNow;
    use crate::objects::object_functions::names::{FunctionValue, FunctionsAt};

    let now = CarriedNow {
        object: None,
        frame: [0.0; 12],
        functions: FunctionsAt::EMPTY,
        change_color: None,
        scales: [FunctionValue { on: true, value: 0.5 }, FunctionValue::ON],
        time: 8_192.25,
        age: 42.0,
        made_by_effect: true,
    };
    let state = trail(1.0, None).state(&now, [0.1, 0.2], 0.75, 1.0, 3.0, 4.0);
    assert_eq!([state.game_time, state.system_age, state.effect_a, state.effect_b], [0.25, 0.75, 0.5, 1.0]);
}

#[test]
fn self_acceleration_turns_between_opposite_vectors() {
    let mut acceleration = fixed(0.5);
    acceleration.ends = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
    finish_acceleration(&mut acceleration);
    assert_eq!(acceleration.ends, [[1.0, 0.0, 0.0], [-1.0, 0.01, 0.0]]);
    let middle = acceleration.around(&TracerState::default());
    assert!(middle.iter().all(|axis| axis.is_finite()));
    assert!(middle[1] > 0.9);
}

fn fixed(value: f32) -> TracerProperty {
    TracerProperty {
        function: std::sync::Arc::new(function(FunctionType::Constant, value, value)),
        ..property(FunctionType::Constant, INVALID, INVALID)
    }
}

/// A ribbon two profiles a unit, each living `lifespan`.
fn trail(lifespan: f32, origin_fade: Option<[f32; 2]>) -> TracerElement {
    TracerElement {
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
        sort: SortBias::default(),
        lod: None,
        shader: Arc::new(SpriteShader::plain(blam_tags::render_method::AlphaBlendMode::AlphaBlend)),
        most_profiles: 2,
    }
}

/// Run `running` along `path`, a frame of `dt` at each point.
fn run(tracer: &TracerElement, running: &mut RunningTracer, path: &[[f32; 3]], dt: f32) {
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
    let tracer = TracerElement {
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
    let tracer = TracerElement {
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
    let path = blam_tags::test_kits::definitions_root().join("halo4_mcc/tracer_system.json");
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

/// With `BLAM_TEST_H4EK`: m90's beam hole reads as a point-to-point tracer
/// that fades from its origin (its tag's `origin fade range` 5 and `cutoff`
/// 3), and run between two markers 4 apart lays its profiles from the start
/// toward the end, its length held to the gap. Every point-to-point
/// `tracer_system` of the kit reads each element it does not disable for
/// debugging onto its material (the kit holds 117 such systems).
#[test]
fn kit_halo_4_tracers_read_and_run_between_their_markers() {
    use crate::effects::tracer_properties_halo4::ORIGIN_FADED;
    use crate::tag_files::test_kits::{kit, kit_root, tags_under};
    use blam_tags::game::GameId;
    let Some((kit, root)) = kit(GameId::Halo4).zip(kit_root(GameId::Halo4)) else {
        return;
    };
    let tags = kit.tags();
    let path = r"environments\solo\m90_sacrifice\fx\beams\parts\beam_beamhole";
    let beam = tags.runtime::<TracerDefinition>((b"trac", path), &()).expect(path);
    assert!(beam.point_to_point);
    let element = beam.tracers.first().expect("its tracer");
    assert_ne!(element.appearance & ORIGIN_FADED, 0, "the beam hole fades from its origin");
    assert_eq!(element.origin_fade, Some([3.0, 5.0]));
    let mut state = TracerState { effect_a: 1.0, ..TracerState::default() };
    let profiles = element.stateless(&mut state, [0.0; 3], [0.0, 0.0, 4.0]);
    assert!(profiles.len() >= 2, "{}", profiles.len());
    assert!(state.length <= 4.0, "held to the gap: {}", state.length);
    let (first, last) = (profiles[0].position, profiles[profiles.len() - 1].position);
    assert!(last[2] > first[2], "the profiles run toward the end: {first:?} {last:?}");
    assert_eq!([last[0], last[1]], [first[0], first[1]], "along the gap");

    let core_path = r"objects\weapons\rifle\storm_forerunner_rifle\fx\parts\core_energy";
    let core = tags.runtime::<TracerDefinition>((b"trac", core_path), &()).expect(core_path);
    assert!(core.first_person_pass && !beam.first_person_pass, "only the flagged system");

    let (mut read, mut failures) = (0, Vec::new());
    for relative in tags_under(&root, &root, "tracer_system") {
        let tag = tags.tag((b"trac", relative.as_str())).expect(&relative);
        let system = tag.root();
        if !system.has_flag("tracer system flags", "point-to-point") {
            continue;
        }
        let wanted = system.elements("tracers").into_iter().filter(|element| !element.has_flag("flags", "disabled for debugging")).count();
        let definition = tags.runtime::<TracerDefinition>((b"trac", relative.as_str()), &()).expect(&relative);
        if definition.tracers.len() == wanted {
            read += wanted;
        } else {
            failures.push(relative);
        }
    }
    eprintln!("NOTE KIT {read} point-to-point tracers read, {} systems failed: {failures:?}", failures.len());
    assert!(failures.is_empty(), "{failures:?}");
    assert!(read > 100, "tracers read: {read}");
}

/// Halo 4 Sapien 0x1409BCAA9: a profile is laid down with the tint its
/// tracer had then and keeps it; one laid with none is white at an exponent
/// of 0 (0x1409BCAC5), the control.
#[test]
fn a_tracers_profiles_keep_the_tint_they_were_laid_down_with() {
    let tracer = trail(10.0, None);
    let path: Vec<[f32; 3]> = (0..4).map(|step| [step as f32, 0.0, 0.0]).collect();
    let tint = [0.5, 0.25, 1.0, 0.2];
    let mut tinted = RunningTracer { random: 1, tint: Some(tint), ..Default::default() };
    run(&tracer, &mut tinted, &path, 0.1);
    let colors: Vec<[f32; 4]> = tinted.rows.iter().flat_map(|row| &row.slots).map(|profile| profile.initial_color).collect();
    assert!(colors.len() > 1 && colors.iter().all(|color| *color == tint), "{colors:?}");
    let mut plain = RunningTracer { random: 1, ..Default::default() };
    run(&tracer, &mut plain, &path, 0.1);
    assert!(plain.rows.iter().flat_map(|row| &row.slots).all(|profile| profile.initial_color == [1.0, 1.0, 1.0, 0.0]));
}

/// `effect_lightprobe_get_lightmap_tint_rgbe` (Halo 4 Sapien 0x1409B7EA0):
/// the brightest channel brought to 2^min(log2, 1) once decoded, the
/// exponent in 255ths, a dark colour left as it is at an exponent of 0.
#[test]
fn the_lightmap_tint_is_encoded_as_halo_4_does() {
    use crate::render::render_exposure::lightmap_tint_rgbe;
    let decode = |[r, g, b, e]: [f32; 4]| [r, g, b].map(|channel| channel * e.exp2());
    assert_eq!(lightmap_tint_rgbe([0.5, 0.25, 0.125]), [0.5, 0.25, 0.125, 0.0], "dark: as it is");
    let bright = lightmap_tint_rgbe([8.0, 4.0, 2.0]);
    assert_eq!(bright[3], 1.0);
    let decoded = decode(bright);
    assert!((decoded[0] - 2.0).abs() < 1e-4 && (decoded[1] - 1.0).abs() < 1e-4, "{decoded:?}");
    let middle = lightmap_tint_rgbe([1.5, 0.75, 0.0]);
    assert_eq!(middle[3], ((1.5f32.log2() * 255.0) as i32) as f32 / 255.0);
    let decoded = decode(middle);
    assert!((decoded[0] - 1.5).abs() < 1e-3, "{decoded:?}");
}
