//! The emitter's postprocess and the maths of its spawns, checked against
//! Reach's `cheap_particles_spawn.hlsl` (the kit's
//! `shaders\effects\cheap_particles_spawn.hlsl_include`) and Sapien's
//! `add_emitter` (Reach MCC Sapien 0x1405B9E20).

use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::math::real_math::dot;
use blam_tags::tag_function::FunctionType;

use super::*;
use crate::effects::cheap_particles_reach::{CheapTurbulence, CheapType};
use crate::tag_files::test_kits;

fn texels(texels: Vec<[f32; 4]>) -> Arc<CheapTexels> {
    Arc::new(CheapTexels { width: texels.len(), height: 1, texels })
}

/// A type that only falls by `gravity`.
fn falling(gravity: f32) -> CheapType {
    let mut rows = [[0.0; 4]; 5];
    rows[crate::effects::cheap_particles_reach::PHYSICS] = [0.0, gravity, 0.0, 0.0];
    CheapType { rows, texture: 0 }
}

fn library(types: Vec<CheapType>) -> CheapLibrary {
    CheapLibrary {
        names: (0..types.len()).map(|at| format!("type{at}")).collect(),
        types,
        random: texels(vec![[0.5; 4]]),
        turbulence: vec![CheapTurbulence { texels: texels(vec![[0.0; 4]]), rates: [0.0; 4], centered: false }],
        render: None,
        turbulence_per_type: false,
        type_offset: 0,
    }
}

/// Spawned where it stands, a unit a second along z, living a second.
fn definition() -> CheapEmitterDefinition {
    CheapEmitterDefinition {
        correlate: true,
        position_local: false,
        velocity_local: false,
        normalize: false,
        rotate_up: false,
        spawn_rate: Arc::new(clamped_function(FunctionType::Constant, 60.0).expect("a constant")),
        input: FunctionName::NONE,
        range: FunctionName::NONE,
        lod: distance_fade([100.0, 150.0]),
        parameters: [[0.0, 0.0, 0.0, 254.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0; 4], [0.0; 4]],
        lighting: [1.0, 0.0, -11.0, 11.0],
        position: texels(vec![[0.0; 4]]),
        velocity: texels(vec![[0.0, 0.0, 1.0, 0.0]]),
    }
}

fn tag(version: i64) -> CheapEmitterTag {
    CheapEmitterTag {
        version,
        spawn_rate: 12.0,
        function: None,
        fade: [1.0, 2.0],
        types: Default::default(),
        weights: [0.0; 4],
        lifetime: [1.0; 2],
        position_scale: 1.0,
        position_flatten: 0.0,
        directionality: [0.0; 2],
        speed: [0.0; 2],
        subframe: [0.0; 2],
        rotation_randomness: 0.5,
        scale_modifier: 0.5,
        lighting: [2.0, 3.0, -1.0, 1.0],
    }
}

/// `postprocess`'s upgrade runs from the version it finds: 0 fades from 5 to
/// 20 and spawns at its old constant rate, 1 takes the lighting defaults too,
/// 2 only the rotation and scale; 3 is left alone.
#[test]
fn an_old_emitter_is_upgraded_from_its_version_on() {
    let zero = tag(0).upgraded();
    assert_eq!(zero.fade, [5.0, 20.0]);
    assert_eq!(zero.function.as_ref().map(|function| function.evaluate(0.3, 0.7)), Some(12.0));
    assert_eq!((zero.lighting, zero.rotation_randomness, zero.scale_modifier), ([1.0, 0.0, -11.0, 11.0], 0.0, 1.0));
    let one = tag(1).upgraded();
    assert_eq!((one.fade, one.lighting), ([1.0, 2.0], [1.0, 0.0, -11.0, 11.0]));
    assert!(one.function.is_none(), "only version 0's rate becomes a function");
    let two = tag(2).upgraded();
    assert_eq!((two.lighting, two.rotation_randomness, two.scale_modifier), ([2.0, 3.0, -1.0, 1.0], 0.0, 1.0));
    let three = tag(3).upgraded();
    assert_eq!((three.fade, three.rotation_randomness, three.scale_modifier), ([1.0, 2.0], 0.5, 0.5));
}

/// The fade is whole at the nearer bound and gone at the farther, whichever
/// field holds which, by the Manhattan distance Sapien's `add_emitter` adds up
/// (0x1405B9E76..0x1405B9EC6: |dx| + |dy| + |dz|).
#[test]
fn the_distance_fade_runs_from_the_nearer_bound_by_manhattan_distance() {
    let fade = distance_fade([100.0, 150.0]);
    assert_eq!(lod_scale(fade, 100.0), 1.0);
    assert_eq!(lod_scale(fade, 125.0), 0.5);
    assert_eq!(lod_scale(fade, 150.0), 0.0);
    let backwards = distance_fade([30.0, 25.0]);
    assert_eq!(lod_scale(backwards, 25.0), 1.0);
    assert_eq!(lod_scale(backwards, 27.5), 0.5);
    assert_eq!(manhattan([3.0, -4.0, 0.0], [0.0; 3]), 7.0, "not the 5 of a straight line");
    let point = distance_fade([10.0, 10.0]);
    assert!((point[0] + 1000.0).abs() < 1e-3, "a range under 0.001 is 0.001: {point:?}");
}

/// `spawn_params3` and `4`: thresholds from the weight before each found type,
/// steps from the last found; a type not found holds the last threshold, and no
/// weight at all is type 0's whole.
#[test]
fn types_pick_by_cumulative_weights_and_step_between_indices() {
    let (thresholds, steps) = type_thresholds([Some(5), Some(9), None, None], [0.5, 1.0, 0.0, 0.0], 0);
    assert_eq!(thresholds, [0.0, 0.5 / 1.5, 0.5 / 1.5, 0.5 / 1.5]);
    assert_eq!(steps, [5.0, 4.0, 0.0, 0.0]);
    // Sic: type 2 adds type 1's weight, though type 1 was not found.
    let (thresholds, steps) = type_thresholds([Some(1), None, Some(3), None], [1.0, 3.0, 1.0, 0.0], 0);
    assert_eq!(thresholds, [0.0, 0.0, 1.5, 1.5]);
    assert_eq!(steps, [1.0, 0.0, 2.0, 0.0]);
    let (thresholds, steps) = type_thresholds([Some(7), None, None, None], [0.0; 4], 0);
    assert_eq!((thresholds, steps), ([0.0; 4], [0.0; 4]), "no weight: type 0");
    let (_, steps) = type_thresholds([None, Some(4), None, None], [1.0, 1.0, 0.0, 0.0], 0);
    assert_eq!(steps, [0.0, 4.0, 0.0, 0.0], "a first type not found is 0");
}

/// Halo 4 keeps a type less 128 in its signed byte, so a type past 127
/// survives the packing and indexes its own row again; Reach's byte holds none
/// past 127.
#[test]
fn a_halo_4_type_past_127_survives_its_signed_byte() {
    let (_, steps) = type_thresholds([Some(150), None, None, None], [1.0, 0.0, 0.0, 0.0], 128);
    assert_eq!(steps[0], 22.0);
    let [packed, ..] = pack_sbyte4([steps[0], 0.0, 0.0, 0.0]);
    let halo4 = CheapLibrary { type_offset: 128, ..library(vec![falling(0.0); 152]) };
    assert_eq!(halo4.type_index(i32::from(packed)), Some(150));
    let (_, steps) = type_thresholds([Some(150), None, None, None], [1.0, 0.0, 0.0, 0.0], 0);
    let [packed, ..] = pack_sbyte4([steps[0], 0.0, 0.0, 0.0]);
    assert_eq!(packed, 127, "Reach's byte holds no type past 127");
}

/// `spawn_params0` to `2`: rotation held to 0..1, the modifier to 0..2 and
/// packed by 254, lifetimes inverted over at least 1e-4.
#[test]
fn spawn_parameters_clamp_and_invert_as_postprocess_does() {
    let tag = CheapEmitterTag {
        version: 3,
        spawn_rate: 0.0,
        function: None,
        fade: [0.0; 2],
        types: ["a".to_owned(), String::new(), String::new(), String::new()],
        weights: [1.0, 0.0, 0.0, 0.0],
        lifetime: [0.0, 4.0],
        position_scale: 50.0,
        position_flatten: 0.25,
        directionality: [0.2, 0.6],
        speed: [2.0, 9.0],
        subframe: [0.0, 1.0],
        rotation_randomness: 3.0,
        scale_modifier: 7.5,
        lighting: [0.0; 4],
    };
    let [p0, p1, p2, ..] = tag.spawn_parameters(&["a".to_owned()], 0);
    assert_eq!(p0, [50.0, 0.25, 1.0, 508.0], "a modifier of 7.5 packs as 2's");
    assert!((p1[1] - 0.4).abs() < 1e-6 && p1[2] == 2.0 && p1[3] == 7.0, "{p1:?}");
    assert!((p2[2] - 10_000.0).abs() < 1.0, "a lifetime of none is 1e-4: {p2:?}");
    assert!((p2[3] - (0.25 - p2[2])).abs() < 1e-3);
}

/// On MCC the lighting is a signed byte: an exposure above about −0.086 packs
/// to 127 and draws at 0.942, never brighter; below it, as computed
/// (`cheap_particles_render.hlsl`: `exp2(y · 22/256 − 11)`).
#[test]
fn mcc_holds_the_lighting_byte_at_127() {
    let packed = |lighting: [f32; 4]| pack_sbyte4([0.0, packed_lighting(lighting, 1.0), 0.0, 0.0])[1];
    assert_eq!(packed([1.0, 0.0, 0.0, 0.0]), 127, "exposure 0 is 128 before the clamp");
    assert!((illumination(127) - 0.942).abs() < 1e-3, "{}", illumination(127));
    assert_eq!(packed([1.0, -0.25, -11.0, 11.0]), 125);
    assert_eq!(packed([1.0, 5.0, -11.0, 11.0]), 127);
    assert_eq!(packed([1.0, -20.0, -11.0, 11.0]), 0, "held at the minimum");
    assert_eq!(pack_sbyte4([3.9, -2.7, 200.0, -300.0]), [3, -2, 127, -128], "truncated and held");
}

/// A rate by the frame and scale, rounded by the roll.
#[test]
fn the_count_rounds_stochastically() {
    assert_eq!(spawn_count(60.0, 1.0 / 60.0, 1.0, 0.0), 1);
    assert_eq!(spawn_count(30.0, 1.0 / 60.0, 1.0, 0.4), 0);
    assert_eq!(spawn_count(30.0, 1.0 / 60.0, 1.0, 0.6), 1);
    assert_eq!(spawn_count(30.0, 1.0 / 60.0, 0.5, 0.6), 0, "the scale counts");
}

/// Each scale is ±[1, 2)/64 and each offset in [0, 1].
#[test]
fn a_texture_transform_scales_by_a_64th_either_way() {
    let mut random = Random(7);
    let (mut negative, mut positive) = (false, false);
    for _ in 0..64 {
        let [u, v, z, w] = texture_transform(&mut random);
        for scale in [u, v] {
            assert!((1.0..=2.0).contains(&(scale.abs() * 64.0)), "{scale}");
            negative |= scale < 0.0;
            positive |= scale > 0.0;
        }
        assert!((0.0..=1.0).contains(&z) && (0.0..=1.0).contains(&w));
    }
    assert!(negative && positive);
}

/// Correlated, the velocity reads the position's texel; otherwise its own roll.
#[test]
fn a_correlated_emitter_reads_velocity_where_it_reads_position() {
    let [_, position, velocity] = spawn_transforms(&mut Random(3), true);
    assert_eq!(position, velocity);
    let [_, position, velocity] = spawn_transforms(&mut Random(3), false);
    assert_ne!(position, velocity);
}

/// The rate reads the game time (Reach's, in seconds, round at two hours), the
/// emitter's scale for `alpha`, or another name off the object; a name the
/// object does not answer reads 0. The rate here is a thousand times its
/// input, over a second at scale 1, so the count is the input in thousandths,
/// give or take the roll, and none below 0.
#[test]
fn the_spawn_rate_reads_game_time_alpha_or_an_object_function() {
    use blam_tags::tag_function::{FunctionEncoding, H2Function};
    let mut function = H2Function::new(FunctionType::Identity);
    function.set_clamp_range(0.0, 1000.0).expect("a scalar");
    let spawn_rate = Arc::new(TagFunction::parse_encoded(FunctionEncoding::H2, &function.to_bytes()).expect("a function"));
    let named = |input: &str| CheapEmitterDefinition {
        spawn_rate: Arc::clone(&spawn_rate),
        input: if input.is_empty() { FunctionName::NONE } else { FunctionName::of(input) },
        ..definition()
    };
    let values = [(FunctionName::of("power"), 0.3)];
    let object = Some(FunctionsAt::fixed(&values));
    let count = |emitter: &CheapEmitterDefinition, functions, scale: f32, time: f64| {
        emitter.spawns(functions, scale, time, 1.0, &mut Random(5))
    };
    let thousandths = |count: usize, input: f32| {
        let wanted = input * 1000.0;
        (wanted - 1.0..=wanted + 1.0).contains(&(count as f32))
    };
    let time = named("");
    assert!(thousandths(count(&time, object, 1.0, 0.4), 0.4), "the game time");
    assert!(thousandths(count(&time, None, 1.0, 0.4), 0.4), "the game time, without an object");
    assert_eq!(count(&time, None, 1.0, 7_200.4), 0, "which comes round at two hours, to −7199.6");
    let alpha = named("alpha");
    // The scale is the input and multiplies the count too.
    assert!(thousandths(count(&alpha, object, 0.5, 0.4), 0.25), "the emitter's scale");
    assert!(thousandths(count(&named("power"), object, 1.0, 0.4), 0.3), "an object function");
    assert_eq!(count(&named("heat"), object, 1.0, 0.4), 0, "not answered");
}

/// The turned up lies across forward and is not made a unit.
#[test]
fn a_rotated_emitters_up_crosses_its_forward_unnormalized() {
    let mut random = Random(11);
    let mut lengths = Vec::new();
    for _ in 0..16 {
        let up = turned_up([1.0, 0.0, 0.0], &mut random);
        assert_eq!(up[0], 0.0, "across forward");
        lengths.push(dot(up, up).sqrt());
    }
    assert!(lengths.iter().any(|length| (length - 1.0).abs() > 0.05), "{lengths:?}");
}

/// Spawned with no speed and no flatten, a particle sits at the emitter, takes
/// a tenth of the subframe as its age (`position_and_age.w += 0.1 ·
/// subframe_delta_time`, at least 0.0001), and its type from where the
/// random's w falls among the thresholds.
#[test]
fn a_spawned_particle_takes_its_subframe_and_type() {
    let library = library(vec![falling(0.0), falling(40.0)]);
    let mut emitter = definition();
    let at = CheapSubmission { position: [1.0, 2.0, 3.0], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], scale: 1.0, intensity: 1.0 };
    let transforms = [[0.0; 4]; 3];
    let particle = emitter.spawn_particle(&library, &at, &transforms, 128.0, 0, 0.5);
    assert_eq!(particle.position, [1.0, 2.0, 3.0]);
    assert_eq!(particle.age, 0.0001, "no subframe: the least age");
    assert_eq!(particle.parameters, [0, 127, -63, 0], "type 0, the lighting held, no rotation");
    // A subframe of half the step: the age is a tenth of it, not by the life.
    emitter.parameters[2] = [0.5, 0.0, 1.0, 0.0];
    emitter.parameters[3] = [0.0, 0.25, 1.0, 1.0];
    emitter.parameters[4] = [0.0, 1.0, 0.0, 0.0];
    let particle = emitter.spawn_particle(&library, &at, &transforms, 128.0, 0, 0.5);
    assert_eq!(particle.age, 0.1 * 0.25);
    assert_eq!(particle.parameters[0], 1, "w 0.5 passes 0.25, not 1");
    assert!(particle.position[2] < 3.0 && particle.velocity[2] < 0.0, "type 1 falls over its subframe");
}

/// In local space a texture's x runs along up, y along left and z along
/// forward; flatten takes forward's share away.
#[test]
fn local_space_and_flatten_follow_the_emitters_axes() {
    let library = library(vec![falling(0.0)]);
    let mut emitter = CheapEmitterDefinition { position: texels(vec![[1.0, 0.0, 0.0, 0.0]]), ..definition() };
    emitter.parameters[0] = [2.0, 0.0, 0.0, 0.0];
    let at = CheapSubmission { position: [0.0; 3], forward: [0.0, 1.0, 0.0], up: [0.0, 0.0, 1.0], scale: 1.0, intensity: 1.0 };
    let place = |emitter: &CheapEmitterDefinition| emitter.spawn_particle(&library, &at, &[[0.0; 4]; 3], 0.0, 0, 0.0).position;
    assert_eq!(place(&emitter), [2.0, 0.0, 0.0], "world space: x is x");
    emitter.position_local = true;
    assert_eq!(place(&emitter), [0.0, 0.0, 2.0], "local space: x is up");
    emitter.position = texels(vec![[0.0, 0.0, 1.0, 0.0]]);
    emitter.parameters[0] = [2.0, 1.0, 0.0, 0.0];
    assert_eq!(place(&emitter), [0.0, 0.0, 0.0], "forward flattened away");
}

/// With `BLAM_TEST_HREK`: m52's electrical sparks (version 3, so not upgraded)
/// read as `postprocess` leaves them: the flags, the fade from 180 to 200,
/// position scale 0 and flatten 1 with a modifier of 1.5 packed by 254, speed
/// 20, a subframe of 1 to 1.8, lifetimes 1.5 to 4 inverted, type 0
/// `spark_electrical01` of the global library, the mapping's rate (identity,
/// 5000 to 30000, not the stale `spawn rate`), and lighting held at 127.
#[test]
fn kit_an_electrical_fire_reads_its_postprocessed_sparks() {
    let Some(kit) = test_kits::kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    let path = r"levels\solo\m52\fx\city_damage_fx\cheap_particle_emitters\electrical_sparks";
    let definition = tags.runtime::<CheapEmitterDefinition>((b"cpem", path), &()).expect("the sparks");
    assert!(definition.correlate && definition.position_local && definition.velocity_local && definition.rotate_up);
    assert!(!definition.normalize);
    assert_eq!(definition.lod, distance_fade([180.0, 200.0]));
    let [p0, p1, p2, p3, p4] = definition.parameters;
    assert_eq!(p0, [0.0, 1.0, 0.0, 381.0]);
    assert_eq!(p1, [0.0, 0.0, 20.0, 0.0]);
    assert!(
        p2[0] == 1.0 && (p2[1] - 0.8).abs() < 1e-6 && (p2[2] - 1.0 / 1.5).abs() < 1e-6 && (p2[3] - (0.25 - 1.0 / 1.5)).abs() < 1e-6,
        "{p2:?}"
    );
    let library = CheapLibrary::global(&tags).expect("the global library");
    let first = library.names.iter().position(|known| known == "spark_electrical01").expect("the sparks' type") as f32;
    assert_eq!((p3, p4), ([0.0; 4], [first, 0.0, 0.0, 0.0]));
    assert_eq!(definition.spawn_rate.evaluate(0.0, 0.5), 5000.0, "the mapping's, not the `spawn rate` field's 30000");
    assert_eq!(pack_sbyte4([0.0, packed_lighting(definition.lighting, 1.0), 0.0, 0.0])[1], 127);
}

/// A spawned particle packs the intensity its emitter was submitted at
/// (`setup_emitter_spawn_state`): a quarter is two stops down, 104; 1, the
/// intensity without a lightprobe, packs 128 held at 127.
#[test]
fn a_cheap_particle_packs_its_lightprobe_intensity() {
    let library = library(vec![falling(0.0)]);
    let emitter = definition();
    let lit = |intensity: f32| {
        let at = CheapSubmission { position: [0.0; 3], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], scale: 1.0, intensity };
        emitter.spawn_particle(&library, &at, &[[0.0; 4]; 3], packed_lighting(emitter.lighting, at.intensity), 0, 0.5).parameters[1]
    };
    assert_eq!(lit(0.25), 104);
    assert_eq!(lit(1.0), 127, "the control: no lightprobe");
}

/// `requires_lighting_sample` (the 360's Reach 0x83082FB8): only an emitter
/// with a lighting contrast and a range between its bounds asks its effect for
/// a lightprobe; without either its lighting packs alike at any intensity.
#[test]
fn only_a_contrasted_ranged_emitter_requires_a_lighting_sample() {
    let with = |lighting: [f32; 4]| CheapEmitterDefinition { lighting, ..definition() };
    assert!(with([1.0, 0.0, -11.0, 11.0]).requires_lighting_sample());
    assert!(!with([0.0, 0.0, -11.0, 11.0]).requires_lighting_sample(), "no contrast");
    assert!(!with([1.0, 0.0, 2.0, 2.0]).requires_lighting_sample(), "no range");
    for lighting in [[0.0, 3.0, -11.0, 11.0], [1.0, 0.0, 2.0, 2.0]] {
        assert_eq!(packed_lighting(lighting, 0.25), packed_lighting(lighting, 4.0), "the same whatever the intensity");
    }
}
