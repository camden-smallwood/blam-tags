//! Tests of Halo CE's contrails: when points are let go, and how they are
//! thrown.

use std::sync::Arc;

use crate::effects::classic_effects::CeSpriteLook;
use crate::effects::contrails_common::{
    ClassicTrail, ClassicTrailDefinition, ContrailBlend, ContrailRules, ContrailScales, ContrailShape, ContrailState,
    ContrailStep, LineMarker, StateScales,
};
use crate::effects::contrails_halo1::point_direction;
use crate::effects::sort_bias::SortBias;
use crate::effects::surroundings::GridSurroundings;
use crate::math::random_math_halo1::CeRandom;
use crate::objects::object_functions::names::FunctionValue;
use crate::render::render_blend_halo1::FramebufferBlend;
use crate::tag_files::tag_options_halo1::FadeMode;

/// A state whose width is twice the density the point was let go with, so
/// that [`ClassicTrail::points`]' half width is that density.
fn state(duration: f32, transition: f32) -> ContrailState {
    ContrailState {
        duration: [duration; 2],
        transition: [transition; 2],
        physics: None,
        width: 2.0,
        colors: [[0.0; 4], [1.0; 4]],
        scaled: StateScales { width: true, ..Default::default() },
    }
}

fn contrail(rate: f32, states: Vec<ContrailState>) -> ClassicTrailDefinition {
    ClassicTrailDefinition {
        tag: Default::default(),
        rules: &ContrailRules::HALO1,
        first_point_unfaded: false,
        last_point_unfaded: false,
        edge_fades_slowly: false,
        scales: ContrailScales::default(),
        rate,
        velocity: [0.0; 2],
        cone: 0.5,
        shape: Some(ContrailShape::ViewerFacing),
        repeats: [1.0; 2],
        scroll: [0.0; 2],
        animation_rate: 0.0,
        bitmap: None,
        sequences: Vec::new(),
        first_sequence: 0,
        sequence_count: 0,
        blend: ContrailBlend::Halo1(Arc::new(CeSpriteLook {
            bitmap: Default::default(),
            blend: FramebufferBlend::default(),
            nonlinear_tint: false,
            clamp: false,
            point_sampled: false,
            fades: FadeMode::None,
            sort: SortBias::default(),
            secondary: None,
        })),
        fade_mode: FadeMode::None,
        sort: SortBias::default(),
        states,
    }
}

const MARKER: LineMarker = LineMarker { place: [1.0, 2.0, 3.0], forward: [1.0, 0.0, 0.0] };

/// One step of `dt`, and then the densities of the first line's points,
/// newest first.
fn stepped(trail: &mut ClassicTrail, definition: &ClassicTrailDefinition, scale: FunctionValue, dt: f32) -> Vec<f32> {
    let around = GridSurroundings::default();
    trail.step(definition, &ContrailStep { markers: &[MARKER], scale, around: &around, time: 0.0, dt });
    trail.points(definition).map(|(_, half)| half).collect()
}

#[test]
fn a_point_holds_moves_on_and_ends_at_the_last_state() {
    let definition = contrail(0.001, vec![state(0.0, 1.0), state(0.0, 0.0)]);
    let mut trail = ClassicTrail::new(&definition, 1, 1);
    let on = FunctionValue { value: 1.0, on: true };
    assert!(!stepped(&mut trail, &definition, on, 0.1).is_empty());
    for _ in 0..8 {
        assert!(!stepped(&mut trail, &definition, on, 0.1).is_empty(), "still on its way");
    }
    for _ in 0..4 {
        stepped(&mut trail, &definition, on, 0.1);
    }
    assert!(stepped(&mut trail, &definition, on, 0.1).is_empty());
}

/// On as it is made (`0x4AABA7`, `0x4AABC5`), a contrail's first point has the
/// function's value; switched on later (`0x5C4D69`) it has a density of 0. The
/// point that is due in the same step follows in both.
#[test]
fn the_first_point_has_the_functions_value_only_when_on_from_the_start() {
    let definition = contrail(1.0, vec![state(10.0, 0.0)]);
    let on = FunctionValue { value: 0.5, on: true };
    let off = FunctionValue { value: 0.5, on: false };
    let mut from_the_start = ClassicTrail::new(&definition, 1, 1);
    assert_eq!(stepped(&mut from_the_start, &definition, on, 0.1), [0.5, 0.5]);
    let mut later = ClassicTrail::new(&definition, 1, 1);
    assert!(stepped(&mut later, &definition, off, 0.1).is_empty());
    assert_eq!(stepped(&mut later, &definition, on, 0.1), [0.5, 0.0]);
    assert_eq!(stepped(&mut later, &definition, off, 0.1), [0.0, 0.5, 0.0], "off lets go one as well");
}

/// Where no point is left to spread from, one is let go, however many are due.
#[test]
fn a_line_without_a_head_takes_one_point() {
    let definition = contrail(1.0, vec![state(0.4, 0.0)]);
    let on = FunctionValue { value: 1.0, on: true };
    let mut trail = ClassicTrail::new(&definition, 1, 1);
    assert_eq!(stepped(&mut trail, &definition, on, 0.1).len(), 2);
    assert!(stepped(&mut trail, &definition, on, 0.5).is_empty(), "both are gone");
    assert_eq!(stepped(&mut trail, &definition, on, 3.0).len(), 1, "three are due");
}

/// The lines of one contrail share its clock and its picture.
#[test]
fn every_marker_has_a_line_and_no_more_than_four() {
    let definition = contrail(1.0, vec![state(10.0, 0.0)]);
    let around = GridSurroundings::default();
    let on = FunctionValue { value: 1.0, on: true };
    let mut trail = ClassicTrail::new(&definition, 6, 1);
    trail.step(&definition, &ContrailStep { markers: &[MARKER; 6], scale: on, around: &around, time: 0.0, dt: 0.1 });
    assert_eq!(trail.points(&definition).count(), 8);
}

/// Round any forward, straight up too, and never outside the cone.
#[test]
fn a_point_is_thrown_inside_the_cone() {
    let definition = contrail(1.0, vec![state(1.0, 0.0)]);
    for forward in [[0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [0.0, -1.0, 0.0]] {
        let mut random = CeRandom::seeded(3);
        for _ in 0..200 {
            let thrown = point_direction(&definition, forward, 1.0, &mut random);
            let along: f32 = (0..3).map(|axis| thrown[axis] * forward[axis]).sum();
            let length: f32 = thrown.iter().map(|axis| axis * axis).sum::<f32>().sqrt();
            assert!((length - 1.0).abs() < 1e-4, "{thrown:?}");
            assert!(along >= definition.cone.cos() - 1e-4, "{thrown:?} round {forward:?}");
        }
    }
}
