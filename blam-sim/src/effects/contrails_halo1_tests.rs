//! Tests of `contrails_halo1` (moved from Baboon's ce/contrails).


// The imports the module these tests were written in had.
use crate::math::random_math_halo1::CeRandom;

use crate::effects::contrails_halo1::*;

fn state(duration: f32, transition: f32) -> PointState {
    PointState {
        duration: [duration; 2],
        transition: [transition; 2],
        physics: None,
        width: 0.1,
        colors: [[0.0; 4], [1.0; 4]],
        scaled: StateScales {
            color: true,
            ..Default::default()
        },
    }
}

#[test]
fn a_point_holds_moves_on_and_ends_at_the_last_state() {
    let states = [state(0.0, 1.0), state(0.0, 0.0)];
    let mut point = Point {
        place: [0.0; 3],
        velocity: [0.0; 3],
        state: -1,
        age: 0.0,
        inverse: 0.0,
        moving_on: true,
        done: false,
        new: true,
        density: 1.0,
    };
    let mut random = CeRandom(1);
    step_point(&mut point, &states, 0.0, 0.1, &mut random);
    assert!(point.moving_on);
    assert_eq!(point.state, 0);
    for _ in 0..12 {
        step_point(&mut point, &states, 0.0, 0.1, &mut random);
    }
    assert!(point.done);
}
