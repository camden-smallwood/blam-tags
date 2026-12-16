//! Tests of `contrails_halo1` (moved from Baboon's ce/contrails).


// The imports the module these tests were written in had.
#[allow(unused_imports)]
use crate::objects::object_attachments::attachments_of;
#[allow(unused_imports)]
use std::sync::Arc;
#[allow(unused_imports)]
use blam_tags::bitmap::BitmapDefinition;
#[allow(unused_imports)]
use blam_tags::{TagFile, TagStruct};
#[allow(unused_imports)]
use crate::effects::contrails_common::ContrailScales;
#[allow(unused_imports)]
use crate::effects::contrails_common::ContrailSequence;
#[allow(unused_imports)]
use crate::effects::contrails_common::contrail_fade;
#[allow(unused_imports)]
use crate::effects::contrails_common::contrail_frames;
#[allow(unused_imports)]
use crate::effects::contrails_common::points_due;
#[allow(unused_imports)]
use crate::effects::contrails_common::spread_point;
#[allow(unused_imports)]
use crate::effects::contrails_common::trim_done_tail;
#[allow(unused_imports)]
use crate::tag_files::tag_fields::elements;
#[allow(unused_imports)]
use crate::tag_files::tag_fields::function_slot_of;
#[allow(unused_imports)]
use crate::tag_files::tag_fields::has_flag;
#[allow(unused_imports)]
use crate::bitmaps::bitmap_images::Image;
#[allow(unused_imports)]
use crate::render::render_view::ViewFrame;
#[allow(unused_imports)]
use crate::render::render_view::posed_on;
#[allow(unused_imports)]
use crate::game::game_clock::SimClock;
#[allow(unused_imports)]
use crate::game::game_clock::frame_steps;
#[allow(unused_imports)]
use crate::objects::object_markers_halo1::CeObjectMarkers;
#[allow(unused_imports)]
use crate::math::random_math_halo1::CeRandom;
#[allow(unused_imports)]
use crate::game::game_time_halo1::PRE_ROLL;
#[allow(unused_imports)]
use crate::render::render_blend_halo1::FramebufferBlend;
#[allow(unused_imports)]
use crate::tag_files::tag_options_halo1::CeOption;
#[allow(unused_imports)]
use crate::tag_files::tag_options_halo1::FadeMode;
#[allow(unused_imports)]
use crate::tag_files::tag_fields::argb_alpha_first;
#[allow(unused_imports)]
use blam_tags::math::real_math::cross;
#[allow(unused_imports)]
use blam_tags::math::real_math::dot;
#[allow(unused_imports)]
use blam_tags::math::real_math::unit_or_up;
#[allow(unused_imports)]
use crate::physics::point_physics::PointPhysics;

#[allow(unused_imports)]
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
