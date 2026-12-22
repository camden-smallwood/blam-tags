//! Tests of `crate::animations::animation_ik::weapon`.

use blam_tags::math::matrix_math::{axis_of, matrix_of, place_of, translation};
use blam_tags::math::real_math::{dot, minus, unit_by_reciprocal};

use crate::animations::animation_ik::weapon::*;
use crate::models::render_model_markers::RenderModelPreviewNode;

fn at(x: f32, y: f32, z: f32) -> Matrix4 {
    matrix_of([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [x, y, z])
}

fn distance(a: &Matrix4, b: &Matrix4) -> f32 {
    let gap = minus(place_of(a), place_of(b));
    dot(gap, gap).sqrt()
}

#[test]
fn an_arm_reaches_keeping_its_length_and_its_side() {
    let (mut shoulder, mut elbow, mut hand) =
        (at(0.0, 0.0, 0.0), at(1.0, 0.0, 0.0), at(1.0, 1.0, 0.0));
    reach_with_arm(at(1.2, 0.2, 0.0), &mut shoulder, &mut elbow, &mut hand);
    assert!(distance(&hand, &at(1.2, 0.2, 0.0)) < 1e-5);
    assert!((distance(&elbow, &shoulder) - 1.0).abs() < 1e-5);
    assert!((distance(&hand, &elbow) - 1.0).abs() < 1e-5);
    // The elbow started below the line to the goal, and stays there.
    assert!(place_of(&elbow)[1] < place_of(&elbow)[0]);
    // Each bone's first axis still runs down it.
    let down = unit_by_reciprocal(minus(place_of(&elbow), place_of(&shoulder)));
    assert!(dot(axis_of(&shoulder, 0), down) > 0.999);
}

#[test]
fn a_goal_out_of_reach_leaves_the_arm_just_short_of_straight() {
    let (mut shoulder, mut elbow, mut hand) =
        (at(0.0, 0.0, 0.0), at(1.0, 0.0, 0.0), at(1.0, 1.0, 0.0));
    reach_with_arm(at(5.0, 0.0, 0.0), &mut shoulder, &mut elbow, &mut hand);
    assert!((distance(&hand, &shoulder) - 2.0 * LONGEST_REACH).abs() < 1e-5);
}

/// Bad data gives an arm whose joints sit together: it stays as it was.
#[test]
fn an_arm_with_no_length_is_left_alone() {
    let (mut shoulder, mut elbow, mut hand) =
        (at(1.0, 0.0, 0.0), at(1.0, 0.0, 0.0), at(1.0, 0.0, 0.0));
    reach_with_arm(at(3.0, 0.0, 0.0), &mut shoulder, &mut elbow, &mut hand);
    let all = [shoulder, elbow, hand]
        .map(|matrix| matrix.m.into_iter().flatten().all(f32::is_finite));
    assert_eq!(all, [true; 3]);
    assert_eq!(distance(&hand, &at(1.0, 0.0, 0.0)), 0.0);
}

#[test]
fn ik_runs_through_idle_and_stops_for_actions() {
    assert!(clip_runs_weapon_ik("stand rifle idle"));
    assert!(clip_runs_weapon_ik("stand rifle move-front"));
    assert!(!clip_runs_weapon_ik("stand rifle ar melee"));
    assert!(!clip_runs_weapon_ik("stand rifle ar reload-1"));
    assert!(!clip_runs_weapon_ik("stand rifle throw-grenade"));
    assert!(!clip_runs_weapon_ik("stand rifle s-ping gut"));
    assert!(!clip_runs_weapon_ik("stand rifle h-kill l-hand%1"));
    assert!(clip_runs_weapon_ik("stand rifle move-front%0"));
    assert!(!clip_runs_weapon_ik("stand rifle evade-left"));
    // An overlay leaves the state alone, so it keeps the hand on.
    assert!(clip_runs_weapon_ik("stand rifle ar fire-1"));
    assert!(clip_runs_weapon_ik("stand rifle ar chamber-1"));
}

/// A shoulder, an elbow, a hand with a finger on it, and a gun hand on the
/// shoulder.
fn unit() -> SkeletonCache {
    let node = |name: &str, parent: i16| RenderModelPreviewNode {
        name: name.to_owned(),
        parent,
        bind_rotation: [0.0, 0.0, 0.0, 1.0],
        ..Default::default()
    };
    SkeletonCache::of(&[node("arm", -1), node("fore", 0), node("hand", 1), node("finger", 2), node("gun hand", 0)])
}

fn marker(group: &str, node: u16, frame: [f32; 3], local: [f32; 3]) -> ModelMarker {
    ModelMarker {
        group: group.to_owned(),
        region: None,
        permutation: None,
        node,
        frame: translation(frame),
        local: translation(local),
    }
}

#[test]
fn ik_belongs_to_the_held_weapons_clips() {
    let model = unit();
    let (hand, weapon) = ([marker("left hand", 2, [0.0; 3], [0.0; 3])], [marker("grip", 0, [0.0; 3], [0.0; 3])]);
    let hold = WeaponHold::new(4, &translation([0.0; 3]), None);
    let ik = |marker| weapon_ik((&model, &hand), &weapon, &hold, "rifle", marker, "grip");
    let Some(WeaponIk::Hand(ik)) = ik("Left Hand") else {
        panic!("both markers and the arm are there")
    };
    assert!(ik.runs_through("stand rifle idle"));
    assert!(!ik.runs_through("stand unarmed idle"));
    assert!(!ik.runs_through("stand rifle ar melee"));
    assert_eq!(ik.hand(), 2);
}

/// Without a marker, or with one that rides too near the root for an arm, no
/// hand is held.
#[test]
fn a_hand_without_an_arm_or_a_marker_is_not_held() {
    let model = unit();
    let markers = [marker("palm", 1, [0.0; 3], [0.0; 3])];
    let hold = WeaponHold::new(4, &translation([0.0; 3]), None);
    for name in ["palm", "left hand"] {
        assert!(weapon_ik((&model, &markers), &markers, &hold, "rifle", name, "palm").is_none(), "{name}");
    }
}

/// The marker on the hand comes to lie on the marker of the weapon, which rides
/// on the hand that holds it by its own grip; the finger goes along.
#[test]
fn the_hands_marker_lands_on_the_weapons() {
    let model = unit();
    let hand = [marker("left hand", 2, [9.0; 3], [0.1, 0.0, 0.0])];
    let weapon = [marker("handle", 0, [0.0, 0.0, 0.5], [9.0; 3]), marker("fore grip", 0, [0.3, 0.0, 0.5], [9.0; 3])];
    let hold = WeaponHold::new(4, &translation([0.0, 0.2, 0.0]), Some(&weapon[0]));
    let Some(WeaponIk::Hand(ik)) = weapon_ik((&model, &hand), &weapon, &hold, "rifle", "left hand", "fore grip") else {
        panic!("both markers and the arm are there")
    };
    let mut worlds = [at(0.0, 0.0, 0.0), at(1.0, 0.0, 0.0), at(1.0, 1.0, 0.0), at(1.5, 1.0, 0.0), at(1.0, 0.5, 0.0)];
    ik.apply(&model, &mut worlds);
    // The weapon's origin is at (1, 0.7, -0.5): its handle is in the gun hand.
    assert!(distance(&(worlds[2] * at(0.1, 0.0, 0.0)), &at(1.3, 0.7, 0.0)) < 1e-4, "{:?}", place_of(&worlds[2]));
    assert!((distance(&worlds[3], &worlds[2]) - 0.5).abs() < 1e-4);
    assert_eq!(worlds[4], at(1.0, 0.5, 0.0));
}
