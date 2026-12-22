//! Tests of `crate::animations::blend_screens_reach`.

use blam_tags::TagFile;
use blam_tags::animation::GraphOverlayGroup;
use blam_tags::game::GameId;
use blam_tags::test_kits::game_kit_tags as kit_root;

use crate::animations::blend_screens_reach::*;

/// `combat:rifle:aim_still_up`'s layout: yaw 0, −55° and +73.5° by pitch
/// ±90, ±45 and 0, and the spec's sixteen triangles.
fn aim_still_up() -> BlendScreenData {
    let degrees = |value: f32| value.to_radians();
    let mut points = Vec::new();
    for yaw in [0.0, -55.0, 73.5] {
        for pitch in [90.0, 45.0, 0.0, -45.0, -90.0] {
            points.push([degrees(yaw), degrees(pitch)]);
        }
    }
    let none = 0xFF;
    let triangles = [
        [0, 1, 11, 6, 12, 4],
        [2, 1, 7, 2, 9, 3],
        [1, 2, 12, 1, 5, 12],
        [3, 2, 7, 5, 1, 10],
        [11, 10, 0, none, none, 0],
        [3, 12, 2, 13, 2, 3],
        [1, 0, 6, 0, 8, 9],
        [4, 3, 9, 14, 11, none],
        [5, 6, 0, none, 6, none],
        [6, 7, 1, none, 1, 6],
        [7, 8, 3, none, 11, 3],
        [8, 9, 3, none, 7, 10],
        [12, 11, 1, none, 0, 2],
        [12, 3, 13, 5, 14, none],
        [4, 13, 3, 15, 13, 7],
        [4, 14, 13, none, none, 14],
    ];
    BlendScreenData {
        kind: 1,
        points,
        elements: triangles.to_vec(),
    }
}

fn close(a: [f32; 3], b: [f32; 3]) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4)
}

#[test]
fn a_screen_whose_pitches_are_all_nan_clamps_yaw_without_panicking() {
    let screen = BlendScreenData {
        kind: 1,
        points: vec![[-1.0, f32::NAN], [1.0, f32::NAN]],
        elements: Vec::new(),
    };
    assert_eq!(screen.clamped(3.0, 0.25), (1.0, 0.25));
}

#[test]
fn dead_ahead_is_the_middle_frame_whole() {
    let (weights, frames, breaks) = aim_still_up().weights(0.0, 0.0).unwrap();
    assert_eq!(
        (weights, frames, breaks),
        ([1.0, 0.0, 0.0], [2, 1, 7], None)
    );
}

#[test]
fn the_spec_vectors_come_back() {
    let screen = aim_still_up();
    let at = |yaw: f32, pitch: f32| {
        screen
            .weights(yaw.to_radians(), pitch.to_radians())
            .unwrap()
    };
    let (weights, frames, _) = at(30.0, 20.0);
    assert!(
        close(weights, [0.75096, 0.24904, 0.40816]) && frames == [1, 2, 12],
        "{weights:?} {frames:?}"
    );
    let (weights, frames, _) = at(-30.0, -20.0);
    assert!(
        close(weights, [0.97778, 0.02222, 0.54545]) && frames == [3, 2, 7],
        "{weights:?} {frames:?}"
    );
    let (weights, frames, _) = at(100.0, 0.0);
    assert!(
        close(weights, [0.0, 0.0, 1.0]) && frames == [1, 2, 12],
        "clamped to 73.5: {weights:?} {frames:?}"
    );
    let (weights, frames, _) = at(60.0, 80.0);
    assert!(
        close(weights, [0.27222, 0.72778, 0.18367]) && frames == [11, 10, 0],
        "{weights:?} {frames:?}"
    );
}

#[test]
fn a_line_of_poses_splits_between_its_neighbours() {
    let degrees = |pitch: f32| [0.0, pitch.to_radians()];
    let points = [52.4, 33.1, 0.0, -30.2, -43.8].map(degrees).to_vec();
    let segments = [
        [4, 3, 0, 0xFF, 1, 0],
        [3, 2, 0, 0, 2, 0],
        [2, 1, 0, 1, 3, 0],
        [1, 0, 0, 2, 0xFF, 0],
    ];
    let line = BlendScreenData {
        kind: 0,
        points,
        elements: segments.to_vec(),
    };
    let (weights, frames, _) = line.weights(0.0, 0.0).unwrap();
    assert!(
        close(weights, [0.0, 1.0, 0.0]) && frames[..2] == [3, 2],
        "{weights:?} {frames:?}"
    );
    // The spec gives these pitches to a tenth of a degree, so the
    // weights here agree with its exact ones to a few thousandths.
    let (weights, frames, _) = line.weights(0.0, 20f32.to_radians()).unwrap();
    assert!(
        (weights[0] - 0.39518).abs() < 2e-3 && frames[..2] == [2, 1],
        "{weights:?} {frames:?}"
    );
}

#[test]
fn a_sphere_blends_pitch_on_its_own() {
    let degrees = |yaw: f32, pitch: f32| [yaw.to_radians(), pitch.to_radians()];
    let points = vec![
        degrees(-2.0, 0.0),
        degrees(180.0, 0.0),
        degrees(90.0, 0.0),
        degrees(-90.0, 0.0),
        degrees(0.0, -90.0),
        degrees(0.0, 90.0),
    ];
    // `banshee_d:acc`'s first triangle holds dead ahead, with its pitch-only
    // vertex 5; the rest of its triangles are not needed to reach it.
    let triangles = vec![
        [0, 2, 5, 0xFF, 0xFF, 0xFF],
        [3, 0, 4, 0xFF, 0xFF, 0xFF],
        [0, 3, 5, 0xFF, 0xFF, 0xFF],
        [2, 0, 4, 0xFF, 0xFF, 0xFF],
    ];
    let sphere = BlendScreenData {
        kind: 2,
        points,
        elements: triangles,
    };
    let (weights, frames, breaks) = sphere.weights(0.0, 30f32.to_radians()).unwrap();
    assert_eq!(breaks, Some(2));
    assert_eq!(frames[2], 5, "the pitch-only vertex last");
    assert!(
        (weights[2] - 1.0 / 3.0).abs() < 1e-4,
        "30 of its 90: {weights:?}"
    );
}

/// The first weighted frame is the base; past a sphere's break the pitch-only
/// frame is laid by itself and takes its part from the first, unless the
/// screen blends piece-wise.
#[test]
fn a_screen_lays_its_break_frame_apart() {
    let flat = BlendScreen { data: aim_still_up(), piecewise: false };
    assert_eq!(flat.passes(0.0, 0.0, 0.5), [Some(Pass { base: 2, extras: [None; 2], weight: 0.5 }), None]);
    let [Some(pass), None] = flat.passes(30f32.to_radians(), 20f32.to_radians(), 1.0) else {
        panic!("one pass without a break")
    };
    assert_eq!(pass.base, 1);
    assert_eq!(pass.extras.map(|extra| extra.map(|(frame, _)| frame)), [Some(2), Some(12)]);

    let points = vec![[-0.1, 0.0], [3.0, 0.0], [1.5, 0.0], [-1.5, 0.0], [0.0, -1.5], [0.0, 1.5]];
    let data = BlendScreenData { kind: 2, points, elements: vec![[0, 2, 5, 0xFF, 0xFF, 0xFF]] };
    for (piecewise, first) in [(false, 0.4), (true, 0.8)] {
        let sphere = BlendScreen { data: data.clone(), piecewise };
        let [Some(level), Some(up)] = sphere.passes(0.0, 0.75, 0.8) else { panic!("two passes") };
        assert!((level.weight - first).abs() < 1e-4, "{level:?}");
        assert!((up.weight - 0.4).abs() < 1e-4 && up.base == 5, "{up:?}");
    }
}

/// A screen that runs only with the weapon down, one that follows the unit's
/// speed and one of a parent's clip are not run at rest; the group's mask comes
/// with the item.
#[test]
fn a_unit_at_rest_runs_the_screens_that_nothing_drives() {
    let screen = |index: i16, weight: &str| GraphBlendScreen {
        data: BlendScreenAxes::Functions {
            yaw: "aim yaw".to_owned(),
            pitch: "aim pitch".to_owned(),
            weight: weight.to_owned(),
            value: 1.0,
        },
        animation: Some(AnimationId { graph: -1, index }),
        ..GraphBlendScreen::default()
    };
    let mask: Arc<[bool]> = vec![true, false].into();
    let mut graph = ModelAnimationGraph {
        blend_screens: vec![
            screen(4, ""),
            GraphBlendScreen { weapon_down_only: true, ..screen(5, "") },
            screen(6, "velocity magnitude"),
            GraphBlendScreen { by_function: [false, false, true], ..screen(7, "shield") },
            GraphBlendScreen { animation: Some(AnimationId { graph: 0, index: 8 }), ..screen(8, "") },
        ],
        overlay_groups: vec![GraphOverlayGroup {
            screens: vec![(0, Some(0)), (1, None), (2, None), (3, None), (4, None)],
            ..GraphOverlayGroup::default()
        }],
        node_masks: vec![mask.clone()],
        data_driven: true,
        ..ModelAnimationGraph::default()
    };
    let run = [(4, Some(mask)), (7, None)].map(|(animation, mask)| Screen { animation, weight: 1.0, mask });
    assert_eq!(screens(&graph, 0), run);
    graph.data_driven = false;
    assert!(screens(&graph, 0).is_empty());
}

#[test]
fn a_partial_overlay_turns_part_of_the_way() {
    let mut transform = RealOrientation::IDENTITY;
    let half_turn = RealQuaternion {
        i: 0.0,
        j: 0.0,
        k: 1.0,
        w: 0.0,
    };
    let delta = OverlayDelta {
        rotation: Some(half_turn),
        translation: Some(RealPoint3d {
            x: 2.0,
            y: 0.0,
            z: 0.0,
        }),
        scale: Some(3.0),
    };
    lay(&mut transform, &delta, 0.5);
    assert!((transform.translation.x - 1.0).abs() < 1e-6);
    assert!((transform.scale - 2.0).abs() < 1e-6);
    assert!(
        (transform.rotation.k - 0.5).abs() < 1e-6 && (transform.rotation.w - 0.5).abs() < 1e-6,
        "unnormalized"
    );
    let mut whole = RealOrientation::IDENTITY;
    lay(&mut whole, &delta, 1.0);
    assert_eq!(whole.rotation, half_turn);
}

/// With `BLAM_TEST_HREK`: overlay group 57 of the Spartan, which the rifle
/// idle names, runs its aim and look screens at rest and not its weapon-down
/// and pain screens; the aim screen leaves out the `look` mask's nodes.
#[test]
#[allow(clippy::disallowed_methods, reason = "read the unmodified kit animation graph as the test reference")]
fn the_spartans_rifle_idle_runs_its_aim_and_look_screens() {
    let Some(root) = kit_root(GameId::HaloReach) else {
        return;
    };
    let path = std::path::Path::new(&root)
        .join("objects/characters/spartans/spartans.model_animation_graph");
    let tag = TagFile::read(path).unwrap();
    let graph = ModelAnimationGraph::read(tag.root(), GameId::HaloReach).unwrap();
    let running = screens(&graph, 57);
    let names: Vec<_> = running
        .iter()
        .map(|screen| graph.clips[usize::from(screen.animation)].name.as_str())
        .collect();
    assert_eq!(
        names,
        ["combat:rifle:aim_still_up", "combat:rifle:look_still_up"]
    );
    let left_out: Vec<_> = running[0]
        .mask
        .iter()
        .flat_map(|mask| mask.iter().enumerate())
        .filter(|(_, moves)| !**moves)
        .map(|(node, _)| node)
        .collect();
    assert_eq!(left_out, [27, 30, 38, 42]);
    assert_eq!(running[1].mask, None, "no mask is every node");
}
