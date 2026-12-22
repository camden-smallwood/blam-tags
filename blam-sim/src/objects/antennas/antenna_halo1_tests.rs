//! Halo CE antenna link geometry and sleep cadence.

use super::*;

const VIEW: ViewFrame = ViewFrame {
    eye: [0.0, -10.0, 0.0],
    forward: [0.0, 1.0, 0.0],
    right: [1.0, 0.0, 0.0],
    up: [0.0, 0.0, 1.0],
};

fn segment(offset: [f32; 3], image: u16) -> AntennaVertex {
    AntennaVertex {
        offset, image, strength: 0.0, color: [1.0; 4], rect: [0.0, 1.0, 0.25, 0.75],
        registration: [0.0, 0.25], scale: 0.05, covered: 1.0, hermite_t: 0.0, width: None,
    }
}

fn quads(vertices: Vec<AntennaVertex>) -> Vec<VolumeQuad> {
    let antenna = AntennaDefinition {
        tag: TagReference::default(), marker: String::new(), bitmap: None, vertices,
        curve: None, spring: None, fade_pixels: 100.0, shader: None, classic: true, total_length: 0.1,
        constants: PhysicsConstants::of(GameId::HaloCe),
    };
    let mut points = Vec::new();
    rest_chain([0.0, 0.0, 1.0], [0.0, 0.0, 1.0], &antenna.vertices, &mut points);
    let mut out = Vec::new();
    antenna.quads(&points, &VIEW, &mut out);
    out
}

#[test]
fn an_antenna_runs_straight_out_of_its_marker_facing_the_viewer() {
    let quads = quads(vec![segment([0.0, 0.0, 0.05], 0), segment([0.0, 0.0, 0.05], 1)]);
    // Each segment draws from its own sprite's image.
    assert_eq!(quads.iter().map(|quad| quad.image).collect::<Vec<_>>(), [0, 1]);
    assert_eq!(quads.len(), 2);
    let [(first, _), _, _, (last, _)] = quads[0].corners;
    assert!((first[2] - 1.0).abs() < 1e-6);
    assert!((last[2] - 1.05).abs() < 1e-6);
    // The second starts where the first ends.
    assert!((quads[1].corners[0].0[2] - 1.05).abs() < 1e-6);
    // Facing the viewer down y, its width lies along x.
    assert!(first[1].abs() < 1e-6);
    assert!((first[0] - last[0]).abs() > 0.02);
}

/// A pitched vertex bends the antenna: its rest offset, from `angles`
/// and `length` as tool's postprocess fills it, swings off the link
/// before it. Pitched a quarter turn at yaw 0 off a marker facing up,
/// the first link runs along +x; the second, pitched 0, runs straight
/// on from it, along +x too, not back up the marker.
#[test]
fn a_pitched_antenna_vertex_bends_its_link_off_the_last() {
    let quarter = blam_tags::math::RealEulerAngles2d {
        yaw: 0.0,
        pitch: std::f32::consts::FRAC_PI_2,
    };
    let straight = blam_tags::math::RealEulerAngles2d { yaw: 0.0, pitch: 0.0 };
    let quads = quads([quarter, straight].map(|angles| segment(vertex_rest_offset(angles, 0.05), 0)).into());
    assert_eq!(quads.len(), 2);
    let start = |quad: &VolumeQuad| quad.corners[0].0;
    let end = |quad: &VolumeQuad| quad.corners[3].0;
    // The first runs from the marker out along +x, about its height.
    assert!((start(&quads[0])[0]).abs() < 1e-6);
    assert!((end(&quads[0])[0] - 0.05).abs() < 1e-5, "{:?}", end(&quads[0]));
    // Square to the eye's ray, the sprite's width tilts it a little in z,
    // but nowhere near the 0.05 a link up the marker would climb.
    assert!((end(&quads[0])[2] - 1.0).abs() < 0.02);
    // The second starts where the first's link ends and keeps on along +x.
    assert!((start(&quads[1])[0] - 0.05).abs() < 1e-5, "{:?}", start(&quads[1]));
    assert!((end(&quads[1])[0] - 0.1).abs() < 1e-5, "{:?}", end(&quads[1]));
    assert!((end(&quads[1])[2] - 1.0).abs() < 0.02);
}

#[test]
fn ce_widgets_stop_on_the_fifth_undrawn_tick_and_settle_once_on_return() {
    let mut sleep = ClassicSleep::default();
    for _ in 0..4 {
        assert!(sleep.tick());
    }
    assert!(!sleep.tick());
    assert!(!sleep.tick());
    assert!(sleep.wake(true));
    assert!(!sleep.wake(true));
    assert!(sleep.tick());
}
