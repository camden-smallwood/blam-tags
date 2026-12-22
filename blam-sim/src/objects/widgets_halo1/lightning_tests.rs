//! Lightning starts and ends strips at the authored marker boundaries.

use blam_tags::math::matrix_math::translation;
use crate::render::render_view::ViewFrame;
use super::*;

fn marker(octaves: u32, ends: bool) -> CeLightningMarker {
    CeLightningMarker {
        marker: String::new(),
        ends,
        octaves,
        bounds: [0.0; 3],
        jitter: 0.0,
        thickness: 0.1,
        tint: [1.0; 4],
    }
}

fn lightning(markers: Vec<CeLightningMarker>) -> CeLightningDefinition {
    CeLightningDefinition {
        markers,
        count: 1,
        jitter_source: None,
        thickness_source: None,
        tint_source: None,
        brightness_source: None,
        look: additive(TagReference::default(), false),
        image: 0,
    }
}

fn quads(lightning: &CeLightningDefinition) -> usize {
    let view = ViewFrame {
        eye: [0.0, -10.0, 0.0],
        forward: [0.0, 1.0, 0.0],
        right: [1.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
    };
    let sprite = SpriteAt { view: &view, look: &lightning.look, image: 0, key: PartKey { run: 0, slot: 0 }, center: [0.0; 3], cluster: None };
    let frames: Vec<_> = (0..lightning.markers.len()).map(|at| translation([at as f32, 0.0, 0.0])).collect();
    let mut quads = Vec::new();
    lightning.quads(&[1.0; 4], &[[1.0; 3]; 4], &frames, 1, &sprite, &mut quads);
    quads.len()
}

#[test]
fn a_bolt_of_three_points_or_fewer_is_not_drawn() {
    // One hop at no octaves: two points.
    assert_eq!(quads(&lightning(vec![marker(0, false), marker(0, false)])), 0);
    // One hop at two octaves: five points, four quads.
    assert_eq!(quads(&lightning(vec![marker(2, false), marker(0, false)])), 4);
}

#[test]
fn a_chain_too_short_to_draw_carries_on_into_the_next() {
    // The first marker's chain ends after one plain hop (two points), so
    // it carries on: the third marker's two-octave hop starts from the
    // last point placed, and the whole run of six points draws as one.
    let markers = vec![
        marker(0, false),
        marker(0, true),
        marker(2, false),
        marker(0, false),
    ];
    assert_eq!(quads(&lightning(markers)), 5);
}
