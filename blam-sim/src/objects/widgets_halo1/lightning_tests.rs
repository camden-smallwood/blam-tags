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
    let sprite = SpriteAt { view: &view, look: &lightning.look, image: 0, key: PartKey { run: 0, slot: 0 }, center: [0.0; 3], cluster: None, object: None };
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

/// CE Sapien's lightning draw (0x739C91 to 0x739D7D, submitted at 0x739E21)
/// sorts a strip by the middle of its points' bounds. Points at x = 0, 0.25,
/// 0.5, 0.75, 1 and 2 sort from x = 1; the mean of the strip's corners would
/// be 0.7.
#[test]
fn a_strip_sorts_from_the_middle_of_its_points_bounds() {
    let lightning = lightning(vec![marker(2, false), marker(0, false), marker(0, false)]);
    let view = ViewFrame { eye: [0.0, -10.0, 0.0], forward: [0.0, 1.0, 0.0], right: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0] };
    let sprite = SpriteAt { view: &view, look: &lightning.look, image: 0, key: PartKey { run: 0, slot: 0 }, center: [0.0; 3], cluster: None, object: None };
    let frames: Vec<_> = (0..lightning.markers.len()).map(|at| translation([at as f32, 0.0, 0.0])).collect();
    let mut quads = Vec::new();
    lightning.quads(&[1.0; 4], &[[1.0; 3]; 4], &frames, 1, &sprite, &mut quads);
    assert_eq!(quads.len(), 5);
    for quad in &quads {
        assert_eq!(quad.center, [1.0, 0.0, 0.0]);
    }
}

/// CE Sapien sorts a glow from the mean of its sprites' origins (`build_sprite`
/// 0x672CBF to 0x672D01, divided at 0x6723E3), not the mean of their corners:
/// two sprites hung off their origins (a registration point off the middle)
/// sort from between the origins.
#[test]
fn a_glow_sorts_from_the_mean_of_its_sprites_origins() {
    let look = additive(TagReference::default(), false);
    let view = ViewFrame { eye: [0.0, -10.0, 0.0], forward: [0.0, 1.0, 0.0], right: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0] };
    let sprite = |origin: [f32; 3]| {
        let at = SpriteAt { view: &view, look: &look, image: 0, key: PartKey { run: 0, slot: 0 }, center: origin, cluster: None, object: None };
        // The whole quad above and right of its origin.
        let corner = |x: f32, z: f32| [origin[0] + x, origin[1], origin[2] + z, 0.0, 0.0];
        at.quad([corner(0.0, 0.0), corner(1.0, 0.0), corner(0.0, 1.0), corner(1.0, 1.0)], [1.0; 4])
    };
    let mut quads = vec![sprite([0.0; 3]), sprite([2.0, 0.0, 0.0])];
    sort_from_sprite_origins(&mut quads);
    for quad in &quads {
        assert_eq!(quad.center, [1.0, 0.0, 0.0], "the corners' mean would be [1.5, 0, 0.5]");
    }
}
