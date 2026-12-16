//! Tests of `widgets_halo1::lightning` (moved from Baboon's ce/widgets).


// The imports the module these tests were written in had.
use crate::bitmaps::bitmap_images::Image;
use crate::render::render_view::ViewFrame;
use crate::render::render_blend_halo1::FramebufferBlend;
use crate::objects::widgets_halo1::lightning::*;
use std::sync::Arc;

use crate::bitmaps::bitmap_texels::TextureImage;

fn marker(x: f32, octaves: u32, ends: bool) -> LightningMarker {
    LightningMarker {
        node: 0,
        position: [x, 0.0, 0.0],
        axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        ends,
        octaves,
        bounds: [0.0; 3],
        jitter: 0.0,
        thickness: 0.1,
        tint: [1.0; 4],
    }
}

fn lightning(markers: Vec<LightningMarker>) -> CeLightning {
    CeLightning {
        object: 0,
        markers,
        count: 1,
        jitter_source: None,
        thickness_source: None,
        tint_source: None,
        brightness_source: None,
        blend: FramebufferBlend::default(),
        nonlinear_tint: false,
        sort_bias: false,
        image: Arc::new(Image::Flat(TextureImage {
            rgba: Arc::new(vec![0; 4].into()),
            width: 1,
            height: 1,
            repeat_x: true,
            repeat_y: true,
            scale: [1.0, 1.0],
        })),
    }
}

fn quads(lightning: &CeLightning) -> usize {
    let view = ViewFrame {
        eye: [0.0, -10.0, 0.0],
        forward: [0.0, 1.0, 0.0],
        right: [1.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
    };
    let mut quads = Vec::new();
    lightning.quads(&[1.0; 4], &[[1.0; 3]; 4], None, &view, 1, &mut quads);
    quads.len()
}

#[test]
fn a_bolt_of_three_points_or_fewer_is_not_drawn() {
    // One hop at no octaves: two points.
    assert_eq!(quads(&lightning(vec![marker(0.0, 0, false), marker(1.0, 0, false)])), 0);
    // One hop at two octaves: five points, four quads.
    assert_eq!(quads(&lightning(vec![marker(0.0, 2, false), marker(1.0, 0, false)])), 4);
}

#[test]
fn a_chain_too_short_to_draw_carries_on_into_the_next() {
    // The first marker's chain ends after one plain hop (two points), so
    // it carries on: the third marker's two-octave hop starts from the
    // last point placed, and the whole run of six points draws as one.
    let markers = vec![
        marker(0.0, 0, false),
        marker(1.0, 0, true),
        marker(2.0, 2, false),
        marker(3.0, 0, false),
    ];
    assert_eq!(quads(&lightning(markers)), 5);
}
