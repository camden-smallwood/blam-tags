//! The corners of quads that face the screen: Halo 2's light volumes and
//! liquids, and the mean of a quad's corner colors. Places and colors alone:
//! the renderer makes its own records of them.

use crate::effects::light_volumes::VolumeQuad;
use crate::render::render_view::ViewFrame;

/// The mean of a quad's four corner colors: what a quad is drawn in that takes
/// one color.
pub fn mean_color(colors: &[[f32; 4]; 4]) -> [f32; 4] {
    std::array::from_fn(|channel| colors.iter().map(|color| color[channel]).sum::<f32>() * 0.25)
}

/// A screen-facing quad's two axes, turned by `cos` and `sin` in the view's
/// plane: its side (the view's right at no turn) and its lift (the view's up).
pub fn screen_axes(cos: f32, sin: f32, view: &ViewFrame) -> ([f32; 3], [f32; 3]) {
    let side = std::array::from_fn(|axis| view.right[axis] * cos + view.up[axis] * sin);
    let lift = std::array::from_fn(|axis| view.up[axis] * cos - view.right[axis] * sin);
    (side, lift)
}

/// A quad about `center`, `half[0]` along `side` and `half[1]` along `lift`
/// each way, in `color`: the first image of its map lies across it from the top
/// left. Its corners are left top, right top, left bottom, right bottom.
pub fn facing_quad(center: [f32; 3], side: [f32; 3], lift: [f32; 3], half: [f32; 2], color: [f32; 4]) -> VolumeQuad {
    let corner = |x: f32, y: f32, uv: [f32; 2]| {
        let position = std::array::from_fn(|axis| center[axis] + side[axis] * x * half[0] + lift[axis] * y * half[1]);
        (position, uv)
    };
    VolumeQuad {
        corners: [corner(-1.0, 1.0, [0.0, 0.0]), corner(1.0, 1.0, [1.0, 0.0]), corner(-1.0, -1.0, [0.0, 1.0]), corner(1.0, -1.0, [1.0, 1.0])],
        color,
        image: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_corners_keep_their_top_left_map_origin() {
        let color = [0.0, 0.25, 0.5, 1.0];
        let quad = facing_quad([7.0, 3.0, 4.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [2.0, 1.0], color);
        assert_eq!(quad.corners, [
            ([7.0, 1.0, 5.0], [0.0, 0.0]),
            ([7.0, 5.0, 5.0], [1.0, 0.0]),
            ([7.0, 1.0, 3.0], [0.0, 1.0]),
            ([7.0, 5.0, 3.0], [1.0, 1.0]),
        ]);
        assert_eq!(quad.color, color);
    }
}
