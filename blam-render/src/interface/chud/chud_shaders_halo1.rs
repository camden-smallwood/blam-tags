//! Halo CE's HUD pass.

use std::sync::{Arc, LazyLock};

use super::chud_shader_definitions::HudPass;

/// CE's pass, over the flat screen's vertex stage, or why it couldn't be made.
pub static CE_PASS: LazyLock<Result<Arc<HudPass>, String>> = LazyLock::new(|| HudPass::flat(CE_PIXEL).map(Arc::new));

/// The pass every CE element draws with: its sprite's colour times the
/// tint, or, for a meter, the lit colour where the sprite's brightness
/// (which orders its pixels along the meter: the ammo meters' bullets
/// count up 4, 8, 12... in their A8Y8 bitmaps' luminance) is within the
/// value and the empty colour past it, both through the sprite's alpha,
/// its shape.
pub const CE_PIXEL: &str = "#version 330
uniform sampler2D s0;
uniform vec4 c0;
uniform vec4 c1;
uniform vec4 c2;
in vec4 v_tc0;
out vec4 out_color;
void main() {
    vec4 texel = texture(s0, v_tc0.xy);
    if (c2.x > 1.5) {
        out_color = texel * c0;
    } else {
        // A meter's pixels light in the order of their brightness, and
        // its alpha is its shape: nothing lights on an empty meter.
        bool lit = c2.x > 0.0 && texel.r <= c2.x + 0.002;
        out_color = lit ? c0 : c1;
        out_color.a *= texel.a;
    }
    out_color.a *= c2.w;
}
";
