//! Reach takes the cloud picture and motion from sky zero, including when
//! the visible sky of the camera is a different one (Sapien 0x140B1D450).

use crate::render::render_stages::{DrawOverrides, OverrideValue, TextureSlot};
use crate::render::views::game_views::ReachView;

pub(in crate::decorators) fn cloud(view: &ReachView, out: &mut DrawOverrides) {
    let Some(gel) = &view.gel else { return };
    let Some(picture) = gel.image(0) else { return };
    out.values.push((None, "v_cloud_motion", OverrideValue::Vec4(gel.motion)));
    for name in ["cloud_texture", "k_ps_texture_cloud", "analytical_gel"] {
        out.textures.push((None, TextureSlot::Name(name), picture.clone()));
    }
}

/// This pass reads the first coefficient as a brightness multiplier, not
/// the ordinary surface shader's interpolated wetness amount.
pub(in crate::decorators) fn wetness(view: &ReachView, out: &mut DrawOverrides) {
    let mut coefficients = view.wetness.rows[1];
    coefficients[0] = view.wetness.dim_decorators;
    out.values.push((None, "k_ps_wetness_coefficients", OverrideValue::Vec4(coefficients)));
}
