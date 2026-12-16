//! Halo 3's decorator draw distances (`render_decorators`, MCC `0x18027F8B4`): the throttle's fade
//! scale after MCC's video setting, the camera's fov scale and the cull distance a group's sphere is
//! tested against. The renderer's draw is blam-render's `decorators::decorators`; visibility's
//! decorator fade reads the cull distance here.

use crate::render::render_view::View;

/// The throttle's `decorator fade dist scale` as the tags give it: element
/// 0 (one player) of the scenario's `performance throttles`, else of
/// `globals\default.performance_throttles` (`update_current_performance_throttles`).
/// It is 1 in every Halo 3 MCC throttle tag (the kit's 22, checked).
pub const DECORATOR_TAG_THROTTLE: f32 = 1.0;

/// MCC's video quality setting that scales the decorator throttle (the
/// second byte of the settings word at `0x182D3A24C`; it also scales the
/// instance and object fades and the object LOD). 2, MCC's default
/// (`sub_180006BB0` writes `0x02020202`) and its highest.
pub const MCC_DECORATOR_QUALITY: u8 = 2;

/// The current throttle's `decorator_fade_distance_scale` after MCC's
/// `performance_throttles_apply_video_settings_mcc` (`0x1800D864A`):
/// `f` = 0.5, 1 or 3 for setting 0, 1 or 2, applied twice, each time
/// clamped to [0, 8]. The tags' 1 at setting 2 is 8.
#[allow(clippy::manual_clamp, reason = "max then min sends NaN to the lower bound; clamp would keep it NaN")]
pub fn mcc_decorator_throttle(tag: f32, setting: u8) -> f32 {
    let f = match setting {
        0 => 0.5,
        2 => 3.0,
        _ => 1.0,
    };
    let once = (tag * f).max(0.0).min(8.0);
    (once * f).max(0.0).min(8.0)
}

/// The camera's `k_single_wide_fov_scale`: the rendered vertical field of
/// view and the camera's `field_of_view_scale` are the observer's times
/// this (MCC `0x1802A628C`, Ares `render_cameras.cpp:152`).
pub const SINGLE_WIDE_FOV_SCALE: f32 = 0.785;

/// `rasterizer_camera_get_fov_scale` (MCC `0x180279E8C`) for a whole-screen
/// view: `field_of_view_scale = 0.785 · observer hfov / 70°`
/// (`observer_result_compute_parameters`, MCC `0x1801815F4`), the
/// observer's vertical field of view being the view's over 0.785 and its
/// horizontal one that at the observer's aspect, MCC Sapien's constant 4/3
/// (`camera::game_fov`), not the view's; at least 0.001.
pub fn camera_fov_scale(view: &View) -> f32 {
    use crate::render::render_cameras::observer_fov_scale;
    let py = view.projection[1][1].abs();
    if py.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return 1.0;
    }
    let vfov = (2.0 * (1.0 / py).atan()).min((std::f32::consts::PI - 1e-3) * SINGLE_WIDE_FOV_SCALE);
    (SINGLE_WIDE_FOV_SCALE * observer_fov_scale(vfov, (70f32).to_radians())).max(0.001)
}

/// What `render_decorators` (MCC `0x18027F8B4`) multiplies a set's start
/// and end fade by for `view`: the throttle over the camera's fov scale,
/// times MCC's resolution scale `max(w/1280, h/720)` (`decorator_res_scaled`).
pub fn decorator_distance_scale(view: &View) -> f32 {
    let res = (view.size[0] as f32 / 1280.0).max(view.size[1] as f32 / 720.0);
    mcc_decorator_throttle(DECORATOR_TAG_THROTTLE, MCC_DECORATOR_QUALITY) / camera_fov_scale(view) * res
}

/// ODST's decorator throttle over Halo 3's: the tags' 1 (atlas_tag_test's
/// `performance_throttles_update` `0x14092DB30` calls the video-settings
/// scale `sub_140345B10` only when `sub_14014E0F0`, which returns 0,
/// agrees; the user: ODST follows atlas_tag_test) over MCC Halo 3's 8.
/// [`decorator_distance_scale`] carries Halo 3's throttle, so ODST's start
/// and end fades are multiplied by this (the same products).
pub fn odst_fade_ratio() -> f32 {
    DECORATOR_TAG_THROTTLE / mcc_decorator_throttle(DECORATOR_TAG_THROTTLE, MCC_DECORATOR_QUALITY)
}

/// The distance from the eye past which `render_decorators` skips a group
/// whose sphere has `radius`: `(1 − early cull)(scaled end + radius)`.
pub fn decorator_cull_distance(view: &View, end_fade: f32, radius: f32, early_cull: f32) -> f32 {
    (1.0 - early_cull) * (decorator_distance_scale(view) * end_fade + radius)
}
