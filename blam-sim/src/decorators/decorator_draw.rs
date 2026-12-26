//! How far Halo 3 and ODST draw a set's plants (`render_decorators`, MCC
//! `0x18027F8B4`). The draw itself is blam-render's; what a view sees asks here
//! too.

/// The distance from the eye past which `render_decorators` skips a group whose
/// sphere has `radius`: `(1 − early cull)(scaled end + radius)`. `range` is what
/// the set's fades are scaled by: the throttle's `decorator fade dist scale`
/// over the view's fov scale, times the picture's scale.
pub fn decorator_cull_distance(end_fade: f32, radius: f32, early_cull: f32, range: f32) -> f32 {
    (1.0 - early_cull) * (range * end_fade + radius)
}
