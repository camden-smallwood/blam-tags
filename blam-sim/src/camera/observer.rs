//! What a camera hands the view each frame (Ares `camera/observer.h`,
//! `s_observer_result`): where the eye is, where it looks, which way is up
//! and how wide it sees. GPU-free: the projection a renderer draws through
//! is built from it in [`crate::render::render_view`].

/// A camera's result: the eye and its frame, world space, and how wide it
/// sees. Ares' `s_observer_result` also carries the focus distance and
/// velocities. The vertical field of view and the scales of the view's
/// distances come from this horizontal one through the game's
/// [`CameraRules`](crate::camera::camera_rules::CameraRules).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ObserverResult {
    /// The eye, world space.
    pub position: [f32; 3],
    /// The unit direction it looks.
    pub forward: [f32; 3],
    /// The unit direction above it, square to `forward`.
    pub up: [f32; 3],
    /// Horizontal, degrees, at the observer's own aspect (not the window's).
    pub field_of_view: f32,
}
