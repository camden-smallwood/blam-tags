//! What a camera hands the view each frame (Ares `camera/observer.h`,
//! `s_observer_result`): where the eye is, where it looks, which way is up
//! and how wide it sees. GPU-free: the projection a renderer draws through
//! is built from it in [`crate::render::render_view`].

/// A camera's result: the eye and its frame, world space, and its vertical
/// field of view. Ares' `s_observer_result` also carries the focus distance,
/// velocities and the horizontal field of view; a view here takes its
/// aspect from the frame it draws.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ObserverResult {
    /// The eye, world space.
    pub position: [f32; 3],
    /// The unit direction it looks.
    pub forward: [f32; 3],
    /// The unit direction above it, square to `forward`.
    pub up: [f32; 3],
    /// Radians, across the frame's height.
    pub vertical_field_of_view: f32,
}
