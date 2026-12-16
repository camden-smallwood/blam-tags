//! Halo CE's effects on the renderer's side: whether an object's played event
//! effects still need frames.

/// Whether a played event effect on `geometry_id` still needs frames: what
/// the object view's simulations found when its last frame stepped the
/// effects ([`events_running`](crate::render::render_transparents_halo1::events_running)).
pub fn ce_events_running(geometry_id: u64) -> bool {
    crate::render::render_transparents_halo1::events_running(geometry_id)
}
