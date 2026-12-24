//! Halo: Reach's frame, for a level and for an object of its own: what a view
//! sees and which features draw it ([`ReachFrame`]), and the frame's own
//! surfaces and stages (`frame`). `render_player_view_reach_load` builds the
//! parts.

mod compose;
mod frame;
#[cfg(test)]
mod kit_tests;
#[cfg(test)]
mod imposter_tests;

pub use compose::ReachFrame;
pub(super) use compose::ReachLayers;
