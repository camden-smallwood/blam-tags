//! Halo 3's beams and contrails: ribbons, crosses and tubes of profiles. A beam
//! is worked out whole each frame; a contrail leaves profiles behind as its
//! location moves, so one on a still object draws nothing, as in the game.
//! [`TrailWorld`](crate::effects::trail_world::TrailWorld) runs them, beside
//! the contrails of Halo CE and Halo 2.

pub mod load;
pub use load::*;
mod contrail;
pub(super) mod field;
mod geometry;
pub use geometry::{StripFrame, StripProfile};
#[cfg(test)]
mod tests;
