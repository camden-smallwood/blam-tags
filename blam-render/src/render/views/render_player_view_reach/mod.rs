//! Reach's level view (Ares `render/views/render_player_view`, Reach): its stage table and the level scene's assembly
//! (structure, objects, sky, effects). Its bloom chain is Reach's and Halo 4's (`screen_postprocess_reach`).

mod compose;
pub use compose::*;
#[cfg(test)]
mod falls_tests;
mod frame;
#[cfg(test)]
mod m10_lighting_tests;
#[cfg(test)]
mod m10_sky_tests;
mod preload;
pub use frame::*;
