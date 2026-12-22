//! Halo CE's effect particles: the `particle`s that the events of an `effect`
//! let go (`effect_generate_particles`, 0x4D5620), stepped by
//! `particles_update` (0x5E5910) and drawn by `render_particles` through the
//! `effect` shaders of the kit's `fx` folder. Names and formulas are from the
//! Xbox 360 build's symbols (HCEX_Release) and hold in Sapien at the addresses
//! given.
//!
//! The game makes no particle outside the level or in an inactive cluster
//! (0x4B3700, 0x4B3EA0). An effect opened alone has no cluster mask.

pub mod draw;
pub mod events;
pub mod particle;
pub mod read;
pub mod sim;

pub use draw::sprite_basis as ce_sprite_basis;
pub use events::*;
pub use read::*;

#[cfg(test)]
mod tests;
