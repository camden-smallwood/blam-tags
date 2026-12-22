//! Halo CE's `particle_system` (`pctl`), which objects carry and effects make:
//! types of particle, each stepping through states of its own while its
//! particles step through theirs, made by default, explosion or jet physics and
//! moved by point physics. Read from the Xbox 360 build's symbols:
//! `particle_system_new_attached`, `particle_system_initialize`,
//! `particle_system_update`, `particle_system_new_particles`, the
//! `particle_system_new_particle_*` and `particle_system_update_particle_default`
//! functions, `randomize_particle_variables`, `particle_system_render` and
//! `build_sprite_rotational`. What the load steps fill in for the game is
//! filled in as the tag is read.

pub mod draw;
pub mod read;
pub mod sim;

pub use read::*;

#[cfg(test)]
mod tests;
