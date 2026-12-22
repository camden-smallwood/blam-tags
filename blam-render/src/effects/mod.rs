//! Drawing adapters for the simulation's particles, trails, scenery effects
//! and atmospheric populations.

pub mod cheap_particles;
pub mod decals;
pub mod decals_halo1;
pub mod decals_halo2;
pub mod decals_halo4;
pub mod effect_feed;
pub mod effect_scenery;
pub mod effect_scenery_halo1;
#[allow(clippy::module_inception, reason = "Ares `effects/effects`, as blam-sim's `effects::effects`")]
pub mod effects;
pub mod particle_emitter;
pub mod particle_emitter_material;
pub mod particle_system;
pub mod rain_reach;
pub mod tracers_halo4;
pub mod weather;
pub mod weather_particle_systems;
pub mod weather_particle_systems_halo1;

pub use particle_emitter::PARTICLE_ENTRY;
