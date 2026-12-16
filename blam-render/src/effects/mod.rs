//! The GPU halves of Ares `effects/` (particle systems, contrails, beams, decals, light volumes …), by Ares name.
//!
//! - [`particle_emitter`]: the particle program in WGSL, its vertex layout and its uniform block.
//! - [`particle_emitter_material`]: a particle look's material: its pass state by blend mode, its maps and its block.
//! - [`particle_system`]: a placed set of systems (`ParticleSet`): the engine's `ParticleField` stepped to one
//!   moment, and its quads in the world.
//! - [`effects`]: sets into a scene: per system a placeholder mesh whose material feeds the draw its corners for the
//!   draw's view, and the stage that draws them (`particle_stage`).
//! - [`effect_scenery`]: effect scenery's attached effects, loaded as the object view loads the object;
//!   [`effect_scenery_halo1`]: Halo CE's.
//! - [`weather_particle_systems`]: Halo 3 and ODST weather effects (started at the camera for the active clusters'
//!   atmosphere settings); [`weather_particle_systems_halo1`]: Halo CE's weather particles.
//! - [`rain_reach`]: Reach's rain.
//!
//! A still view holds one moment: every set is stepped once, from a fresh field, to the same time, and the
//! systems' seeds are the effect's own (`fixed random seed`, else the play seed of its path), so the same level
//! shows the same particles every load.

pub mod cheap_particle_emitters_reach;
pub mod decals;
pub mod decals_halo1;
pub mod decals_halo2;
pub mod decals_halo4;
pub mod effect_scenery;
pub mod effect_scenery_halo1;
#[allow(clippy::module_inception, reason = "Ares `effects/effects`, as blam-sim's `effects::effects`")]
pub mod effects;
pub mod effects_halo1;
pub mod light_volumes_halo2;
pub mod particle_emitter;
pub mod particle_emitter_material;
pub mod particle_system;
pub mod rain_reach;
pub mod tracers_halo4;
pub mod weather_particle_systems;
pub mod weather_particle_systems_halo1;

#[cfg(any(test, feature = "test-support"))]
pub use effects::particle_stage;
pub use particle_emitter::PARTICLE_ENTRY;
