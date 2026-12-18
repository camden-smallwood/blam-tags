//! Effects and the states of their particles, contrails, beams and light volumes (Ares `effects/`).
pub mod rain_reach;
pub mod weather_halo1;
// Ares names the folder and its `effects.cpp` alike.
#[allow(clippy::module_inception)]
pub mod effects;
pub mod effect_scenery;
pub mod effect_step_events;
pub mod particles;
pub mod cheap_particles_reach;
pub mod cheap_attachments_reach;
pub mod cheap_attachments_halo4;
pub mod light_volumes;
pub mod tracers_halo4;
pub mod strips;
pub mod lens_flares;
pub mod lens_flares_gen3;
pub mod ripples;
pub mod screen_effect;
pub mod screen_effect_halo4;
pub mod particles_halo2;
pub mod effect_parts_halo2;
pub mod light_volumes_halo2;
pub mod liquid_halo2;
pub mod leaves_halo3;
pub mod contrails_common;
pub mod contrails_halo2;
pub mod tracer_properties_halo4;
pub mod particle_systems_halo1;
pub mod contrails_halo1;
pub mod effects_halo1;
pub mod decals_halo2;
pub mod lens_flares_halo4;
pub mod effect_scenery_halo2;
pub mod weather_particle_systems;

#[cfg(test)]
mod contrails_halo1_tests;
