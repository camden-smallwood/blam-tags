//! Effects and the states of their particles, contrails, beams and light volumes (Ares `effects/`), and the world around them.
pub mod surroundings;
pub mod effect_rules;
pub mod effect_globals;
pub mod sort_bias;
pub mod tag_image;
pub mod effect_world;
pub mod effect_lightprobe;
pub mod trail_world;
pub mod flare_world;
pub mod classic_effects;
pub mod rain_reach;
pub mod weather_halo1;
// Ares names the folder and its `effects.cpp` alike.
#[allow(clippy::module_inception)]
pub mod effects;
pub mod effect_step_events;
pub mod particles;
pub mod cheap_particles_reach;
pub mod light_volumes;
pub mod tracers_halo4;
pub mod strips;
pub mod lens_flares;
pub mod lens_flares_gen3;
pub mod ripples;
pub mod screen_effect;
pub mod screen_effect_halo2;
pub mod screen_effect_halo4;
pub mod particles_halo2;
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
pub mod decals_reach;
pub mod lens_flares_halo4;
pub mod lens_flares_speartest;
pub mod weather_particle_systems;

#[cfg(test)]
mod contrails_halo1_tests;
#[cfg(test)]
mod effect_world_tests;
