//! Sky and atmosphere (Ares `sky_atm/`): the fog, patchy fog, light shafts
//! and weather shelter of a level, tool's `sky_atm_parameters` postprocess and
//! the spectral maths behind its scattering coefficients.

pub mod atmosphere;
pub mod atmosphere_fog_halo4;
pub mod atmosphere_fog_reach;
mod atmosphere_tables;
pub mod light_shafts_halo4;
pub mod patchy_fog;
pub mod patchy_fog_halo4;
pub mod sky_math;
pub mod sky_rules;
pub mod weather_shelter;
