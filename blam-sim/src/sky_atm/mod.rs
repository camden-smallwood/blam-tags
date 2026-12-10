//! Sky and atmosphere (Ares `sky_atm/`): tool's `sky_atm_parameters`
//! postprocess and the spectral maths behind its scattering coefficients.

pub mod atmosphere;
pub mod atmosphere_fog_reach;
mod atmosphere_tables;
pub mod sky_math;
pub mod atmosphere_fog_halo4;
pub mod light_shafts_halo4;
pub mod patchy_fog_halo4;
