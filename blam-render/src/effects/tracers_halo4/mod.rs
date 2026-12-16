//! Halo 4's tracers and light volumes drawn as strips, each through its
//! material's translated pass: an object's trailing and point-to-point
//! tracers ([`object_tracers`]), the object view's strips ([`object_strips`])
//! and the level's ([`level_strips`]). The tracers are blam-sim's
//! (`effects::tracers_halo4`); their packed states are
//! [`crate::gpu_particle::tracer_gpu_halo4`]'s and
//! [`crate::gpu_particle::light_volume_gpu_halo4`]'s.

pub mod level_strips;
pub mod object_strips;
pub mod object_tracers;

// One module (names_final's `effects::tracers_halo4`), kept in three files for size.
pub use level_strips::*;
pub use object_strips::*;
pub use object_tracers::*;
