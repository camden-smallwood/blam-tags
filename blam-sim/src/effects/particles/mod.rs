//! The particle systems of effects, for Halo 2, Halo 3, ODST, Reach and Halo 4:
//! what the tags say ([`system`]), and every one that runs in a world
//! ([`sim::ParticleWorld`]). The game updates most of them on the card, but
//! nothing in the update needs it, so they run here, a step a frame, with their
//! movement controllers, and draw as sprites, particle models or distortion.

pub mod rules;
pub use rules::*;
pub mod property;
pub use property::*;
pub mod seeds;
pub use seeds::*;
pub mod shader;
pub use shader::*;
pub mod look;
pub use look::*;
pub mod emitter;
pub use emitter::*;
pub mod movement;
pub mod global_force;
pub mod collision_heap;
pub use movement::*;
pub mod system;
pub use system::*;
pub mod sim;
pub use sim::*;
pub mod vertices;
pub use vertices::*;
pub mod live;
pub use live::*;
pub mod emitter_terms_halo4;
pub mod particle_definitions_halo4;
