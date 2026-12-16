//! A model's materials resolved to the textures a slot-drawn material
//! samples, across every game: the slots, the textures and their detail
//! composition, and binding a slot to its bitmap. Each game's own shader
//! resolution, and the passes compiled from it, are not here.

pub mod binding;
pub mod resolve;
pub mod resolve_halo2;
pub mod slots;
pub mod textures;
