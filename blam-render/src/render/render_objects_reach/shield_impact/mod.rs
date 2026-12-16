//! Reach's shield impact (`explicit\shield_impact`) on the GPU: a level's shields and an object's. Halo 4's shield is
//! near-identical and draws beside it.

pub(crate) mod level;
pub use level::*;
mod object;
pub use object::*;
