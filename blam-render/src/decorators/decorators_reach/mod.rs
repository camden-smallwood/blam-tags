//! Reach's decorators on the GPU (no Ares file: Ares draws decorators inside `render_structure`): a level's decorator
//! sets and an object preview's set. Halo 4 draws its decorators on the same instance.

mod level;
pub use level::*;
mod object;
pub use object::*;
