//! Reach's lens flares on the GPU (Ares `render/render_lens_flares`, Reach): the rig slots over Halo 3's flare layer,
//! and the objects' flares. The flare rules are the engine's (`blam_sim::render::render_lens_flares_reach`).

mod level;
pub use level::*;
mod object;
pub use object::*;
