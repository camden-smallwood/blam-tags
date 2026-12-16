//! The GPU half of Reach's lighting interface (Ares `render/lighting_interface`, Reach): the gel bitmap's upload and an
//! object's frame values (dual vMF, analytical light). The rules are the engine's
//! (`blam_sim::render::lighting_interface_reach`, `blam_sim::render::render_objects_static_lighting_reach`).

mod gel;
pub use gel::*;
mod object;
pub use object::*;
