//! Reach's lights on the GPU (Ares `render/render_lights`, Reach): the `stli` screen-space light pass, the objects'
//! attached lights' screen and inline lights, and the `light_apply` passes. Reach + Halo 4 share the screen-space light
//! pass: this is `_reach` (the earlier game), and Halo 4 draws through it.

mod attached;
pub use attached::*;
mod programs;
pub use programs::*;
mod screen;
pub use screen::*;
mod screen_shared;
pub use screen_shared::*;
