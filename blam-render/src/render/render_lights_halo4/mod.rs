//! Halo 4's lights on the renderer (Ares `render/render_lights`; Halo 4
//! `MidnightLightParfait`): the screen-space lights over the G-buffer
//! ([`screen`], with the object view's feed), the forward-drawn artistic
//! spots ([`forward`]) and the shadowed spots' maps ([`shadows`]). What each
//! light is before any GPU work is blam-sim's (`objects::object_lights_halo4`,
//! `structures::structure_lighting_info_halo4`, `render::render_lights_halo4`).

pub mod forward;
pub mod light_programs;
pub use light_programs::read_h4_light_passes;
pub mod screen;
pub mod shadows;
