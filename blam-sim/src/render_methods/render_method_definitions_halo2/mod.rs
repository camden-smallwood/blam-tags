//! Halo 2's shader templates as descriptions (Ares
//! `render_methods/render_method_definitions.h` is Halo 3's counterpart):
//! what a model's material draws as beside its shader.

use crate::decorators::decorators_halo2::DecoratorSlot;
use crate::render::render_layers_dx9::Dx9Layer;

/// How a Halo 2 material is drawn, beside its shader.
#[derive(Debug, Clone, Default)]
pub struct H2MaterialLook {
    /// Which of a model's damage or hologram shaders this is, drawn from no
    /// batch of its own while the object says so.
    pub shield: Option<Dx9Layer>,
    /// A decorator set's shader, and the classification of its vertex shader
    /// its class draws through. Without Game Shaders it cuts out on its base
    /// map's alpha.
    pub decorator: Option<DecoratorSlot>,
}
