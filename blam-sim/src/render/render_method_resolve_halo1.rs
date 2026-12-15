//! What a Halo CE model's material draws as, beside its shader (Ares
//! `render_methods/render_method_definitions.cpp` is Halo 3's counterpart):
//! whether it is an object's overlay, and which image of its bitmaps it draws.

/// How a Halo CE material is drawn, beside its shader.
#[derive(Debug, Clone, Default)]
pub struct CeMaterialLook {
    /// Drawn over the whole model, from no batch of its own: an object's
    /// `modifier shader`.
    pub overlay: bool,
    /// Which image of each bitmap it draws, wrapping at their count.
    pub permutation: usize,
}
