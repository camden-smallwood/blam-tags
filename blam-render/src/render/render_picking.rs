//! What a pick names (Ares `render/render_debug`'s object picking has no
//! counterpart for the id buffer; a Rust module here): the kind and index a
//! [`PickId`](crate::render::render_instance::PickId) decodes to.

/// What a [`PickId`] names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Picked {
    Nothing,
    Instance(u32),
    Object(u32),
    Other(u8, u32),
}

