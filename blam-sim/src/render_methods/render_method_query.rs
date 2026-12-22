//! What a uniform's or an extern's name says by itself, without the shader that
//! has it.

use crate::render_methods::render_method_forms::IDENTITY_TRANSFORM;
use crate::render_methods::render_method_types::Gen3Value;

/// A bitmap transform (`UserParameter_<name>_xform`) of a bitmap that neither
/// the shader nor its options declare (a light volume's `opacity_texture`):
/// identity, as tool's `render_method_update_real_parameter` starts every one.
pub fn unbound_xform(name: &str) -> Option<Gen3Value> {
    (name.starts_with("UserParameter_") && name.ends_with("_xform")).then_some(Gen3Value::Floats(IDENTITY_TRANSFORM))
}

/// Which of the object's change colors an extern names
/// (`render_method_submit`'s `get_extern_constant`).
pub fn gen3_extern_change_color(name: &str) -> Option<usize> {
    [
        "change color primary",
        "change color secondary",
        "change color tertiary",
        "change color quaternary",
    ]
    .iter()
    .position(|known| *known == name)
}
