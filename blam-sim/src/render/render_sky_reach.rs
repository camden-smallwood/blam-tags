//! Reach's sky objects as `adjust_sky_object_position` moves them: a sky
//! model that attaches to the camera, and its parallax.

use crate::tag_files::BackendTags;

/// A sky's `Sky parallax percent` where its model sets `If sky attaches to
/// camera` (by name, from the model tag's own layout), else `None`.
/// `get_object_values` (the 360's 0x830701b8) sets the render value flag
/// `adjust_sky_object_position` reads from that model flag and stores the
/// parallax × 255 beside it.
pub fn sky_camera_parallax(provider: &mut BackendTags, scenery: &str) -> Option<f32> {
    let tag = provider.read_tag("scenery", scenery).ok()?;
    let model = tag.root().field("object").and_then(|f| f.as_struct())?.read_tag_ref_path("model")?;
    let model = provider.read_tag("model", &model).ok()?;
    let root = model.root();
    let attached = root.read_flag_names("flags")?.iter().any(|(_, name)| name.starts_with("If sky attaches to camera"));
    attached.then(|| root.read_real("Sky parallax percent").unwrap_or(0.0))
}
