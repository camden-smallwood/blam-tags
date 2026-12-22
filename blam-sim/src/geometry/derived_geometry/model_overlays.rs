//! The collision and physics overlays a model or object names, posed on its
//! own skeleton, built to lie over its render model.

use blam_tags::{JmsFile, JmsNode, TagFile};

use super::{collision_model_geometry, physics_model_geometry};
use crate::animations::animation_pose_solver::read_joint_limits;
use crate::models::models::LoadedRenderModel;
use crate::tag_files::Tags;

/// The model's skeleton, worked out by the first overlay that needs it and
/// shared with the other: reading it parses the whole render model.
pub type OverlaySkeleton = std::cell::OnceCell<Option<Vec<JmsNode>>>;

/// An overlay built off a model: none when the model names nothing to draw,
/// and why when it names something that would not build.
pub type Overlay = Result<Option<LoadedRenderModel>, String>;

/// The `.model`'s collision layer, posed on its own skeleton. `Ok(None)` when
/// the model names no collision model; `Err` saying why when the one it names
/// will not load or build.
pub fn hlmt_collision_overlay(model_tag: &TagFile, tags: &Tags, skeleton: &OverlaySkeleton) -> Overlay {
    let root = model_tag.root();
    let Some(reference) = root.reference("collision model") else { return Ok(None) };
    let collision = tags.raw(reference).map_err(|error| error.to_string())?;
    let skeleton = skeleton.get_or_init(|| model_skeleton(tags, model_tag));
    collision_model_geometry(&collision, skeleton.as_deref())
        .map(Some)
        .map_err(|error| format!("{}.collision_model: {error}", reference.name))
}

/// The `.model`'s physics layer, likewise. Reads both spellings the Halo 2 era
/// definitions used (`physics_model` and `physics model`); the legacy Halo 2
/// `physics` (`phys`) reference is deliberately not resolved: it is not a
/// `phmo` and has no shapes to draw.
pub fn hlmt_physics_overlay(model_tag: &TagFile, tags: &Tags, skeleton: &OverlaySkeleton) -> Overlay {
    let root = model_tag.root();
    let Some(reference) = root.reference("physics_model").or_else(|| root.reference("physics model")) else { return Ok(None) };
    let physics = tags.raw(reference).map_err(|error| error.to_string())?;
    let skeleton = skeleton.get_or_init(|| model_skeleton(tags, model_tag));
    let mut overlay = physics_model_geometry(&physics, skeleton.as_deref()).map_err(|error| format!("{}.physics_model: {error}", reference.name))?;
    overlay.joint_limits = read_joint_limits(&physics, tags.game());
    Ok(Some(overlay))
}

/// The rest pose a `.model` supplies to its collision and physics geometry, as
/// JMS nodes in centimeters: its render model's bind pose, or, on Campaign
/// Evolved, which ships no render models, its `skeleton model`'s.
fn model_skeleton(tags: &Tags, model: &TagFile) -> Option<Vec<JmsNode>> {
    let root = model.root();
    if let Some(reference) = root.reference("render model")
        && let Ok(render) = tags.raw(reference)
        && let Ok(nodes) = blam_tags::jms::render_model_skeleton(&render)
    {
        return Some(nodes);
    }
    let skeleton = tags.raw(root.reference("skeleton model")?).ok()?;
    JmsFile::skeleton_rest_pose(&skeleton).ok()
}

/// The skeleton of the model that owns the collision or physics tag called
/// `name`. Its geometry is stored bone by bone, and the tag holds no bone's
/// place: that is in the render model of the `.model` that names it.
///
/// The tag does not say which that is, so the owner is found by the tag's own
/// name: `flood_tank.collision_model` belongs to `flood_tank.model`. In the
/// Halo 3 kit's 2,486 collision and physics tags that finds a render model that
/// one of the real owners uses 2,479 times; the other 7 have no `.model` beside
/// them, and for them the render model of the same name is asked. Halo CE has no
/// `.model`; its render model is a `gbxmodel`. `None`: nobody was found, and the
/// tag is shown unposed instead of in a wrong pose.
pub(crate) fn owning_skeleton(tags: &Tags, name: &str) -> Option<Vec<JmsNode>> {
    if let Ok(model) = tags.raw((b"hlmt", name))
        && let Some(skeleton) = model_skeleton(tags, &model)
    {
        return Some(skeleton);
    }
    let render = tags.raw((b"mode", name)).or_else(|_| tags.raw((b"mod2", name))).ok()?;
    blam_tags::jms::render_model_skeleton(&render).ok()
}
