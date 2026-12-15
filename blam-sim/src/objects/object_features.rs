//! Which of the loaded model's features are Halo 3's and ODST's own, by the path the load gate names,
//! and how each moves and what it reads.

/// What only a Halo 3 or ODST object brings to its preview: its lights,
/// shield override, leaves, VISR and motion blur.
#[derive(Debug, Clone, Default)]
pub struct H3Features {
    /// The model's own `shield impact parameter override`.
    pub shield: Option<std::sync::Arc<crate::render_methods::render_method_types::Gen3ShieldSettings>>,
    /// What each object in the preview (the opened one, 0, and those
    /// attached) gives its own shield impact.
    pub object_shields: Vec<crate::render_methods::render_method_types::Gen3ObjectShield>,
    pub lights: Vec<crate::objects::object_lights_halo3::H3Light>,
    pub leaves: Vec<std::sync::Arc<crate::effects::leaves_halo3::H3LeavesAt>>,
    /// ODST's VISR, for an object with an effect that turns it on.
    pub vision: Option<std::sync::Arc<crate::render::render_hud_camera_view_odst::H3Vision>>,
    /// ODST's motion blur, for an object with an effect that moves the view.
    pub motion_blur: Option<crate::render::render_hud_camera_view_odst::H3MotionBlur>,
    /// The main object's class in `hud_camera_view`'s table, kept for an
    /// attached object's screen effect that turns VISR on: its settings are
    /// read by the class of the object being looked through, not the
    /// attachment's.
    pub vision_class: Option<usize>,
    /// Each vertex's baked colour (`raw_vertex.vertex color`), parallel to
    /// the preview's vertices up to the last vertex of a mesh flagged `mesh
    /// has vertex color` (empty when none is; a vertex past the end is
    /// black).
    pub vertex_colors: Vec<[f32; 3]>,
    /// The batches (`LoadedRenderModel::batches` indices) of meshes flagged
    /// `mesh has vertex color`: an object draws them with the
    /// `static_per_vertex_color` entry, reading [`Self::vertex_colors`]
    /// (Ares `render/render_mesh.cpp:536`).
    pub vertex_color_batches: Vec<usize>,
}


use crate::models::model_features::{Feature, attached_feature, features};

features!(H3Features {
    lights => "h3.lights",
    leaves => "h3.leaves";
    skip shield, object_shields, vision, motion_blur, vision_class, vertex_colors, vertex_color_batches
});

attached_feature!(crate::objects::object_lights_halo3::H3Light, moves: |at| at.animates(), inputs: |at| at.inputs().collect());

impl Feature for crate::effects::leaves_halo3::H3LeavesAt {
    const SPRITE: bool = true;

    fn moves(&self) -> bool {
        true
    }
}
