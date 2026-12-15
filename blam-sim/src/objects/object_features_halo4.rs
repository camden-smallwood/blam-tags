//! Which of the loaded model's features are Halo 4's own, by the path the load gate names, and how each
//! moves and what it reads.

/// What only a Halo 4 object brings to its preview: its lights, flares, camo, shield, self shadow, tracers, colour grading and
/// bounding sphere.
#[derive(Debug, Clone, Default)]
pub struct H4Features {
    /// Halo 4's attached `light`s and `cheap_light`s.
    pub lights: Vec<crate::objects::object_lights_halo4::H4Light>,
    pub cheap_lights: Vec<crate::objects::object_lights_halo4::H4CheapLight>,
    /// Halo 4's attached `lens_flare`s.
    pub flares: Vec<crate::effects::lens_flares_halo4::H4FlareAt>,
    /// `globals`' active camo, for a Halo 4 object.
    pub camo: Option<std::sync::Arc<crate::render::render_active_camo_halo4::H4Camo>>,
    /// A Halo 4 object's shield impact.
    pub shield: Option<std::sync::Arc<crate::render::render_shield_halo4::H4Shield>>,
    /// Whether a Halo 4 object shadows itself, and how.
    pub shadow_caster: Option<crate::render::render_lightmap_shadows_halo4::H4ShadowCaster>,
    /// Halo 4's point-to-point tracers.
    pub tracers: Vec<crate::effects::tracers_halo4::H4TracerAt>,
    /// Halo 4's final composite colour grading: the default camera fx
    /// settings' 16-cube lookup.
    pub color_grading: Option<crate::bitmaps::bitmap_images::Gen3Bitmap>,
    /// A Halo 4 object's `bounding offset` (in its node 0's frame) and
    /// `bounding radius`, which its holograms frame their screen effects by.
    pub bounding_sphere: Option<([f32; 3], f32)>,
    /// How many change colours a Halo 4 object has (its `change colors`
    /// block, at most four): those its materials read as theirs, the rest
    /// as white.
    pub change_color_count: u8,
    /// Beside the preview's vertices: each one's raw `vertex color` red,
    /// saturated, which Halo 4 writes as the position's w for every vertex
    /// type (`next::games::halo4::object_frame::h4_vertex_alpha`).
    pub vertex_alpha: Vec<f32>,
    /// Beside the preview's vertices: each one's raw `texcoord1`, the second
    /// UV, decompressed (`RenderVertex::texcoord1`), which Halo 4's skinned
    /// and rigid vertices carry at `TEXCOORD5` and materials read as
    /// `texcoord.zw` (`next::games::halo4::object_frame::h4_vertex_extra`).
    pub texcoord1: Vec<[f32; 2]>,
}


use crate::models::model_features::{attached_feature, features};

features!(H4Features {
    lights => "h4.lights",
    cheap_lights => "h4.cheap_lights",
    flares => "h4.flares",
    tracers => "h4.tracers";
    skip camo, shield, shadow_caster, color_grading, bounding_sphere, change_color_count, vertex_alpha, texcoord1
});

attached_feature!(crate::objects::object_lights_halo4::H4Light, moves: |at| at.animates(), inputs: |at| at.inputs().collect());

attached_feature!(crate::objects::object_lights_halo4::H4CheapLight, moves: |at| at.animates(), inputs: |at| at.inputs().collect());

attached_feature!(sprite crate::effects::lens_flares_halo4::H4FlareAt, moves: |at| at.animates(), inputs: |at| at.inputs().collect());

// Simulations run on whenever there are any.
attached_feature!(sprite crate::effects::tracers_halo4::H4TracerAt, moves: |_at| true, inputs: |at| at.scale_names().into_iter().collect());
