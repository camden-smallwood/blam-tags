//! Which of the loaded model's features are Reach's own, by the path the load gate names, and how each
//! moves and what it reads.

/// What only a Reach object brings to its preview: its lights,
/// shield, camo, self shadow and composite noise.
#[derive(Debug, Clone, Default)]
pub struct ReachFeatures {
    /// Reach's attached `light`s and `cheap_light`s.
    pub lights: Vec<crate::objects::object_lights_reach::ReachLight>,
    pub cheap_lights: Vec<crate::objects::object_lights_reach::CheapLight>,
    /// Reach's shield impact, as its damage sections choose it.
    pub shield: Option<std::sync::Arc<crate::render::render_shield_reach::ReachShield>>,
    /// `globals`' active camo curves, for a Reach object.
    pub camo: Option<std::sync::Arc<crate::render::render_active_camo_reach::ReachCamo>>,
    /// Whether a Reach object shadows itself, and its map's biases.
    pub shadow_caster: Option<crate::render::render_lightmap_shadows_reach::ReachShadowCaster>,
    /// Reach's final composite noise map, for an object with an area screen
    /// effect that adds bright or dark noise.
    pub screen_noise: Option<crate::bitmaps::bitmap_images::Gen3Bitmap>,
}


use crate::models::model_features::{attached_feature, features};

features!(ReachFeatures {
    lights => "reach.lights",
    cheap_lights => "reach.cheap_lights";
    skip shield, camo, shadow_caster, screen_noise
});

attached_feature!(crate::objects::object_lights_reach::ReachLight, moves: |at| at.animates(), inputs: |at| at.inputs().collect());

attached_feature!(crate::objects::object_lights_reach::CheapLight, moves: |at| at.animates(), inputs: |at| at.inputs().collect());
