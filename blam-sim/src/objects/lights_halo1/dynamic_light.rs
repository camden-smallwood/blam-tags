//! A light of Halo CE as it shines on what it reaches: the rows the model
//! stages read, and how strongly it asks for one of an object's two places.

use blam_tags::math::color_math::rgb_brightness_halo1;
use blam_tags::math::real_math::distance;
use blam_tags_definitions::runtime::TagReference;

/// A `light` in one frame of `lights_preprocess_scene` (MCC `0x7FB590`), in the
/// world.
#[derive(Debug, Clone, PartialEq)]
pub struct CeLitLight {
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    /// `radius` times what its value makes of the `radius modifier`. The
    /// specular pass reaches twice as far
    /// ([`HALO1_SPECULAR_RADIUS_SCALE`](crate::objects::object_attachments_halo1::HALO1_SPECULAR_RADIUS_SCALE)).
    pub radius: f32,
    pub color: [f32; 3],
    /// `primary cube map`.
    pub gel: Option<TagReference>,
    /// Seconds on the world's clock, which the functions that turn the gel read
    /// ([`gel_basis`](crate::objects::lights_halo1::light::CeLightDefinition::gel_basis)).
    pub gel_frame: f32,
    /// Falloff and cutoff, radians.
    pub angles: [f32; 2],
}

/// The cosines of a finished light's falloff and cutoff angle, worked out as the
/// load step does in `f64`; both -1 for a falloff of a half turn, which shines
/// all ways.
pub(super) fn cone_cosines([falloff, cutoff]: [f32; 2]) -> [f32; 2] {
    if falloff < std::f32::consts::PI { [falloff, cutoff].map(|angle| f64::from(angle).cos() as f32) } else { [-1.0; 2] }
}

impl CeLitLight {
    /// The spot terms of `rasterizer_set_model_lighting_point_light`: what a
    /// direction's cosine is multiplied by, and what is added. 0 and 1 without a
    /// cone.
    fn spot_terms(&self) -> [f32; 2] {
        let [falloff, cutoff] = cone_cosines(self.angles);
        if falloff == -1.0 || falloff == cutoff {
            return [0.0, 1.0];
        }
        let slope = 1.0 / (falloff - cutoff);
        [slope, -cutoff * slope]
    }

    /// `rasterizer_set_model_lighting_point_light`'s three rows: the position
    /// with `1 / radius²`, the forward and the color each with a spot term.
    pub fn point_rows(&self) -> [[f32; 4]; 3] {
        let [slope, offset] = self.spot_terms();
        let row = |[x, y, z]: [f32; 3], last: f32| [x, y, z, last];
        [row(self.position, 1.0 / (self.radius * self.radius)), row(self.forward, slope), row(self.color, offset)]
    }

    /// How strongly it asks to light the object whose sphere is at `center`:
    /// `real_rgb_color_brightness(color) × (1 − d² / radius²)`, below zero
    /// between its radius and that plus `reach`, the object's. None from there
    /// on.
    pub(super) fn score(&self, center: [f32; 3], reach: f32) -> Option<f32> {
        let away = distance(self.position, center);
        (away < self.radius + reach).then(|| rgb_brightness_halo1(self.color) * (1.0 - away * away / (self.radius * self.radius)))
    }
}
