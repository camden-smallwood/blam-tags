//! The opened object's point lights for a frame
//! (`lights_prepare_for_object_dynamic`).

use crate::render::render::ModelGpuFrame;

impl ModelGpuFrame {
    /// `lights_prepare_for_object_dynamic`, for the opened object and what it
    /// holds, as one sphere around the model.
    pub fn ce_point_lights(
        &self,
    ) -> Vec<[[f32; 4]; blam_sim::objects::lights_halo1::CE_POINT_LIGHT_ROWS]> {
        self.ce_point_lights_with(&[])
    }

    /// The same, with lights the object's effects have made besides.
    pub fn ce_point_lights_with(
        &self,
        made: &[blam_sim::objects::lights_halo1::CeLight],
    ) -> Vec<[[f32; 4]; blam_sim::objects::lights_halo1::CE_POINT_LIGHT_ROWS]> {
        if self.preview.ce.lights.is_empty() && made.is_empty() {
            return Vec::new();
        }
        let lights: std::borrow::Cow<'_, [blam_sim::objects::lights_halo1::CeLight]> = if made.is_empty() {
            std::borrow::Cow::Borrowed(&self.preview.ce.lights)
        } else {
            std::borrow::Cow::Owned(self.preview.ce.lights.iter().chain(made).cloned().collect())
        };
        let (low, high) = (self.preview.bounds_min, self.preview.bounds_max);
        let center: [f32; 3] = std::array::from_fn(|axis| (low[axis] + high[axis]) * 0.5);
        let reach = (0..3)
            .map(|axis| (high[axis] - center[axis]).powi(2))
            .sum::<f32>()
            .sqrt();
        let bones = self.bones.as_ref().map(|bones| bones.as_slice());
        let state = |object: u8| self.ce.state_of(object);
        (0..self.ce.objects.len().max(1) as u8)
            .map(|object| {
                blam_sim::objects::lights_halo1::point_light_rows(&lights, object, center, reach, state, bones)
            })
            .collect()
    }
}
