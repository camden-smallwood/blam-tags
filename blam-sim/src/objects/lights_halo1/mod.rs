//! Halo CE's lens flares: what `attachments_new` hangs on an object as a
//! `light`, and the sprites `rasterizer_lens_flares_draw` makes of one.

use blam_tags::math::color_math::rgb_colors_interpolate_halo1;
use blam_tags::math::color_math::RgbInterpolation;
use crate::tag_files::tag_fields::function_slot_of;
use crate::tag_files::tag_fields::has_flag;
use crate::effects::lens_flares::FlareSprite;
use crate::render::render_view::ViewFrame;
use crate::render::render_view::posed_on;
use crate::math::function_definitions_halo1::transition_evaluate;
use crate::tag_files::tag_fields::argb;
use blam_tags::math::real_math::UNSET;
use blam_tags::math::real_math::dot;
use blam_tags::math::real_math::lerp;

/// A light's colour as the game keeps it in the light's datum (`light+20`)
/// from frame to frame. `lights_preprocess_scene` interpolates into it (MCC
/// tag_test `0x7FBA2D`, and `0x4E7058` through `rgb_colors_interpolate_and_
/// scale` `sub_4E7030`), and a hue of exactly 1 writes nothing, so the light
/// keeps its colour of the frame before, which the change-colour blend then
/// works on again (`ida_q2_ce_hsv.md`). A new light's datum is zeroed
/// (`datum_new`), so it starts black. Not kept: the post-scale `*= 1 −
/// unit+864` the game applies after (no unit drives a preview's light). A
/// frame here is a call whose inputs differ from the last's: one frame's
/// several readers (point light rows, flare sprites, occlusion patches) see
/// the same colour, and a still holds one frame's step.
#[derive(Debug, Default)]
pub struct HeldLightColor(std::sync::Mutex<HeldLightState>);

#[derive(Debug, Default, Clone, Copy)]
struct HeldLightState {
    /// The last frame's inputs, bit for bit.
    inputs: Option<[u32; 4]>,
    /// The colour the frame before left in the datum.
    before: [f32; 3],
    /// The colour this frame left.
    now: [f32; 3],
}

impl Clone for HeldLightColor {
    fn clone(&self) -> Self {
        Self(std::sync::Mutex::new(*self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner)))
    }
}

impl HeldLightColor {
    /// This frame's colour for `inputs` (the light's value and change
    /// colour): `work` from the datum's colour of the frame before.
    pub fn frame(&self, inputs: [f32; 4], work: impl FnOnce([f32; 3]) -> [f32; 3]) -> [f32; 3] {
        let mut state = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let bits = inputs.map(f32::to_bits);
        if state.inputs == Some(bits) {
            return state.now;
        }
        state.inputs = Some(bits);
        state.before = state.now;
        state.now = work(state.before);
        state.now
    }
}

pub mod light;
pub use light::*;
pub mod point;
pub use point::*;
pub mod effect;
pub use effect::*;
pub mod dynamic_light;
pub mod level_flare;
pub mod sun_glow;

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
mod placement_tests;
