//! Halo CE's lens flares: what `attachments_new` hangs on an object as a
//! `light`, and the sprites `rasterizer_lens_flares_draw` makes of one.

use blam_tags::math::color_math::rgb_colors_interpolate;
use blam_tags::math::color_math::RgbInterpolation;
use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_fields::function_slot_of;
use crate::tag_files::tag_fields::has_flag;
use crate::tag_files::tag_fields::has_flag_in_any;
use crate::effects::lens_flares::FlareSprite;
use crate::effects::lens_flares::OcclusionOffset;
use crate::bitmaps::bitmap_images::Image;
use crate::render::render_view::ViewFrame;
use crate::render::render_view::posed_on;
use crate::math::periodic_functions_halo1::periodic_evaluate;
use crate::math::function_definitions_halo1::transition_evaluate;
use crate::tag_files::tag_fields::argb;
use blam_tags::math::real_math::UNSET;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::dot;
use blam_tags::math::real_math::lerp;

pub mod light;
pub use light::*;
pub mod flare;
#[cfg(any(test, feature = "test-support"))]
pub use flare::*;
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
