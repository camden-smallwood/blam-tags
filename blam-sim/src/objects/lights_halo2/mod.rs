//! Halo 2's lens flares on objects: `render_submit`'s attachments, then
//! `rasterizer_lens_flares.cpp`. The shape is Halo CE's, in
//! [`crate::app::model_preview::ce::lights`], but the sums are not: brightness, color and rotation
//! animate, occlusion comes in two sizes, and the pixel shader adds a highlight.

use crate::math::color_math::rgb_colors_interpolate;
use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_fields::has_flag;
use crate::tag_files::tag_fields::has_flag_in_any;
use crate::bitmaps::bitmap_images::Image;
use crate::math::function_definitions::tag_function_at;
use crate::render::render_view::ViewFrame;
use crate::render::render_view::posed_on;
use crate::render::render_layers_dx9::Dx9Layer;
use crate::render::render_lights_dx9::Dx9Light;
use crate::effects::effects::for_each_attached_part;
use crate::effects::effects::part_markers;
use crate::objects::object_functions::FunctionValues;
use crate::objects::object_functions::object_input;
use crate::objects::object_attachments::attached;
use crate::math::color_math::RgbInterpolation;
use crate::effects::lens_flares::FlareSprite;
use crate::effects::lens_flares::OcclusionOffset;
use crate::objects::object_markers::MarkerFrame;
use crate::math::real_math::UNSET;
use crate::math::real_math::cross;
use crate::math::real_math::dot;
use crate::math::real_math::lerp;
use crate::math::random_math::lcg_step;
use crate::effects::effect_parts_halo2::H2EffectLight;
use crate::effects::effect_parts_halo2::H2EffectPart;
use crate::bitmaps::bitmap_images::SamplerKind;

pub mod place;
pub use place::*;
pub mod flares;
pub use flares::*;
pub mod light;
pub use light::*;
