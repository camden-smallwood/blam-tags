//! Halo CE's widgets beyond antennas: light volumes (`light_volume`),
//! lightning (`lightning`) and glows (`glow`), each read from an object's
//! `widgets` block and drawn as screen-facing sprites.

use crate::math::random_math_halo1::CeRandom;
use blam_tags::math::color_math::rgb_colors_interpolate_halo1;
use blam_tags::math::color_math::RgbInterpolation;
use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_fields::function_slot;
use crate::tag_files::tag_fields::function_slot_of;
use crate::tag_files::tag_fields::has_flag;
use crate::tag_files::tag_fields::object_block;
use crate::bitmaps::bitmap_images::Image;
use crate::render::render_view::ViewFrame;
use crate::render::render_view::posed_on;
use crate::render::render_blend_halo1::FramebufferBlend;
use crate::tag_files::tag_fields::argb;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::dot;
use blam_tags::math::real_math::nonzero_unit;
use crate::render::render_quads::AntennaQuad;

/// The paths of `object`'s widgets of `group`, in the order its `widgets`
/// block lists them, empty references left out.
pub fn ce_widget_paths(object: &blam_tags::TagFile, group: [u8; 4]) -> Vec<String> {
    let Some(block) = object_block(object, "widgets") else {
        return Vec::new();
    };
    let group = u32::from_be_bytes(group);
    elements(block, "widgets")
        .iter()
        .filter_map(|widget| widget.read_tag_ref_with_group("reference"))
        .filter(|(kind, path)| *kind == group && !path.is_empty())
        .map(|(_, path)| path)
        .collect()
}

pub mod light_volume;
pub use light_volume::*;
pub mod lightning;
pub use lightning::*;
pub mod glow;
pub use glow::*;

#[cfg(test)]
mod lightning_tests;
