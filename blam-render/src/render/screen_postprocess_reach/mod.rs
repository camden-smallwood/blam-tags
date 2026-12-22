//! Reach's inputs to the common picture end.

use blam_shade::interface::TextureKind;
use blam_sim::render::screen_postprocess_reach::REACH_SCREEN_NOISE_BITMAP;
use blam_sim::render_methods::render_method_forms::DefaultImage;
use blam_tags_definitions::runtime::TagReference;

use crate::cache::texture_table::TextureTable;
use crate::main::preview_load::LoadCx;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render_methods::render_method_submit::MaterialTexture;

pub(crate) fn noise(cx: &LoadCx<'_>, textures: &TextureTable) -> Option<MaterialTexture> {
    let globals = cx.tags.noted(cx.tags.tag((b"rasg", r"globals\rasterizer_globals")))?;
    let defaults = globals.root().elements("default bitmaps");
    let tag = defaults.get(REACH_SCREEN_NOISE_BITMAP)?.reference("default bitmaps")?;
    let reference = TagReference { group: Some(tag.group), path: tag.name.to_owned() };
    Some(textures.bitmap(cx.tags, Some(&reference), DefaultImage::Black, TextureKind::D2, SamplerState::point_clamp()))
}

/// The green channel of default bitmap 7 (18 × 10, rows top down).
/// Reach's exposure pass binds it at Sapien `0x140B4FE10`.
#[rustfmt::skip]
pub const REACH_EXPOSURE_WEIGHTS: [u8; 180] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 2, 8, 22, 38, 58, 75, 84, 84, 75, 58, 38, 22, 8, 2, 0, 0,
    0, 0, 5, 16, 35, 61, 88, 111, 126, 126, 111, 88, 61, 35, 16, 4, 0, 0,
    0, 2, 10, 25, 51, 85, 125, 157, 176, 176, 157, 125, 85, 51, 25, 8, 2, 0,
    0, 3, 13, 35, 67, 111, 158, 199, 221, 221, 199, 158, 111, 67, 35, 13, 2, 0,
    1, 4, 17, 41, 80, 130, 186, 229, 255, 255, 229, 186, 130, 80, 41, 17, 3, 0,
    1, 5, 17, 43, 83, 135, 192, 239, 255, 255, 239, 192, 135, 83, 43, 17, 4, 0,
    1, 3, 15, 36, 71, 117, 164, 206, 229, 229, 206, 164, 117, 71, 36, 15, 3, 0,
    0, 2, 8, 25, 50, 84, 120, 152, 169, 169, 152, 120, 84, 50, 25, 8, 2, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];
