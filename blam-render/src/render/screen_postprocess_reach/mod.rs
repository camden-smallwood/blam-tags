//! Reach's inputs to the common picture end.

use blam_shade::interface::TextureKind;
use blam_sim::render::screen_postprocess_reach::REACH_SCREEN_NOISE_BITMAP;
use blam_sim::render_methods::render_method_forms::DefaultImage;
use blam_tags::bitmap::BitmapHeader;
use blam_tags_definitions::runtime::TagReference;

use crate::cache::texture_table::TextureTable;
use crate::main::preview_load::LoadCx;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render_methods::render_method_submit::MaterialTexture;

/// The noise of the screen effects and its size in texels. It repeats, one
/// texel to a pixel of the picture.
pub(crate) fn noise(cx: &LoadCx<'_>, textures: &TextureTable) -> Option<(MaterialTexture, [f32; 2])> {
    let globals = cx.tags.noted(cx.tags.tag((b"rasg", r"globals\rasterizer_globals")))?;
    let defaults = globals.root().elements("default bitmaps");
    let tag = defaults.get(REACH_SCREEN_NOISE_BITMAP)?.reference("default bitmaps")?;
    let reference = TagReference { group: Some(tag.group), path: tag.name.to_owned() };
    let header = cx.tags.noted(cx.tags.runtime::<BitmapHeader>(tag, &()))?;
    let size = header.images.first().map(|image| [image.width, image.height].map(|side| f32::from(side.max(1))))?;
    let sampler = SamplerState { address: [wgpu::AddressMode::Repeat; 3], ..SamplerState::point_clamp() };
    Some((textures.bitmap(cx.tags, Some(&reference), DefaultImage::Black, TextureKind::D2, sampler), size))
}
