//! The globals' rasterizer glow map, which Halo 2's light volumes and
//! liquids draw by.

use std::sync::Arc;

use crate::tag_files::tag_fields::elements;
use crate::bitmaps::bitmap_images::Image;
use crate::bitmaps::bitmap_images::SamplerKind;
use crate::tag_files::tag_loader::TagLoader;

/// `globals`' `rasterizer data`, whose `glow` stands in for a Halo CE or
/// Halo 2 light volume's bitmap.
pub fn read_glow(reader: &dyn TagLoader) -> Option<Arc<Image>> {
    let globals = reader.load("globals\\globals", "globals", *b"matg").ok()?;
    let data = elements(globals.root(), "rasterizer data");
    let path = data
        .first()?
        .read_tag_ref_path("glow")
        .filter(|path| !path.is_empty())?;
    reader.decode_image(&path, SamplerKind::Texture2D, 0).map(Arc::new)
}
