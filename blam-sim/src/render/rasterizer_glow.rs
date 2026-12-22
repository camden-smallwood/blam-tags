//! The globals' rasterizer glow map, which the sun glows of Halo CE and Halo 2,
//! their light volumes and Halo 2's liquids draw with.

use blam_tags_definitions::runtime::TagReference;

use crate::effects::tag_image::TagImage;
use crate::tag_files::Tags;

/// `glow` of the globals' `rasterizer data`, whose first image stands in for a
/// Halo CE or Halo 2 light volume's bitmap. None where the globals name none.
pub fn read_glow(tags: &Tags) -> Option<TagImage> {
    let globals = tags.noted(tags.tag((b"matg", r"globals\globals")))?;
    let data = globals.root().elements("rasterizer data").into_iter().next()?;
    let glow = data.reference("glow")?;
    Some(TagImage { bitmap: TagReference { group: Some(glow.group), path: glow.name.to_owned() }, image: 0 })
}
