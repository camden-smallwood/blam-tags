//! The bitmaps widgets show: which part of which image, and how large it
//! sits on the virtual screen.

use std::sync::Arc;

use blam_tags::TagKey;
use blam_tags::bitmap::BitmapHeader;
use blam_tags::math::RealVector2d;

use crate::bitmaps::bitmap_images::{MadeImage, TexelReader};
use crate::tag_files::Tags;

#[derive(Clone)]
pub enum WidgetBitmap {
    Tag { key: TagKey, index: u32 },
    Text(Arc<MadeImage>),
}

/// The image a bitmap widget shows and the part of it its sprite covers.
#[derive(Clone)]
pub struct WidgetImage {
    pub bitmap: WidgetBitmap,
    /// The texture coordinates' scale (xy) and offset (zw).
    pub uv: [f32; 4],
    /// Its size on the virtual screen: the sprite's size in texels, or a
    /// half or third of it in a bitmap made double or triple sized (as the
    /// HUD's meters and reticles are, to stay sharp as they grow).
    pub size: RealVector2d,
    /// What its origin reaches across: its size, less the sheet's
    /// `sprite spacing` on each side for a sprite cut from a sheet.
    pub reach: RealVector2d,
    /// For a meter's ticks, numbered in the bitmap's blue channel, how many
    /// whole ones it shows: the rounds it holds.
    pub meter_rounds: Option<u32>,
}

/// How many rounds a meter's image shows: its highest tick number (its
/// blue value, 1 to 255) among ticks lying wholly inside its part of the
/// bitmap. A tick the crop cuts through is not one of them.
pub fn meter_rounds(tags: &Tags, image: &WidgetImage) -> Option<u32> {
    let WidgetBitmap::Tag { key, index } = &image.bitmap else {
        return None;
    };
    let header = tags.runtime::<BitmapHeader>(key, &()).ok()?;
    let texture = TexelReader::load(tags, &header, *index, 0).ok()?;
    let [width, height] = texture.size();
    let [scale_x, scale_y, left, top] = image.uv;
    let span = |from: f32, to: f32, size: u32| {
        let start = ((from * size as f32).round() as u32).min(size);
        let end = (((from + to) * size as f32).round() as u32).clamp(start, size);
        (start, end)
    };
    let (x0, x1) = span(left, scale_x, width);
    let (y0, y1) = span(top, scale_y, height);
    let mut whole = [true; 256];
    let mut seen = [false; 256];
    for y in y0..y1 {
        for x in x0..x1 {
            let [_, _, blue, alpha] = texture.rgba8(x, y);
            let blue = usize::from(blue);
            if blue == 0 || alpha == 0 {
                continue;
            }
            seen[blue] = true;
            if x == x0 || x + 1 == x1 {
                whole[blue] = false;
            }
        }
    }
    (1..256).rev().find(|&tick| seen[tick] && whole[tick]).map(|tick| tick as u32)
}

/// The image of `sequence` in the bitmap at `path`: the `manual` pixels of
/// it when given, else its first sprite where it has sprites, else its
/// first image whole.
pub fn widget_image(
    tags: &Tags,
    path: &str,
    sequence: usize,
    manual: Option<[f32; 4]>,
) -> Option<WidgetImage> {
    widget_frame(tags, path, sequence, 0, manual)
}

/// Frame `frame` of a widget's sequence, or `None` where the sequence has
/// no such frame. Halo 2 keeps an Elite's version of a plate as a
/// sequence's second frame, beside the Chief's.
pub fn widget_frame(
    tags: &Tags,
    path: &str,
    sequence: usize,
    frame: usize,
    manual: Option<[f32; 4]>,
) -> Option<WidgetImage> {
    let key = tags.key((b"bitm", path)).ok()?;
    let header = tags.runtime::<BitmapHeader>(&key, &()).ok()?;
    // A bitmap made double or triple sized, to stay sharp as it grows,
    // draws at a half or a third of its texels; manual coordinates count
    // in those smaller units.
    let tag = tags.skim(&key).ok()?;
    let sized = |flag| tag.root().has_flag("Flags", flag) || tag.root().has_flag("flags", flag);
    let texels_per_unit = if sized("bitmap is triple sized") {
        3.0
    } else if sized("bitmap is double sized")
        || super::new_hud_definitions_halo2::is_half_sized(path)
        // Halo CE's (MCC's) HUD bitmaps made at twice the size.
        || sized("hud scale 0.5")
    {
        2.0
    } else {
        1.0
    };
    let found = header.sequences.get(sequence);
    if frame > 0 && found.is_none_or(|sequence| frame >= sequence.frame_count()) {
        return None;
    }
    let sprite = found.and_then(|sequence| sequence.sprites.get(frame));
    let index = match (sprite, found) {
        (Some(sprite), _) => usize::try_from(sprite.bitmap_index).ok()?,
        (None, Some(sequence)) => usize::try_from(sequence.first_bitmap_index).unwrap_or(0) + frame,
        (None, None) => 0,
    };
    let image = header.images.get(index)?;
    if image.width == 0 || image.height == 0 {
        return None;
    }
    let (width, height) = (f32::from(image.width), f32::from(image.height));
    let [left, right, top, bottom] = match manual {
        Some(rect) => {
            let [left, top, right, bottom] = rect.map(|unit| unit * texels_per_unit);
            [left / width, right / width, top / height, bottom / height]
        }
        None => sprite.map_or([0.0, 1.0, 0.0, 1.0], |sprite| sprite.rect()),
    };
    let size = RealVector2d { i: (right - left) * width / texels_per_unit, j: (bottom - top) * height / texels_per_unit };
    // A sprite's origin reaches only across its ink, not the padding the
    // sheet keeps around it (`sprite spacing` texels a side, before the
    // bitmap's own sizing): measured in game, the DMR scope's needle and
    // the crosshair dashes. A whole bitmap reaches its edges.
    let padding = match (sprite, manual) {
        (Some(_), None) => f32::from(header.sprite_spacing) * 2.0,
        _ => 0.0,
    };
    let reach = RealVector2d::from_fn(|axis| (size[axis] - padding).max(0.0));
    Some(WidgetImage {
        bitmap: WidgetBitmap::Tag { key, index: u32::try_from(index).ok()? },
        uv: [right - left, bottom - top, left, top],
        size,
        reach,
        meter_rounds: None,
    })
}
