//! The bitmaps widgets show: which part of which image, and how large it
//! sits on the virtual screen.

use blam_tags::bitmap::{Bitmap, BitmapDefinition, SamplerKind};
use blam_tags::math::RealVector2d;

use crate::bitmaps::bitmap_images::{Gen3Bitmap, Image};
use crate::tag_files::tag_fields::has_flag;
use crate::tag_files::tag_loader::TagLoader;

/// Image `index` of the bitmap at `path`, as a HUD widget samples it: the
/// engine's decode, kept once per load. The GPU takes the bitmap's own
/// blocks at their whole size where it has them.
pub fn read_hud_bitmap(loader: &TagLoader, path: &str, index: i16) -> Option<Gen3Bitmap> {
    loader.read_gen3_bitmap(path, index, SamplerKind::Texture2D)
}

/// The image a bitmap widget shows and the part of it its sprite covers.
#[derive(Clone)]
pub struct WidgetImage {
    /// The decoded image: a renderer keeps its texture by this `Arc`.
    pub bitmap: Gen3Bitmap,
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
pub fn meter_rounds(image: &WidgetImage) -> Option<u32> {
    let Image::Flat(texture) = image.bitmap.0.as_ref() else {
        return None;
    };
    let (width, height) = (texture.width, texture.height);
    let [scale_x, scale_y, left, top] = image.uv;
    let span = |from: f32, to: f32, size: usize| {
        let start = ((from * size as f32).round().max(0.0) as usize).min(size);
        let end = (((from + to) * size as f32).round().max(0.0) as usize).clamp(start, size);
        (start, end)
    };
    let (x0, x1) = span(left, scale_x, width);
    let (y0, y1) = span(top, scale_y, height);
    let mut whole = [true; 256];
    let mut seen = [false; 256];
    for y in y0..y1 {
        for x in x0..x1 {
            let texel = &texture.rgba[(y * width + x) * 4..][..4];
            let (blue, alpha) = (usize::from(texel[2]), texel[3]);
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
    loader: &TagLoader,
    path: &str,
    sequence: usize,
    manual: Option<[f32; 4]>,
) -> Option<WidgetImage> {
    widget_frame(loader, path, sequence, 0, manual)
}

/// Frame `frame` of a widget's sequence, or `None` where the sequence has
/// no such frame. Halo 2 keeps an Elite's version of a plate as a
/// sequence's second frame, beside the Chief's.
pub fn widget_frame(
    loader: &TagLoader,
    path: &str,
    sequence: usize,
    frame: usize,
    manual: Option<[f32; 4]>,
) -> Option<WidgetImage> {
    let tag = loader.load(path, "bitmap", *b"bitm").ok()?;
    let definition = BitmapDefinition::from_tag(&tag);
    // A bitmap made double or triple sized, to stay sharp as it grows,
    // draws at a half or a third of its texels; manual coordinates count
    // in those smaller units.
    let sized = |flag| has_flag(tag.root(), "Flags", flag);
    let texels_per_unit = if sized("bitmap is triple sized") {
        3.0
    } else if sized("bitmap is double sized")
        || super::new_hud_definitions_halo2::is_half_sized(path)
        // Halo CE's (MCC's) HUD bitmaps made at twice the size.
        || has_flag(tag.root(), "flags", "hud scale 0.5")
    {
        2.0
    } else {
        1.0
    };
    let found = definition.sequences.get(sequence);
    if frame > 0 && found.is_none_or(|sequence| frame >= sequence.frame_count()) {
        return None;
    }
    let sprite = found.and_then(|sequence| sequence.sprites.get(frame));
    let index = match (sprite, found) {
        (Some(sprite), _) => usize::try_from(sprite.bitmap_index).ok()?,
        (None, Some(sequence)) => usize::try_from(sequence.first_bitmap_index).unwrap_or(0) + frame,
        (None, None) => 0,
    };
    let stored = Bitmap::new(&tag).ok()?;
    let image = stored.image(index)?;
    let (width, height) = (image.width() as f32, image.height() as f32);
    let [left, right, top, bottom] = match manual {
        Some(rect) => {
            let [left, top, right, bottom] = rect.map(|unit| unit * texels_per_unit);
            [left / width, right / width, top / height, bottom / height]
        }
        None => sprite.map_or([0.0, 1.0, 0.0, 1.0], |sprite| sprite.rect()),
    };
    let bitmap = read_hud_bitmap(loader, path, i16::try_from(index).ok()?)?;
    let size = RealVector2d { i: (right - left) * width / texels_per_unit, j: (bottom - top) * height / texels_per_unit };
    // A sprite's origin reaches only across its ink, not the padding the
    // sheet keeps around it (`sprite spacing` texels a side, before the
    // bitmap's own sizing): measured in game, the DMR scope's needle and
    // the crosshair dashes. A whole bitmap reaches its edges.
    let padding = match (sprite, manual) {
        (Some(_), None) => tag.root().read_int_any("sprite spacing").map_or(0.0, |spacing| spacing as f32) * 2.0,
        _ => 0.0,
    };
    let reach = RealVector2d::from_fn(|axis| (size[axis] - padding).max(0.0));
    Some(WidgetImage {
        bitmap,
        uv: [right - left, bottom - top, left, top],
        size,
        reach,
        meter_rounds: None,
    })
}
