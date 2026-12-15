//! One level of one bitmap image decoded to RGBA8: as a tool's bitmap view
//! shows it, and as a thumbnail capped to an edge.

use crate::tag_files::single_tag_file::TagFile;

use super::decode::decode_to_rgba8;
use super::format::mip_extent;
use super::{Bitmap, BitmapFormat, P8Palette};

/// One level of one image, as compressed bytes plus what decoding them needs.
/// Owns its bytes, so it can go to another thread; the tag cannot.
pub struct BitmapLevel {
    format: BitmapFormat,
    width: u32,
    height: u32,
    bytes: Vec<u8>,
    palette: P8Palette,
    image_count: usize,
    mip_count: usize,
    format_name: String,
    type_name: String,
}

/// A level decoded to RGBA8, with what the tag says of its image.
#[derive(Debug, Clone)]
pub struct DecodedBitmapLevel {
    pub width: u32,
    pub height: u32,
    pub image_count: usize,
    /// Mipmap level count of the decoded image (≥ 1).
    pub mip_count: usize,
    pub format_name: String,
    pub type_name: String,
    pub rgba: Vec<u8>,
}

/// Read one mip of one image out of a bitmap tag. An image index past the
/// last takes the last, and a mip past the last the last.
pub fn extract_bitmap_level(tag: &TagFile, image_index: usize, mip_index: usize) -> anyhow::Result<BitmapLevel> {
    let bitmap = Bitmap::new(tag)?;
    if bitmap.is_empty() {
        anyhow::bail!("bitmap tag has no images");
    }
    let image_count = bitmap.len();
    let image_index = image_index.min(image_count - 1);
    let image = bitmap
        .image(image_index)
        .ok_or_else(|| anyhow::anyhow!("bitmap tag has no image {image_index}"))?;
    let format = image.format()?;
    let base_width = image.width();
    let base_height = image.height();

    if base_width == 0 || base_height == 0 {
        anyhow::bail!("bitmap image has empty dimensions");
    }
    let mip_count = (image.mipmap_levels() as usize).max(1);
    let mip = mip_index.min(mip_count - 1);

    // A cube map keeps each level's six faces together, level after level
    // (the engine's layout rule), so a level past the first is not where a
    // single chain would put it: take face 0 of that level from the engine.
    // A volume keeps every slice of a level before the next level, so its
    // levels past the first are not where a single chain would put them
    // either: take slice 0 of that level from the engine.
    if image.is_cube() || image.is_volume() {
        let level = mip as u32;
        let bytes = (if image.is_cube() {
            image.cube_face_level_bytes(level, 0)?
        } else {
            image.volume_level_bytes(level, 0)?
        })
        .to_vec();
        return Ok(BitmapLevel {
            format,
            width: mip_extent(base_width, level),
            height: mip_extent(base_height, level),
            bytes,
            palette: bitmap.p8_palette(),
            image_count,
            mip_count,
            format_name: image.format_name().unwrap_or_else(|| format!("{format:?}")),
            type_name: image.type_name().unwrap_or_else(|| "2D texture".to_owned()),
        });
    }
    // Any other image is one mip chain per layer, and its first layer's
    // chain starts at offset 0: walk it to this level, offset = the bytes of
    // the larger levels, dims halving each step (floored at 1).
    let mut offset = 0usize;
    let (mut width, mut height) = (base_width, base_height);
    for _ in 0..mip {
        offset += format.level_bytes(width, height) as usize;
        width = (width / 2).max(1);
        height = (height / 2).max(1);
    }
    let mip_len = format.level_bytes(width, height) as usize;

    let pixel_bytes = image.pixel_bytes()?;
    let Some(bytes) = pixel_bytes.get(offset..offset + mip_len) else {
        anyhow::bail!(
            "bitmap image mip {mip} needs {} bytes at offset {offset} but only {} were available",
            mip_len,
            pixel_bytes.len()
        );
    };
    Ok(BitmapLevel {
        format,
        width,
        height,
        bytes: bytes.to_vec(),
        palette: bitmap.p8_palette(),
        image_count,
        mip_count,
        format_name: image.format_name().unwrap_or_else(|| format!("{format:?}")),
        type_name: image.type_name().unwrap_or_else(|| "2D texture".to_owned()),
    })
}

/// Expand a level to RGBA. Needs no tag, so it can run on a worker.
pub fn decode_bitmap_level(level: BitmapLevel) -> anyhow::Result<DecodedBitmapLevel> {
    let rgba = decode_to_rgba8(level.format, level.width, level.height, &level.bytes, level.palette)?;
    Ok(DecodedBitmapLevel {
        width: level.width,
        height: level.height,
        image_count: level.image_count,
        mip_count: level.mip_count,
        format_name: level.format_name,
        type_name: level.type_name,
        rgba,
    })
}

/// Mip `mip_index` of image `image_index`, read and decoded
/// ([`extract_bitmap_level`], then [`decode_bitmap_level`]).
pub fn decoded_bitmap_level(tag: &TagFile, image_index: usize, mip_index: usize) -> anyhow::Result<DecodedBitmapLevel> {
    decode_bitmap_level(extract_bitmap_level(tag, image_index, mip_index)?)
}

/// `rgba` (`width × height`) scaled by nearest texel to fit within `max` on
/// its longer edge, aspect kept; as it is where it already fits. Empty for
/// malformed input.
pub fn downscale_rgba(rgba: &[u8], width: u32, height: u32, max: u32) -> (Vec<u8>, usize, usize) {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || rgba.len() < w * h * 4 {
        return (Vec::new(), 0, 0);
    }
    let scale = (max as f32 / w.max(h) as f32).min(1.0);
    let nw = ((w as f32 * scale).round() as usize).max(1);
    let nh = ((h as f32 * scale).round() as usize).max(1);
    let mut out = Vec::with_capacity(nw * nh * 4);
    for y in 0..nh {
        let sy = (y * h / nh).min(h - 1);
        for x in 0..nw {
            let sx = (x * w / nw).min(w - 1);
            let si = (sy * w + sx) * 4;
            out.extend_from_slice(rgba.get(si..si + 4).unwrap_or(&[0; 4]));
        }
    }
    (out, nw, nh)
}

/// The deepest mip level whose longest edge is still at least `max_edge`.
///
/// Never the last level for its own sake: going below the cell size trades a
/// blurry thumbnail for a decode that was already cheap.
pub fn smallest_mip_covering(width: u32, height: u32, mip_count: usize, max_edge: u32) -> usize {
    let mut level = 0;
    let (mut w, mut h) = (width, height);
    while level + 1 < mip_count {
        let (next_w, next_h) = ((w / 2).max(1), (h / 2).max(1));
        if next_w.max(next_h) < max_edge {
            break;
        }
        w = next_w;
        h = next_h;
        level += 1;
    }
    level
}

/// An image decoded within an edge ([`decode_thumbnail`]).
#[derive(Debug, Clone)]
pub struct ThumbnailImage {
    pub rgba: Vec<u8>,
    pub width: usize,
    pub height: usize,
}

/// Decode one bitmap down to something a `max_edge`-point cell can draw.
///
/// The mip chain does most of the work: a 2048×2048 BC7 decoded at level 0 to
/// fill a 96-point cell is sixteen megabytes of RGBA thrown away, and a kit has
/// thousands of these. Pick the smallest level that still covers the cell and
/// decode only that; [`downscale_rgba`] takes it the rest of the way, and
/// covers the bitmaps that ship no mips at all.
pub fn decode_thumbnail(tag: &TagFile, image_index: usize, max_edge: u32) -> anyhow::Result<ThumbnailImage> {
    let bitmap = Bitmap::new(tag)?;
    if bitmap.is_empty() {
        anyhow::bail!("bitmap tag has no images");
    }
    // Clamped rather than rejected: a shader may name an image index the
    // bitmap it points at no longer has, and one stale index should cost the
    // wrong image rather than the whole material.
    let image_index = image_index.min(bitmap.len() - 1);
    let image = bitmap
        .image(image_index)
        .ok_or_else(|| anyhow::anyhow!("bitmap tag has no image {image_index}"))?;
    let mip = smallest_mip_covering(image.width(), image.height(), (image.mipmap_levels() as usize).max(1), max_edge);
    let data = decoded_bitmap_level(tag, image_index, mip)?;
    let (width, height) = (data.width as usize, data.height as usize);
    let texels = width * height * 4;
    // A level that already fits is the thumbnail as decoded: the downscale
    // would copy it a texel at a time, which was most of resolving a model's
    // textures.
    let fits = width.max(height) <= max_edge as usize && width > 0 && height > 0;
    let (rgba, width, height) = if fits && data.rgba.len() >= texels {
        let mut rgba = data.rgba;
        rgba.truncate(texels);
        (rgba, width, height)
    } else {
        downscale_rgba(&data.rgba, data.width, data.height, max_edge)
    };
    if width == 0 || height == 0 {
        anyhow::bail!("bitmap image is empty at every mip level");
    }
    Ok(ThumbnailImage { rgba, width, height })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downscale_rgba_caps_dimensions_and_preserves_corners() {
        // 4×2 image, two colors per row; downscale to fit within 2px.
        let red = [255u8, 0, 0, 255];
        let blue = [0u8, 0, 255, 255];
        let mut rgba = Vec::new();
        for _ in 0..2 {
            for x in 0..4 {
                rgba.extend_from_slice(if x < 2 { &red } else { &blue });
            }
        }
        let (out, w, h) = downscale_rgba(&rgba, 4, 2, 2);
        assert_eq!((w, h), (2, 1), "scaled to fit within 2px, aspect kept");
        assert_eq!(out.len(), w * h * 4);
        // left sample is red, right sample is blue.
        assert_eq!(&out[0..4], &red);
        assert_eq!(&out[4..8], &blue);
        // malformed input yields an empty image.
        assert_eq!(downscale_rgba(&[], 4, 2, 2).1, 0);
    }

    #[test]
    fn smallest_mip_covering_stops_at_the_edge() {
        assert_eq!(smallest_mip_covering(2048, 2048, 12, 192), 3);
        assert_eq!(smallest_mip_covering(256, 256, 9, 256), 0);
        assert_eq!(smallest_mip_covering(1024, 128, 11, 256), 2);
        assert_eq!(smallest_mip_covering(2048, 2048, 1, 96), 0);
        assert_eq!(smallest_mip_covering(2048, 2048, 0, 96), 0);
        assert_eq!(smallest_mip_covering(32, 32, 6, 96), 0);
    }
}
