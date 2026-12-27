//! One level of one bitmap image decoded to RGBA8 from its stored bytes, and
//! what fitting it into an edge takes. Needs no tag: a [`StoredLevel`] says all
//! that decoding asks about its bytes.

use super::decode::{checked_bytes, decode_buffer, decode_into, rgba_bytes};
use super::{BitmapError, BitmapFormat, P8Palette, PixelEncoding, PlateLayout, StoredLevel, color_plate_rgba};
use crate::io::slice;

/// One level to RGBA8 from its bytes, which are those of `level.at`.
///
/// Faces, layers and slices stand below each other in the picture, in stored
/// order: it is `level.width` wide and `level.height * level.layers *
/// level.depth` high, so the first `level.height` rows are the first of them.
pub fn decode_level(level: &StoredLevel, bytes: &[u8]) -> Result<ThumbnailImage, BitmapError> {
    let (width, height) = (level.width, level.height);
    let parts = checked_bytes(u64::from(level.layers.max(1)) * u64::from(level.depth.max(1)), isize::MAX as usize)?;
    let rgba = match &level.encoding {
        PixelEncoding::Plain => decode_parts(level.format, width, height, parts, bytes, level.palette)?,
        PixelEncoding::BigEndian(swap) => {
            let mut texels = bytes.to_vec();
            swap.apply(&mut texels);
            decode_parts(level.format, width, height, parts, &texels, level.palette)?
        }
        PixelEncoding::Tiled(tiling) => {
            let mut linear = Vec::new();
            for layer in 0..level.layers.max(1) {
                linear.extend_from_slice(&tiling.linear_layer(bytes, level.level, layer)?);
            }
            decode_parts(level.format, width, height, parts, &linear, level.palette)?
        }
        PixelEncoding::Plate { sheet, layout } => return match layout {
            PlateLayout::Rect(rect) => cut_from_plate(level.format, bytes, *sheet, *rect, level.level),
            PlateLayout::Sprites(page) => page.decode(bytes, *sheet, level.level),
        },
    };
    Ok(ThumbnailImage { rgba, width: width as usize, height: height as usize * parts })
}

/// Decode one already-linear face or layer into caller-owned RGBA8. The
/// caller selects the layer and, if needed, untiles it first. A volume's
/// depth slices are evenly spaced, with the last slice ending at the end of
/// `bytes`. Extra output bytes are untouched.
pub fn decode_linear_layer_into(
    format: BitmapFormat, [width, height, depth]: [u32; 3], bytes: &[u8], palette: P8Palette, out: &mut [u8],
) -> Result<(), BitmapError> {
    let parts = depth.max(1) as usize;
    let one = stored_part_bytes(format, [width, height], parts, bytes.len())?;
    let needed = rgba_bytes(width, height, parts)?;
    let available = out.len() as u64;
    let out = out.get_mut(..needed).ok_or(BitmapError::PixelSliceOutOfBounds { offset: 0, size: needed as u64, available })?;
    decode_parts_into(format, [width, height], parts, bytes, palette, one, out)
}

/// `parts` pictures of `width × height` in `bytes` decoded one behind the
/// other. They start at even distances: side by side, or in a mipped array as
/// far apart as a layer's whole chain is long, the last one ending where
/// `bytes` ends.
fn decode_parts(
    format: BitmapFormat,
    width: u32,
    height: u32,
    parts: usize,
    bytes: &[u8],
    palette: P8Palette,
) -> Result<Vec<u8>, BitmapError> {
    let size = [width, height];
    let one = stored_part_bytes(format, size, parts, bytes.len())?;
    let mut rgba = decode_buffer(rgba_bytes(width, height, parts)?)?;
    decode_parts_into(format, size, parts, bytes, palette, one, &mut rgba)?;
    Ok(rgba)
}

fn stored_part_bytes(format: BitmapFormat, [width, height]: [u32; 2], parts: usize, available: usize) -> Result<usize, BitmapError> {
    let packed = format.level_bytes(width, height);
    checked_bytes(packed.saturating_mul(parts.max(1) as u64), available)?;
    Ok(packed as usize)
}

fn decode_parts_into(
    format: BitmapFormat,
    [width, height]: [u32; 2],
    parts: usize,
    bytes: &[u8],
    palette: P8Palette,
    one: usize,
    rgba: &mut [u8],
) -> Result<(), BitmapError> {
    let distance = (bytes.len() - one).checked_div(parts.saturating_sub(1)).unwrap_or(0);
    let texels = (rgba.len() / parts).max(1);
    for (part, out) in rgba.chunks_exact_mut(texels).enumerate() {
        decode_into(format, width, height, slice::bytes(bytes, part * distance, one)?, out, palette)?;
    }
    Ok(())
}

/// Level `level` of a picture of Halo 2 that is made again from the tag's
/// color plate: `rect` is its x, y, width and height on the `sheet`, `blob` the
/// compressed plate. The bitmap step does this to 16-bit pictures at load
/// (MCC Sapien 0x61C770, 0x5F4630), so what is drawn never had their steps of
/// 16-bit color.
fn cut_from_plate(
    format: BitmapFormat,
    blob: &[u8],
    sheet: [u32; 2],
    rect: [u32; 4],
    level: u32,
) -> Result<ThumbnailImage, BitmapError> {
    let [x, y, cut_width, cut_height] = rect;
    if cut_width == 0 || cut_height == 0 {
        return Err(BitmapError::EmptySurface { width: cut_width, height: cut_height });
    }
    let [sheet_width, sheet_height] = sheet;
    if x.saturating_add(cut_width) > sheet_width || y.saturating_add(cut_height) > sheet_height {
        let bytes = |width: u32, height: u32| u64::from(width).saturating_mul(u64::from(height)).saturating_mul(4);
        return Err(BitmapError::PixelSliceOutOfBounds {
            offset: bytes(sheet_width, y).saturating_add(bytes(x, 1)),
            size: bytes(cut_width, cut_height),
            available: bytes(sheet_width, sheet_height),
        });
    }
    let plate = color_plate_rgba(blob, sheet_width, sheet_height)?;
    let (mut width, mut height) = (cut_width as usize, cut_height as usize);
    let mut rgba = Vec::with_capacity(width * height * 4);
    for row in y as usize..y as usize + height {
        let start = (row * sheet_width as usize + x as usize) * 4;
        rgba.extend_from_slice(slice::bytes(&plate, start, width * 4)?);
    }
    // The tools take this format for a picture without alpha, and it reads as
    // opaque whatever the plate holds there.
    if format == BitmapFormat::R5g6b5 {
        for [_, _, _, alpha] in rgba.as_chunks_mut::<4>().0 {
            *alpha = 255;
        }
    }
    for _ in 0..level {
        if width == 1 && height == 1 {
            break;
        }
        (rgba, width, height) = half_size(&rgba, width, height);
    }
    Ok(ThumbnailImage { rgba, width, height })
}

/// The next smaller level of `rgba`: each texel the rounded mean of four. A
/// side of one texel counts that texel twice.
fn half_size(rgba: &[u8], width: usize, height: usize) -> (Vec<u8>, usize, usize) {
    let texels = rgba.as_chunks::<4>().0;
    let texel = |x: usize, y: usize| {
        let (x, y) = (x.min(width.saturating_sub(1)), y.min(height.saturating_sub(1)));
        texels.get(y * width + x).copied().unwrap_or_default()
    };
    let (half_width, half_height) = ((width / 2).max(1), (height / 2).max(1));
    let mut out = Vec::with_capacity(half_width * half_height * 4);
    for y in (0..half_height).map(|y| y * 2) {
        for x in (0..half_width).map(|x| x * 2) {
            let mut sums = [0u32; 4];
            for four in [texel(x, y), texel(x + 1, y), texel(x, y + 1), texel(x + 1, y + 1)] {
                for (sum, value) in sums.iter_mut().zip(four) {
                    *sum += u32::from(value);
                }
            }
            out.extend(sums.map(|sum| ((sum + 2) / 4) as u8));
        }
    }
    (out, half_width, half_height)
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

/// A picture decoded to RGBA8: `width * height * 4` bytes.
#[derive(Debug, Clone)]
pub struct ThumbnailImage {
    pub rgba: Vec<u8>,
    pub width: usize,
    pub height: usize,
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

    /// Three layers of one byte each: side by side, and with two bytes of
    /// smaller levels behind each layer but the last.
    #[test]
    fn layers_decode_wherever_their_chains_put_them() {
        let expected = [1u8, 1, 1, 255, 2, 2, 2, 255, 3, 3, 3, 255];
        for bytes in [&[1u8, 2, 3][..], &[1, 9, 9, 2, 9, 9, 3]] {
            let rgba = decode_parts(BitmapFormat::Y8, 1, 1, 3, bytes, P8Palette::Halo2).unwrap();
            assert_eq!(rgba, expected);
        }
        assert!(decode_parts(BitmapFormat::Y8, 1, 1, 3, &[1, 2], P8Palette::Halo2).is_err());
    }

    #[test]
    fn linear_layer_decodes_volume_slices_with_the_selected_palette() {
        use super::super::decode::decode_to_rgba8;
        let indices = [10, 124];
        let mut answers = Vec::new();
        for palette in [P8Palette::Halo1, P8Palette::Halo2] {
            let mut out = [99; 12];
            decode_linear_layer_into(BitmapFormat::P8, [1, 1, 2], &indices, palette, &mut out).unwrap();
            for (texel, index) in out[..8].as_chunks::<4>().0.iter().zip(indices) {
                let single = decode_to_rgba8(BitmapFormat::P8, 1, 1, &[index], palette).unwrap();
                assert_eq!(texel, single.as_slice());
            }
            assert_eq!(&out[8..], &[99; 4]);
            answers.push(out);
        }
        assert_ne!(answers[0], answers[1]);
    }

    #[test]
    fn linear_layer_refuses_short_input_or_output_before_writing() {
        let mut out = [99; 8];
        for (bytes, capacity) in [(&[10][..], 8), (&[10, 20][..], 7)] {
            let result = decode_linear_layer_into(BitmapFormat::A8, [1, 1, 2], bytes, P8Palette::Halo2, &mut out[..capacity]);
            assert!(matches!(result, Err(BitmapError::PixelSliceOutOfBounds { .. })));
            assert_eq!(out, [99; 8]);
        }
        assert!(decode_linear_layer_into(BitmapFormat::Dxt5, [u32::MAX; 3], &[], P8Palette::Halo2, &mut out).is_err());
    }

    #[test]
    fn overflowing_surface_sizes_return_an_error() {
        for format in [BitmapFormat::Dxt5, BitmapFormat::Abgrfp32] {
            assert!(decode_parts(format, u32::MAX, u32::MAX, 6, &[], P8Palette::Halo2).is_err());
        }
    }

    /// A plate of 4x2 texels whose right half is the picture: level 0 is cut
    /// out of it, level 1 is the mean of its four texels.
    #[test]
    fn a_picture_from_the_plate_is_cut_out_and_averaged_down() {
        // Stored as blue, green, red, alpha.
        let texel = |red: u8| [0, 0, red, 0];
        let plate: Vec<u8> = [99, 99, 10, 20, 99, 99, 30, 41].into_iter().flat_map(texel).collect();
        let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut encoder, &plate).unwrap();
        let mut blob = (plate.len() as u32).to_be_bytes().to_vec();
        blob.extend_from_slice(&encoder.finish().unwrap());

        let cut = |format, rect, level| cut_from_plate(format, &blob, [4, 2], rect, level);
        let whole = cut(BitmapFormat::A8y8, [2, 0, 2, 2], 0).unwrap();
        assert_eq!((whole.width, whole.height), (2, 2));
        assert_eq!(whole.rgba, [10, 0, 0, 0, 20, 0, 0, 0, 30, 0, 0, 0, 41, 0, 0, 0]);
        let small = cut(BitmapFormat::R5g6b5, [2, 0, 2, 2], 1).unwrap();
        assert_eq!((small.width, small.height), (1, 1));
        assert_eq!(small.rgba, [25, 0, 0, 255]);
        assert!(cut(BitmapFormat::A8y8, [3, 0, 2, 2], 0).is_err());
    }
}
