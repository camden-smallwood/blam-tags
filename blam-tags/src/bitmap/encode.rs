//! Packing straight-RGBA8 back into an uncompressed bitmap format.
//!
//! The inverse of the uncompressed half of [`super::decode`], and only that
//! half: nothing here compresses. It exists because a build can store the same
//! image in a block format on one platform and an uncompressed one on the
//! other — Halo's `ctx1`, `dxn_mono_alpha` and the `dxt3a`/`dxt5a` family are
//! Xbox 360 formats that MCC's PC build ships decoded — so moving such a tag
//! means decode, then pack into whatever the destination declares.

use super::BitmapError;
use super::format::BitmapFormat;

/// Pack `rgba` (4 bytes per pixel, row-major) into `format`.
///
/// `None` for a format this cannot write, which is every block-compressed one
/// and anything with no fixed byte width. A caller that gets `None` has to keep
/// the pixels in the format they arrived in and say so.
pub fn pack_from_rgba8(format: BitmapFormat, rgba: &[u8]) -> Option<Vec<u8>> {
    use BitmapFormat::*;
    let pixels = rgba.len() / 4;
    let px = |i: usize| -> [u8; 4] {
        let o = i * 4;
        [rgba[o], rgba[o + 1], rgba[o + 2], rgba[o + 3]]
    };
    // Rec. 601 luma, for an RGB colour going into one luminance channel. The
    // weights sum to 256, so a decoded grey (`y, y, y`) packs back to `y`.
    let luma = |p: [u8; 4]| -> u8 {
        ((p[0] as u32 * 77 + p[1] as u32 * 150 + p[2] as u32 * 29) >> 8) as u8
    };
    let mut out = Vec::with_capacity(pixels * 4);
    match format {
        A8 => out.extend((0..pixels).map(|i| px(i)[3])),
        Y8 => out.extend((0..pixels).map(|i| luma(px(i)))),
        // The decoder puts the byte in red alone.
        R8 => out.extend((0..pixels).map(|i| px(i)[0])),
        // One channel read as both luminance and alpha; the decoder writes it
        // to all four, so any one of them recovers it.
        Ay8 => out.extend((0..pixels).map(|i| px(i)[3])),
        A8y8 => {
            for i in 0..pixels {
                let p = px(i);
                out.push(luma(p));
                out.push(p[3]);
            }
        }
        // A signed two-channel normal map, memory `[U, V]`. The decoder maps
        // -128..127 onto 0..255 and puts U in red, V in green, so this is the
        // same shift back in memory order.
        V8u8 => {
            for i in 0..pixels {
                let p = px(i);
                out.push(p[0].wrapping_sub(128));
                out.push(p[1].wrapping_sub(128));
            }
        }
        // Unsigned, memory `[B, G]`; the decoder copies both unbiased.
        G8b8 => {
            for i in 0..pixels {
                let p = px(i);
                out.push(p[2]);
                out.push(p[1]);
            }
        }
        A8r8g8b8 => {
            for i in 0..pixels {
                let p = px(i);
                out.extend_from_slice(&[p[2], p[1], p[0], p[3]]);
            }
        }
        X8r8g8b8 => {
            for i in 0..pixels {
                let p = px(i);
                out.extend_from_slice(&[p[2], p[1], p[0], 0xFF]);
            }
        }
        _ => return None,
    }
    Some(out)
}

/// Re-pack one whole mip chain from `source` format into `target`.
///
/// Levels are walked with the source's own sizes and written with the target's,
/// which is the whole point: the two formats disagree about how many bytes a
/// level takes, and the destination's `pixels size` is computed from its own.
///
/// The subresources are walked in `order`, the image's own
/// ([`super::BitmapImage::subresource_order`]): a cube is level-major, and
/// walking it chain-major cut its slices across faces, garbling everything
/// after face 0's base level.
#[allow(clippy::too_many_arguments)]
pub fn transcode_levels(
    source: BitmapFormat,
    target: BitmapFormat,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    order: super::SubresourceOrder,
    data: &[u8],
    p8_palette: super::p8::P8Palette,
) -> Result<Vec<u8>, BitmapError> {
    let mut out = Vec::with_capacity(data.len() * 2);
    let mut offset = 0usize;
    {
        for (_layer, level) in order.walk(layers, levels) {
            let level_width = super::format::mip_extent(width, level);
            let level_height = super::format::mip_extent(height, level);
            let size = source.level_bytes(level_width, level_height) as usize;
            let end = offset + size;
            if end > data.len() {
                return Err(BitmapError::PixelSliceOutOfBounds {
                    offset: offset as u64,
                    size: size as u64,
                    available: data.len() as u64,
                });
            }
            let rgba = super::decode::decode_to_rgba8(
                source,
                level_width,
                level_height,
                &data[offset..end],
                p8_palette,
            )?;
            offset = end;
            let packed = pack_from_rgba8(target, &rgba)
                .ok_or(BitmapError::FormatNotSupported(format!("{target:?}")))?;
            out.extend_from_slice(&packed);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitmap::decode::decode_to_rgba8;
    use crate::bitmap::p8::P8Palette;

    /// Every format this packs is the inverse of its decoder: stored bytes,
    /// decoded and packed again, come back unchanged. Bytes the decoder cannot
    /// carry are left out (X8R8G8B8's ignored fourth byte).
    #[test]
    fn packing_a_decoded_image_gives_back_its_bytes() {
        use BitmapFormat::*;
        let (width, height) = (4u32, 2u32);
        // A fixed, uneven pattern; every byte value distinct per position.
        let pattern = |len: usize| -> Vec<u8> {
            (0..len).map(|i| (i as u32).wrapping_mul(97).wrapping_add(13) as u8).collect()
        };
        for format in [A8, Y8, R8, Ay8, A8y8, V8u8, G8b8, A8r8g8b8, X8r8g8b8] {
            let mut stored = pattern(format.level_bytes(width, height) as usize);
            if format == X8r8g8b8 {
                stored.as_chunks_mut::<4>().0.iter_mut().for_each(|p| p[3] = 0xFF);
            }
            let rgba = decode_to_rgba8(format, width, height, &stored, P8Palette::Halo2).unwrap();
            let packed = pack_from_rgba8(format, &rgba).unwrap_or_else(|| panic!("{format:?} packs"));
            assert_eq!(packed, stored, "{format:?} did not round-trip");
        }
    }

    /// A cube is level-major, and its slices are cut that way: each face of
    /// each level transcodes from its own blocks. Walking it chain-major cut
    /// slices across faces, so every face after the first came out as some
    /// other face's (or level's) blocks.
    #[test]
    fn a_cube_transcodes_each_face_of_each_level_from_its_own_blocks() {
        use crate::bitmap::SubresourceOrder;
        let (width, height, levels, layers) = (8u32, 8u32, 2u32, 6u32);
        let mut data = Vec::new();
        let mut expected = Vec::new();
        for (layer, level) in SubresourceOrder::LevelMajor.walk(layers, levels) {
            let w = crate::bitmap::format::mip_extent(width, level);
            let h = crate::bitmap::format::mip_extent(height, level);
            let blocks = (w.div_ceil(4) * h.div_ceil(4)) as usize;
            // Every block of one subresource is one flat colour of its own.
            let color = (1 + layer * 8 + level) as u16 * 1000;
            let [lo, hi] = color.to_le_bytes();
            let mut slice = Vec::new();
            for _ in 0..blocks {
                slice.extend_from_slice(&[lo, hi, lo, hi, 0, 0, 0, 0]);
            }
            expected.extend(decode_to_rgba8(BitmapFormat::Dxt1, w, h, &slice, P8Palette::Halo2).unwrap());
            data.extend(slice);
        }
        let out = transcode_levels(
            BitmapFormat::Dxt1,
            BitmapFormat::A8r8g8b8,
            width,
            height,
            levels,
            layers,
            SubresourceOrder::LevelMajor,
            &data,
            P8Palette::Halo2,
        )
        .unwrap();
        let expected: Vec<u8> = {
            // `expected` is RGBA; the target stores its own byte order.
            let mut packed = Vec::new();
            let mut at = 0usize;
            for (_, level) in SubresourceOrder::LevelMajor.walk(layers, levels) {
                let w = crate::bitmap::format::mip_extent(width, level);
                let h = crate::bitmap::format::mip_extent(height, level);
                let n = (w * h * 4) as usize;
                packed.extend(pack_from_rgba8(BitmapFormat::A8r8g8b8, &expected[at..at + n]).unwrap());
                at += n;
            }
            packed
        };
        assert_eq!(out, expected);
    }

    #[test]
    fn subresource_offsets_follow_each_order() {
        use crate::bitmap::{SubresourceOrder, subresource_offset};
        let f = BitmapFormat::A8r8g8b8;
        // 4x4 then 2x2: 64 and 16 bytes a subresource.
        let at = |order, layer, level| subresource_offset(f, 4, 4, 2, 6, order, layer, level);
        assert_eq!(at(SubresourceOrder::LevelMajor, 1, 0), 64);
        assert_eq!(at(SubresourceOrder::LevelMajor, 0, 1), 6 * 64);
        assert_eq!(at(SubresourceOrder::LevelMajor, 2, 1), 6 * 64 + 2 * 16);
        assert_eq!(at(SubresourceOrder::ChainMajor, 1, 0), 80);
        assert_eq!(at(SubresourceOrder::ChainMajor, 2, 1), 2 * 80 + 64);
    }
}
