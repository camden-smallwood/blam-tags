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
    use super::decode::{
        pack_a8, pack_a8r8g8b8, pack_a8y8, pack_ay8, pack_g8b8, pack_r8, pack_v8u8, pack_x8r8g8b8, pack_y8,
    };
    use BitmapFormat::*;
    Some(match format {
        A8 => pack_pixels(rgba, pack_a8),
        Y8 => pack_pixels(rgba, pack_y8),
        R8 => pack_pixels(rgba, pack_r8),
        Ay8 => pack_pixels(rgba, pack_ay8),
        A8y8 => pack_pixels(rgba, pack_a8y8),
        V8u8 => pack_pixels(rgba, pack_v8u8),
        G8b8 => pack_pixels(rgba, pack_g8b8),
        A8r8g8b8 => pack_pixels(rgba, pack_a8r8g8b8),
        X8r8g8b8 => pack_pixels(rgba, pack_x8r8g8b8),
        _ => return None,
    })
}

/// Pack every whole RGBA8 texel of `rgba` through `pack`, the inverse of the
/// format's texel decoder in [`super::decode`].
fn pack_pixels<const N: usize>(rgba: &[u8], pack: fn([u8; 4]) -> [u8; N]) -> Vec<u8> {
    rgba.as_chunks::<4>().0.iter().flat_map(|texel| pack(*texel)).collect()
}

/// The extent of one image's subresources: its base size, mip levels and
/// layers (cube faces or array slices), and the order they are stored in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceDims {
    pub width: u32,
    pub height: u32,
    pub levels: u32,
    pub layers: u32,
    pub order: super::SubresourceOrder,
}

impl SurfaceDims {
    /// `image`'s own extent, as its `bitmaps` element declares it.
    pub fn of(image: &super::BitmapImage<'_>) -> Self {
        Self {
            width: image.width(),
            height: image.height(),
            levels: image.mipmap_levels(),
            layers: image.layer_count(),
            order: image.subresource_order(),
        }
    }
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
pub fn transcode_levels(
    source: BitmapFormat,
    target: BitmapFormat,
    dims: SurfaceDims,
    data: &[u8],
    p8_palette: super::p8::P8Palette,
) -> Result<Vec<u8>, BitmapError> {
    let SurfaceDims { width, height, levels, layers, order } = dims;
    let mut out = Vec::with_capacity(data.len() * 2);
    let mut offset = 0usize;
    {
        for (_layer, level) in order.walk(layers, levels) {
            let level_width = super::format::mip_extent(width, level);
            let level_height = super::format::mip_extent(height, level);
            let size = source.level_bytes(level_width, level_height) as usize;
            let level = crate::io::slice::bytes(data, offset, size)?;
            let rgba = super::decode::decode_to_rgba8(source, level_width, level_height, level, p8_palette)?;
            offset += size;
            let packed = pack_from_rgba8(target, &rgba)
                .ok_or_else(|| BitmapError::FormatNotSupported(format!("{target:?}")))?;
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

    /// Every format this packs, packed from a 4×4 gradient and decoded again,
    /// gives back the gradient through the format's channel mask: the channels
    /// it stores come back as they went in, and the ones it does not are the
    /// decoder's documented constants. A packer that is not its decoder's
    /// inverse (a swapped channel, a missing bias) fails here even where
    /// `decode(pack(decode(bytes)))` cannot see it.
    #[test]
    fn decoding_a_packed_gradient_gives_back_its_masked_channels() {
        use BitmapFormat::*;
        let (width, height) = (4u32, 4u32);
        let gradient: Vec<u8> = (0..width * height)
            .flat_map(|i| {
                let i = i as u8;
                [i * 16, 255 - i * 16, i * 9 + 7, 255 - i * 5]
            })
            .collect();
        let luma = |[r, g, b, _]: [u8; 4]| ((r as u32 * 77 + g as u32 * 150 + b as u32 * 29) >> 8) as u8;
        let normal_z = |r: u8, g: u8| {
            decode_to_rgba8(V8u8, 1, 1, &[r.wrapping_sub(128), g.wrapping_sub(128)], P8Palette::Halo2).unwrap()[2]
        };
        type ChannelMask<'a> = &'a dyn Fn([u8; 4]) -> [u8; 4];
        let masks: [(BitmapFormat, ChannelMask); 9] = [
            (A8, &|[_, _, _, a]| [255, 255, 255, a]),
            (Y8, &|p| { let y = luma(p); [y, y, y, 255] }),
            (R8, &|[r, _, _, _]| [r, 0, 0, 255]),
            (Ay8, &|[_, _, _, a]| [a, a, a, a]),
            (A8y8, &|p| { let y = luma(p); [y, y, y, p[3]] }),
            (V8u8, &|[r, g, _, _]| [r, g, normal_z(r, g), 255]),
            (G8b8, &|[_, g, b, _]| [0, g, b, 255]),
            (A8r8g8b8, &|p| p),
            (X8r8g8b8, &|[r, g, b, _]| [r, g, b, 255]),
        ];
        for (format, mask) in masks {
            let packed = pack_from_rgba8(format, &gradient).unwrap_or_else(|| panic!("{format:?} packs"));
            assert_eq!(packed.len(), format.level_bytes(width, height) as usize, "{format:?}");
            let decoded = decode_to_rgba8(format, width, height, &packed, P8Palette::Halo2).unwrap();
            let expected: Vec<u8> = gradient.as_chunks::<4>().0.iter().flat_map(|p| mask(*p)).collect();
            assert_eq!(decoded, expected, "{format:?}");
        }
        // Every format with a packer is in the list above.
        let packable = crate::bitmap::decode::every_format()
            .into_iter()
            .filter(|format| pack_from_rgba8(*format, &gradient).is_some())
            .count();
        assert_eq!(packable, masks.len());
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
            SurfaceDims { width, height, levels, layers, order: SubresourceOrder::LevelMajor },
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
