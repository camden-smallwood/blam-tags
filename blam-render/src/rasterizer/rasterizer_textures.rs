//! Textures on the GPU: the one table of what a stored bitmap format goes up
//! as, and the upload of a picture's levels.
//!
//! What goes up as stored, with no CPU decode (`upload_format`):
//! - `dxt1`/`dxt3`/`dxt5`/`bc7` as BC1/BC2/BC3/BC7, sRGB when the card reads
//!   them so; the PC's `dxn` (`DxnSnorm`) as signed BC5, as MCC uploads it
//!   (Ares `c_rasterizer::bitmap_format_to_hardware_format_pc_unchecked`).
//!   The hardware decode of BC1-BC5 differs from `bcdec_rs` by up to 2/255.
//! - `a8r8g8b8` as BGRA8; `abgrfp16`, `abgrfp32`, `a16b16g16r16`,
//!   `signedr16g16b16a16`, `r16g16`, `v16u16`, `v8u8`, `q8w8v8u8`, `r8` and
//!   `16f_red` as their DXGI twins.
//!
//! Everything else is decoded by `blam_tags` first: the Halo-only block
//! formats whose channels the decoder routes (`dxt5a_mono` replicates,
//! `ctx1` and `dxt5nm` rebuild Z), since wgpu has no view swizzle to say that
//! on the GPU, and packed formats with no twin (`x8r8g8b8`, `r5g6b5`,
//! `a2r10g10b10`).
//!
//! Which format a picture goes up as depends on the game and not on the
//! device, so its levels are read once and the same everywhere. A device that
//! can not make the format (no BC, no 16-bit norm, a base that is not a
//! multiple of 4, which wgpu refuses at creation) gets the levels decoded
//! here, just before the texture is made.

use blam_sim::bitmaps::bitmap_images::ImageTexels;
use blam_sim::bitmaps::bitmap_rules::BitmapRules;
use blam_tags::bitmap::decode::decode_to_rgba8;
use blam_tags::bitmap::format::mip_extent;
use blam_tags::bitmap::{BitmapError, BitmapFormat, P8Palette};

use crate::cache::texture_cache::{TextureBytes, TextureFault, TextureLevels, TextureShape};
use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_errors::{CreateError, create};

/// A texture and its default view.
#[derive(Clone, Debug)]
pub struct GpuTexture {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub format: wgpu::TextureFormat,
    /// Width, height, and depth or layers.
    pub size: [u32; 3],
    pub mips: u32,
}

/// How the pixels of a stored bitmap go up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UploadAs {
    /// The stored bytes, as this format.
    Stored(wgpu::TextureFormat),
    /// Decoded to RGBA8 and packed as this one ([`pack_rgba8`]).
    Decoded(wgpu::TextureFormat),
}

/// What a bitmap stored as `format` goes up as in a game with these rules,
/// where `texels` says what the card makes of a texel.
pub(crate) fn upload_format(format: BitmapFormat, texels: ImageTexels, rules: &BitmapRules) -> UploadAs {
    use BitmapFormat as B;
    use wgpu::TextureFormat as F;
    let pick = |linear: F, srgb: F| match texels {
        ImageTexels::Srgb => srgb,
        ImageTexels::Linear | ImageTexels::Signed => linear,
    };
    let signed = texels == ImageTexels::Signed;
    let stored = match rules.upload.format(format) {
        B::Dxt1 => pick(F::Bc1RgbaUnorm, F::Bc1RgbaUnormSrgb),
        B::Dxt3 => pick(F::Bc2RgbaUnorm, F::Bc2RgbaUnormSrgb),
        B::Dxt5 => pick(F::Bc3RgbaUnorm, F::Bc3RgbaUnormSrgb),
        B::Bc7 => pick(F::Bc7RgbaUnorm, F::Bc7RgbaUnormSrgb),
        B::DxnSnorm => F::Bc5RgSnorm,
        B::Dxn if signed => F::Bc5RgSnorm,
        B::Dxn => F::Bc5RgUnorm,
        B::A8r8g8b8 => pick(F::Bgra8Unorm, F::Bgra8UnormSrgb),
        B::Abgrfp16 => F::Rgba16Float,
        B::Abgrfp32 => F::Rgba32Float,
        B::F16Red => F::R16Float,
        B::A16b16g16r16 => F::Rgba16Unorm,
        B::Signedr16g16b16a16 => F::Rgba16Snorm,
        B::R16g16 => F::Rg16Unorm,
        B::R8 => F::R8Unorm,
        // (L, 0, 0, 1) in Halo 4 and Halo 2 Anniversary; the others write
        // them out over the channels before they make the texture.
        B::Y8 | B::Ay8 if rules.luminance_as_red => F::R8Unorm,
        // Red is the first byte of both in Halo 2 (0xF8E2F0: format 51).
        B::V8u8 | B::G8b8 if signed => F::Rg8Snorm,
        B::Q8w8v8u8 if signed => F::Rgba8Snorm,
        B::V16u16 if signed => F::Rg16Snorm,
        _ => return UploadAs::Decoded(rgba8_format(texels)),
    };
    UploadAs::Stored(stored)
}

/// The format of RGBA8 pixels whose texels mean `texels` to the card.
pub(crate) fn rgba8_format(texels: ImageTexels) -> wgpu::TextureFormat {
    match texels {
        ImageTexels::Linear => wgpu::TextureFormat::Rgba8Unorm,
        ImageTexels::Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
        ImageTexels::Signed => wgpu::TextureFormat::Rgba8Snorm,
    }
}

/// For a device that can not make `format` here: what the bytes are decoded
/// as, and what the result goes up as. The channels a format does not have
/// read 0, 0, 1 either way. `None`: every device makes it.
fn decoded_twin(format: wgpu::TextureFormat) -> Option<(BitmapFormat, wgpu::TextureFormat)> {
    use BitmapFormat as B;
    use wgpu::TextureFormat as F;
    Some(match format {
        F::Bc1RgbaUnorm => (B::Dxt1, F::Rgba8Unorm),
        F::Bc1RgbaUnormSrgb => (B::Dxt1, F::Rgba8UnormSrgb),
        F::Bc2RgbaUnorm => (B::Dxt3, F::Rgba8Unorm),
        F::Bc2RgbaUnormSrgb => (B::Dxt3, F::Rgba8UnormSrgb),
        F::Bc3RgbaUnorm => (B::Dxt5, F::Rgba8Unorm),
        F::Bc3RgbaUnormSrgb => (B::Dxt5, F::Rgba8UnormSrgb),
        F::Bc7RgbaUnorm => (B::Bc7, F::Rgba8Unorm),
        F::Bc7RgbaUnormSrgb => (B::Bc7, F::Rgba8UnormSrgb),
        F::Bc5RgUnorm => (B::Dxn, F::Rg8Unorm),
        F::Bc5RgSnorm => (B::DxnSnorm, F::Rg8Snorm),
        F::Rgba16Unorm => (B::A16b16g16r16, F::Rgba8Unorm),
        F::Rgba16Snorm => (B::Signedr16g16b16a16, F::Rgba8Snorm),
        F::Rg16Unorm => (B::R16g16, F::Rg8Unorm),
        F::Rg16Snorm => (B::V16u16, F::Rg8Snorm),
        _ => return None,
    })
}

/// Decoded RGBA8 in the bytes of `format`. The decoder gives signed formats
/// biased by 128: back to two's complement under a signed view.
pub(crate) fn pack_rgba8(mut rgba: Vec<u8>, format: wgpu::TextureFormat) -> Vec<u8> {
    match format {
        wgpu::TextureFormat::Rgba8Snorm => {
            for byte in &mut rgba {
                *byte = byte.wrapping_sub(128);
            }
        }
        wgpu::TextureFormat::Rg8Unorm | wgpu::TextureFormat::Rg8Snorm => {
            // Write behind the read cursor, reusing the decoder's allocation.
            let bias = if format == wgpu::TextureFormat::Rg8Snorm { 128 } else { 0 };
            let pixels = rgba.len() / 4;
            for i in 0..pixels {
                rgba[2 * i] = rgba[4 * i].wrapping_sub(bias);
                rgba[2 * i + 1] = rgba[4 * i + 1].wrapping_sub(bias);
            }
            rgba.truncate(pixels * 2);
        }
        _ => {}
    }
    rgba
}

/// The view a shape is bound through.
pub(crate) fn view_dimension(shape: TextureShape) -> wgpu::TextureViewDimension {
    match shape {
        TextureShape::D2 => wgpu::TextureViewDimension::D2,
        TextureShape::D2Array => wgpu::TextureViewDimension::D2Array,
        TextureShape::Cube => wgpu::TextureViewDimension::Cube,
        TextureShape::D3 => wgpu::TextureViewDimension::D3,
    }
}

/// Makes the texture of `levels` and fills it. Any thread: wgpu's error
/// scopes and its queue belong to none.
pub(crate) fn create_texture(gpu: &Gpu, levels: &TextureLevels) -> Result<GpuTexture, TextureFault> {
    check_size(gpu, levels)?;
    let twin;
    let levels = if usable(gpu, levels) {
        levels
    } else {
        twin = decoded(levels)?;
        &twin
    };
    let mips = levels.mips.clamp(1, max_mips(levels.shape, levels.width, levels.height, levels.layers));
    let copies = copies(levels, mips)?;
    // The texture first and alone: writing to one that found no memory is an
    // error of its own.
    let texture = create(gpu, || {
        gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bitmap"),
            size: wgpu::Extent3d { width: levels.width, height: levels.height, depth_or_array_layers: levels.layers },
            mip_level_count: mips,
            sample_count: 1,
            dimension: match levels.shape {
                TextureShape::D3 => wgpu::TextureDimension::D3,
                TextureShape::D2 | TextureShape::D2Array | TextureShape::Cube => wgpu::TextureDimension::D2,
            },
            format: levels.format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    })
    .map_err(fault)?;
    let view = create(gpu, || {
        for copy in &copies {
            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: copy.level,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: copy.layer },
                    aspect: wgpu::TextureAspect::All,
                },
                copy.bytes,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(copy.row), rows_per_image: Some(copy.rows) },
                copy.size,
            );
        }
        texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("bitmap"),
            dimension: Some(view_dimension(levels.shape)),
            ..Default::default()
        })
    })
    .map_err(fault)?;
    Ok(GpuTexture { texture, view, format: levels.format, size: [levels.width, levels.height, levels.layers], mips })
}

fn fault(error: CreateError) -> TextureFault {
    match error {
        CreateError::OutOfMemory => TextureFault::OutOfMemory,
        CreateError::Invalid(why) => TextureFault::Unreadable(why),
    }
}

pub(crate) fn decode_fault(error: BitmapError) -> TextureFault {
    match error {
        BitmapError::Io(ref io) if io.kind() == std::io::ErrorKind::OutOfMemory => TextureFault::OutOfMemory,
        other => TextureFault::Unreadable(other.to_string()),
    }
}

/// One subresource, or one level of a volume with all its slices.
struct LevelCopy<'a> {
    level: u32,
    layer: u32,
    bytes: &'a [u8],
    row: u32,
    rows: u32,
    size: wgpu::Extent3d,
}

/// Every copy of `levels`, each checked against its bytes.
fn copies(levels: &TextureLevels, mips: u32) -> Result<Vec<LevelCopy<'_>>, TextureFault> {
    let (bw, bh) = levels.format.block_dimensions();
    let block = levels
        .format
        .block_copy_size(None)
        .ok_or_else(|| TextureFault::Unreadable(format!("{:?} has no single texel size", levels.format)))?;
    let layers = if levels.shape == TextureShape::D3 { 1 } else { levels.layers };
    let mut copies = Vec::with_capacity((layers * mips) as usize);
    for layer in 0..layers {
        for level in 0..mips {
            // A block format's small levels are written at their physical,
            // block-rounded size.
            let width = mip_extent(levels.width, level).next_multiple_of(bw);
            let height = mip_extent(levels.height, level).next_multiple_of(bh);
            let depth = slices(levels, level);
            let (row, rows) = (width / bw * block, height / bh);
            let size = row as usize * rows as usize * depth as usize;
            copies.push(LevelCopy {
                level,
                layer,
                bytes: part(levels, layer, level, size)?,
                row,
                rows,
                size: wgpu::Extent3d { width, height, depth_or_array_layers: depth },
            });
        }
    }
    Ok(copies)
}

/// Slices that lie behind each other in one part of `level`.
fn slices(levels: &TextureLevels, level: u32) -> u32 {
    match levels.shape {
        TextureShape::D3 => mip_extent(levels.layers, level),
        TextureShape::D2 | TextureShape::D2Array | TextureShape::Cube => 1,
    }
}

/// The first `size` bytes of a subresource.
fn part(levels: &TextureLevels, layer: u32, level: u32, size: usize) -> Result<&[u8], TextureFault> {
    levels
        .parts
        .get((layer * levels.mips.max(1) + level) as usize)
        .and_then(|part| levels.bytes.get(part.clone()))
        .and_then(|bytes| bytes.get(..size))
        .ok_or_else(|| TextureFault::Unreadable(format!("layer {layer}, level {level} is shorter than its {size} bytes")))
}

/// Whether this device makes the format at this shape and size.
fn usable(gpu: &Gpu, levels: &TextureLevels) -> bool {
    let (bw, bh) = levels.format.block_dimensions();
    let mut needed = levels.format.required_features();
    if levels.format.is_compressed() && levels.shape == TextureShape::D3 {
        needed |= wgpu::Features::TEXTURE_COMPRESSION_BC_SLICED_3D;
    }
    gpu.has(needed) && levels.width.is_multiple_of(bw) && levels.height.is_multiple_of(bh)
}

/// `levels` in the format every device makes.
fn decoded(levels: &TextureLevels) -> Result<TextureLevels, TextureFault> {
    let Some((stored, format)) = decoded_twin(levels.format) else {
        return Err(TextureFault::Unreadable(format!(
            "this device makes no {:?} texture of {}×{}",
            levels.format, levels.width, levels.height
        )));
    };
    let layers = if levels.shape == TextureShape::D3 { 1 } else { levels.layers };
    let mut bytes = Vec::new();
    let mut parts = Vec::with_capacity(levels.parts.len());
    for layer in 0..layers {
        for level in 0..levels.mips.max(1) {
            let (width, height) = (mip_extent(levels.width, level), mip_extent(levels.height, level));
            let one = stored.level_bytes(width, height) as usize;
            let depth = slices(levels, level) as usize;
            let input = part(levels, layer, level, one * depth)?;
            let start = bytes.len();
            for slice in 0..depth {
                let rgba = decode_to_rgba8(stored, width, height, &input[slice * one..(slice + 1) * one], P8Palette::Halo2)
                    .map_err(decode_fault)?;
                let packed = pack_rgba8(rgba, format);
                if bytes.is_empty() {
                    bytes = packed;
                } else {
                    bytes.extend_from_slice(&packed);
                }
            }
            parts.push(start..bytes.len());
        }
    }
    Ok(TextureLevels {
        format,
        shape: levels.shape,
        width: levels.width,
        height: levels.height,
        layers: levels.layers,
        mips: levels.mips.max(1),
        bytes: TextureBytes::Owned(bytes),
        parts,
    })
}

/// The most mip levels a texture of this size has.
pub(crate) fn max_mips(shape: TextureShape, width: u32, height: u32, layers: u32) -> u32 {
    let largest = match shape {
        TextureShape::D3 => width.max(height).max(layers),
        TextureShape::D2 | TextureShape::D2Array | TextureShape::Cube => width.max(height),
    };
    32 - largest.max(1).leading_zeros()
}

fn check_size(gpu: &Gpu, levels: &TextureLevels) -> Result<(), TextureFault> {
    let TextureLevels { width, height, layers, .. } = *levels;
    let (side, most) = match levels.shape {
        TextureShape::D3 => (gpu.limits.max_texture_dimension_3d, gpu.limits.max_texture_dimension_3d),
        TextureShape::D2 | TextureShape::D2Array | TextureShape::Cube => {
            (gpu.limits.max_texture_dimension_2d, gpu.limits.max_texture_array_layers)
        }
    };
    let why = if width == 0 || height == 0 || layers == 0 {
        "is empty"
    } else if width > side || height > side || layers > most {
        "is larger than the device allows"
    } else if levels.shape == TextureShape::Cube && (width != height || layers != 6) {
        "is no cube"
    } else if levels.shape == TextureShape::D2 && layers != 1 {
        "is no flat picture"
    } else {
        return Ok(());
    };
    Err(TextureFault::Unreadable(format!("a picture of {width}×{height}×{layers} {why}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mip counts stop at one texel, whatever the tag declares.
    #[test]
    fn mip_counts_stop_at_one_texel() {
        assert_eq!(max_mips(TextureShape::D2, 64, 16, 1), 7);
        assert_eq!(max_mips(TextureShape::D2, 1, 1, 1), 1);
        assert_eq!(max_mips(TextureShape::D2Array, 4, 4, 64), 3);
        assert_eq!(max_mips(TextureShape::D3, 4, 4, 128), 8);
    }

    #[test]
    fn a_format_goes_up_as_its_game_uploads_it() {
        use BitmapFormat as B;
        use ImageTexels::{Linear, Signed, Srgb};
        use UploadAs::{Decoded, Stored};
        use wgpu::TextureFormat as F;
        let (halo3, reach, halo4) = (&BitmapRules::HALO3, &BitmapRules::REACH, &BitmapRules::HALO4);
        assert_eq!(upload_format(B::Dxt5, Srgb, halo3), Stored(F::Bc3RgbaUnormSrgb));
        assert_eq!(upload_format(B::DxnSnorm, Signed, halo3), Stored(F::Bc5RgSnorm));
        // Luminance and alpha in one block pair: BC5 from Reach on.
        assert_eq!(upload_format(B::DxnMonoAlpha, Linear, halo3), Decoded(F::Rgba8Unorm));
        assert_eq!(upload_format(B::DxnMonoAlpha, Linear, reach), Stored(F::Bc5RgUnorm));
        assert_eq!(upload_format(B::DxnMonoAlpha, Linear, halo4), Stored(F::Bc5RgUnorm));
        // The Xbox 360's `dxn` is signed in Halo 4, not in Reach.
        assert_eq!(upload_format(B::Dxn, Linear, reach), Stored(F::Bc5RgUnorm));
        assert_eq!(upload_format(B::Dxn, Signed, halo4), Stored(F::Bc5RgSnorm));
        // Luminance is red only in Halo 4.
        assert_eq!(upload_format(B::Y8, Linear, halo4), Stored(F::R8Unorm));
        assert_eq!(upload_format(B::Y8, Linear, halo3), Decoded(F::Rgba8Unorm));
        assert_eq!(upload_format(B::A8y8, Linear, halo4), Decoded(F::Rgba8Unorm));
        assert_eq!(upload_format(B::V8u8, Signed, halo3), Stored(F::Rg8Snorm));
        assert_eq!(upload_format(B::X8r8g8b8, Srgb, halo3), Decoded(F::Rgba8UnormSrgb));
    }

    #[test]
    fn compacting_two_channels_keeps_the_decoder_allocation() {
        let rgba = vec![0, 255, 2, 3, 128, 127, 8, 9, 255, 20, 7, 6];
        let ptr = rgba.as_ptr();
        let rg = pack_rgba8(rgba, wgpu::TextureFormat::Rg8Snorm);
        assert_eq!(rg.as_ptr(), ptr);
        assert_eq!(rg, [128, 127, 0, 255, 127, 148]);
    }

    #[test]
    fn a_signed_byte_loses_the_decoders_bias() {
        let rgba = vec![0u8, 128, 255, 1];
        assert_eq!(pack_rgba8(rgba.clone(), wgpu::TextureFormat::Rgba8Snorm), [128, 0, 127, 129]);
        assert_eq!(pack_rgba8(rgba.clone(), wgpu::TextureFormat::Rg8Snorm), [128, 0]);
        assert_eq!(pack_rgba8(rgba.clone(), wgpu::TextureFormat::Rg8Unorm), [0, 128]);
        assert_eq!(pack_rgba8(rgba.clone(), wgpu::TextureFormat::Rgba8Unorm), rgba);
    }

    fn levels(format: wgpu::TextureFormat, shape: TextureShape, [width, height, layers]: [u32; 3], parts: &[usize]) -> TextureLevels {
        let mut at = 0usize;
        let parts: Vec<_> = parts.iter().map(|len| { at += len; at - len..at }).collect();
        let mips = parts.len() as u32 / if shape == TextureShape::D3 { 1 } else { layers };
        TextureLevels { format, shape, width, height, layers, mips, bytes: TextureBytes::Owned(vec![7; at]), parts }
    }

    /// Small levels of a block format are written block-rounded, a volume's
    /// slices go in one copy, and a level cut short is refused by name.
    #[test]
    fn every_level_is_one_copy() {
        let dxt1 = levels(wgpu::TextureFormat::Bc1RgbaUnorm, TextureShape::D2, [8, 8, 1], &[32, 8, 8, 8]);
        let made = copies(&dxt1, 4).unwrap();
        assert_eq!(made.iter().map(|copy| (copy.size.width, copy.row, copy.rows)).collect::<Vec<_>>(), [(8, 16, 2), (4, 8, 1), (4, 8, 1), (4, 8, 1)]);
        let volume = levels(wgpu::TextureFormat::Rgba8Unorm, TextureShape::D3, [4, 4, 4], &[256, 32, 4]);
        let made = copies(&volume, 3).unwrap();
        assert_eq!(made.iter().map(|copy| copy.size.depth_or_array_layers).collect::<Vec<_>>(), [4, 2, 1]);
        let short = levels(wgpu::TextureFormat::Rgba8Unorm, TextureShape::D2, [4, 4, 1], &[64, 15]);
        assert!(matches!(copies(&short, 2), Err(TextureFault::Unreadable(why)) if why.contains("level 1")));
    }

    /// A device that can not make the format draws the same picture from
    /// decoded texels, volumes slice by slice.
    #[test]
    fn a_format_the_device_lacks_is_decoded() {
        let volume = levels(wgpu::TextureFormat::Bc1RgbaUnormSrgb, TextureShape::D3, [4, 4, 2], &[16, 8]);
        let out = decoded(&volume).unwrap();
        assert_eq!((out.format, out.layers, out.mips), (wgpu::TextureFormat::Rgba8UnormSrgb, 2, 2));
        assert_eq!(out.parts, [0..128, 128..144]);
        assert!(decoded(&levels(wgpu::TextureFormat::Rgba8Unorm, TextureShape::D2, [4, 4, 1], &[64])).is_err());
    }
}
