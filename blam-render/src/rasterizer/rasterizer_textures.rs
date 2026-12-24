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

use std::borrow::Cow;

use blam_sim::bitmaps::bitmap_images::ImageTexels;
use blam_sim::bitmaps::bitmap_rules::BitmapRules;
use blam_tags::bitmap::decode::decode_to_rgba8;
use blam_tags::bitmap::format::mip_extent;
use blam_tags::bitmap::{BitmapError, BitmapFormat, P8Palette};

use crate::cache::texture_cache::{TextureFault, TextureLevels, TextureShape};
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
    let mips = levels.mips.clamp(1, max_mips(levels.shape, levels.width, levels.height, levels.layers));
    let (format, copies) = if usable(gpu, levels) {
        (levels.format, copies(levels, mips)?)
    } else {
        decoded_copies(levels, mips)?
    };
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
            format,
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
                &copy.bytes,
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
    #[cfg(feature = "test-support")]
    {
        static TRACE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var_os("BLAM_TRACE_WAITING_IMAGES").is_some_and(|value| value == "1")
        });
        if *TRACE {
            let written: usize = copies.iter().map(|copy| copy.bytes.len()).sum();
            let parts = if levels.shape == TextureShape::D3 { mips } else { mips * levels.layers };
            println!("image_writes bytes={written} parts={parts} calls={}", copies.len());
        }
    }
    Ok(GpuTexture { texture, view, format, size: [levels.width, levels.height, levels.layers], mips })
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
    bytes: Cow<'a, [u8]>,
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
    for level in 0..mips {
        // A block format's small levels are written at their physical,
        // block-rounded size.
        let width = mip_extent(levels.width, level).next_multiple_of(bw);
        let height = mip_extent(levels.height, level).next_multiple_of(bh);
        let depth = slices(levels, level);
        let (row, rows) = (width / bw * block, height / bh);
        let size = row as usize * rows as usize * depth as usize;
        let mut layer = 0;
        while layer < layers {
            // Combine adjacent layers in GPU order, without gathering
            // bytes. Mip chains between layers, padding or permuted cube
            // faces break the run. A volume is already a single part.
            let start = part_range(levels, layer, level, size)?.start;
            let mut end = start + size;
            let mut next = layer + 1;
            while next < layers {
                let range = part_range(levels, next, level, size)?;
                if range.start != end {
                    break;
                }
                end = range.end;
                next += 1;
            }
            copies.push(LevelCopy {
                level,
                layer,
                bytes: Cow::Borrowed(&levels.bytes[start..end]),
                row,
                rows,
                size: wgpu::Extent3d { width, height, depth_or_array_layers: depth * (next - layer) },
            });
            layer = next;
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
    Ok(&levels.bytes[part_range(levels, layer, level, size)?])
}

fn part_range(levels: &TextureLevels, layer: u32, level: u32, size: usize) -> Result<std::ops::Range<usize>, TextureFault> {
    levels
        .parts
        .get((layer * levels.mips.max(1) + level) as usize)
        .filter(|part| part.end <= levels.bytes.len() && part.len() >= size && part.start <= part.end)
        .map(|part| part.start..part.start + size)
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

/// Decode only the copies the device will write. Keep each decoder allocation
/// as the copy's backing, rather than assembling a second mip chain.
fn decoded_copies(levels: &TextureLevels, mips: u32) -> Result<(wgpu::TextureFormat, Vec<LevelCopy<'static>>), TextureFault> {
    let Some((stored, format)) = decoded_twin(levels.format) else {
        return Err(TextureFault::Unreadable(format!(
            "this device makes no {:?} texture of {}×{}",
            levels.format, levels.width, levels.height
        )));
    };
    let layers = if levels.shape == TextureShape::D3 { 1 } else { levels.layers };
    let channels = format.block_copy_size(None).expect("decoded twins are uncompressed");
    let mut copies = Vec::with_capacity((layers * mips) as usize);
    for layer in 0..layers {
        for level in 0..mips {
            let (width, height) = (mip_extent(levels.width, level), mip_extent(levels.height, level));
            let one = stored.level_bytes(width, height) as usize;
            let depth = slices(levels, level);
            let input = part(levels, layer, level, one * depth as usize)?;
            let decode = |input: &[u8]| -> Result<Vec<u8>, TextureFault> {
                let rgba = decode_to_rgba8(stored, width, height, input, P8Palette::Halo2).map_err(decode_fault)?;
                Ok(pack_rgba8(rgba, format))
            };
            let row = width * channels;
            let bytes = if depth == 1 {
                decode(input)?
            } else {
                // A volume's slices go in one write.
                let mut bytes = Vec::new();
                let size = (row as usize).saturating_mul(height as usize).saturating_mul(depth as usize);
                bytes.try_reserve_exact(size).map_err(|_| TextureFault::OutOfMemory)?;
                for slice in input.chunks_exact(one) {
                    bytes.extend_from_slice(&decode(slice)?);
                }
                bytes
            };
            copies.push(LevelCopy {
                level,
                layer,
                bytes: Cow::Owned(bytes),
                row,
                rows: height,
                size: wgpu::Extent3d { width, height, depth_or_array_layers: depth },
            });
        }
    }
    Ok((format, copies))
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
    use crate::cache::texture_cache::TextureBytes;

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
        let (format, out) = decoded_copies(&volume, 2).unwrap();
        assert_eq!(format, wgpu::TextureFormat::Rgba8UnormSrgb);
        assert_eq!(out.iter().map(|copy| (copy.layer, copy.level, copy.size.depth_or_array_layers, copy.bytes.len())).collect::<Vec<_>>(),
            [(0, 0, 2, 128), (0, 1, 1, 16)]);
        assert!(decoded_copies(&levels(wgpu::TextureFormat::Rgba8Unorm, TextureShape::D2, [4, 4, 1], &[64]), 1).is_err());
    }

    #[test]
    fn adjacent_layers_share_a_write_but_not_across_padding_or_reordered_faces() {
        let mut array = levels(wgpu::TextureFormat::Bc3RgbaUnorm, TextureShape::D2Array, [4, 4, 3], &[16, 16, 16]);
        let runs = |image: &TextureLevels| copies(image, 1).unwrap().iter()
            .map(|copy| (copy.layer, copy.size.depth_or_array_layers, copy.bytes.len())).collect::<Vec<_>>();
        assert_eq!(runs(&array), [(0, 3, 48)]);
        array.parts.swap(1, 2);
        assert_eq!(runs(&array), [(0, 1, 16), (1, 1, 16), (2, 1, 16)]);
        array.bytes = TextureBytes::Owned(vec![0; 52]);
        array.parts = vec![0..20, 20..36, 36..52];
        assert_eq!(runs(&array), [(0, 1, 16), (1, 2, 32)]);
        array.parts[2] = 36..51;
        assert!(copies(&array, 1).is_err());
    }

    #[test]
    fn fallback_reads_every_array_layer_and_mip_from_its_own_range() {
        let mut array = levels(wgpu::TextureFormat::Rg16Snorm, TextureShape::D2Array, [2, 2, 3], &[16, 16, 16, 4, 4, 4]);
        // Storage is mip-major and the ranges used for upload are layer-major.
        array.parts = vec![0..16, 48..52, 16..32, 52..56, 32..48, 56..60];
        let mut input = vec![0; 60];
        for (index, part) in array.parts.iter().enumerate() {
            for word in input[part.clone()].as_chunks_mut::<4>().0 {
                word.copy_from_slice(&[0, index as u8, 0, 255 - index as u8]);
            }
        }
        array.bytes = TextureBytes::Owned(input);
        let borrowed = copies(&array, 2).unwrap();
        let (format, decoded) = decoded_copies(&array, 2).unwrap();
        assert_eq!(format, wgpu::TextureFormat::Rg8Snorm);
        assert_eq!(borrowed.len(), 2);
        for (index, copy) in decoded.iter().enumerate() {
            let level = (index % 2) as u32;
            let side = 2 - level;
            assert_eq!((copy.layer, copy.level, copy.row, copy.rows), ((index / 2) as u32, level, 2 * side, side));
            assert_eq!(&*copy.bytes, &[index as u8, 255 - index as u8].repeat((side * side) as usize));
            let original = &borrowed[level as usize];
            assert_eq!(original.size.depth_or_array_layers, 3);
            let at = index / 2 * (side * side * 4) as usize;
            assert_eq!(original.bytes[at..].as_ptr(), array.bytes[array.parts[index].clone()].as_ptr());
        }
        assert_eq!(decoded.len(), 6);
        assert_eq!(decoded_copies(&array, 1).unwrap().1.len(), 3);
    }

    /// Fetches every texel of a subresource: the instance index names the
    /// layer (high bits) and level (low four bits).
    const FETCH_WGSL: &str = r"
@group(0) @binding(0) var t: texture_2d_array<f32>;
struct Out { @builtin(position) position: vec4<f32>, @location(0) @interpolate(flat) at: u32 }
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) at: u32) -> Out {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return Out(vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0), at);
}
@fragment fn fs(o: Out) -> @location(0) vec4<f32> {
    return textureLoad(t, vec2<i32>(o.position.xy), i32(o.at >> 4u), i32(o.at & 15u));
}
";

    /// Every texel of every layer and level of `texture` (a 2D array),
    /// fetched into `Rgba32Float`: `[layer][level]`.
    fn fetch_all(gpu: &Gpu, texture: &GpuTexture) -> Vec<Vec<Vec<f32>>> {
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("fetch"), source: wgpu::ShaderSource::Wgsl(FETCH_WGSL.into()) });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fetch"),
            layout: None,
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba32Float, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let view = texture.texture.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fetch"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }],
        });
        let [width, height, layers] = texture.size;
        (0..layers)
            .map(|layer| {
                (0..texture.mips)
                    .map(|level| {
                        let target = device.create_texture(&wgpu::TextureDescriptor {
                            label: Some("fetched"),
                            size: wgpu::Extent3d { width: mip_extent(width, level), height: mip_extent(height, level), depth_or_array_layers: 1 },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: wgpu::TextureFormat::Rgba32Float,
                            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                            view_formats: &[],
                        });
                        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
                        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("fetch") });
                        {
                            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some("fetch"),
                                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                    view: &target_view,
                                    depth_slice: None,
                                    resolve_target: None,
                                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                                })],
                                depth_stencil_attachment: None,
                                timestamp_writes: None,
                                occlusion_query_set: None,
                                multiview_mask: None,
                            });
                            pass.set_pipeline(&pipeline);
                            pass.set_bind_group(0, &group, &[]);
                            let at = layer << 4 | level;
                            pass.draw(0..3, at..at + 1);
                        }
                        gpu.queue.submit([encoder.finish()]);
                        let bytes = crate::rasterizer::rasterizer_readback::read_back(gpu, &target, wgpu::TextureAspect::All, 0, 0).expect("the texels read back");
                        bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
                    })
                    .collect()
            })
            .collect()
    }

    /// What the GPU should fetch: the CPU decode as floats, except that BC5
    /// has no blue (the decoder rebuilds Z) and its signed form is -1..1
    /// (the decoder biases it to bytes).
    fn expected_texels(format: BitmapFormat, width: u32, height: u32, stored: &[u8]) -> Vec<f32> {
        let rgba = decode_to_rgba8(format, width, height, stored, P8Palette::Halo2).expect("a CPU decode");
        rgba.as_chunks::<4>().0.iter()
            .flat_map(|p| match format {
                BitmapFormat::Dxn => [f32::from(p[0]) / 255.0, f32::from(p[1]) / 255.0, 0.0, 1.0],
                BitmapFormat::DxnSnorm => {
                    let signed = |b: u8| ((i32::from(b) - 128) as f32 / 127.0).max(-1.0);
                    [signed(p[0]), signed(p[1]), 0.0, 1.0]
                }
                _ => [p[0], p[1], p[2], p[3]].map(|c| f32::from(c) / 255.0),
            })
            .collect()
    }

    /// `bytes` as `layers` stored chains of `stored`, each layer's levels
    /// together, made as `format`: the texture, and how many texels differ
    /// from the CPU decode of `reference` by more than `tol`.
    fn uploaded_differences(gpu: &Gpu, stored: BitmapFormat, format: wgpu::TextureFormat, [width, height, layers, mips]: [u32; 4], bytes: &[u8], reference: &[u8], tol: f32) -> (GpuTexture, usize) {
        let mut parts = Vec::new();
        let mut at = 0;
        for _ in 0..layers {
            for level in 0..mips {
                let one = stored.level_bytes(mip_extent(width, level), mip_extent(height, level)) as usize;
                parts.push(at..at + one);
                at += one;
            }
        }
        assert_eq!(at, bytes.len());
        let levels = TextureLevels { format, shape: TextureShape::D2Array, width, height, layers, mips, bytes: TextureBytes::Owned(bytes.to_vec()), parts: parts.clone() };
        let texture = create_texture(gpu, &levels).unwrap_or_else(|fault| panic!("{stored:?}: {fault:?}"));
        let mut differing = 0;
        for (layer, fetched) in fetch_all(gpu, &texture).into_iter().enumerate() {
            for (level, texels) in fetched.into_iter().enumerate() {
                let (w, h) = (mip_extent(width, level as u32), mip_extent(height, level as u32));
                let part = parts[layer * mips as usize + level].clone();
                let expected = expected_texels(stored, w, h, &reference[part]);
                differing += crate::harness::gates::compare_f32(&texels, &expected, 4, tol).differing;
            }
        }
        (texture, differing)
    }

    /// BC1/BC2/BC3/BC5 (both signs)/BC7 go up with no CPU decode where the
    /// device has BC, as 2D arrays of 3 layers × 7 levels, and the fetched
    /// texels equal the CPU decode within the hardware's interpolation; a
    /// base not a multiple of 4 is decoded on the CPU and matches exactly. A
    /// flipped payload byte is caught in every format.
    #[test]
    fn bc_uploads_match_the_cpu_decode() {
        let Some(gpu) = crate::harness::device::gpu_for("bc_uploads_match_the_cpu_decode") else { return };
        let mut seed = 0x5eed_u64;
        let mut bytes = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    (seed >> 33) as u8
                })
                .collect()
        };
        let native = gpu.has(wgpu::Features::TEXTURE_COMPRESSION_BC);
        let step = 2.0 / 255.0 + 1e-4;
        let cases: [(BitmapFormat, f32, wgpu::TextureFormat); 6] = [
            (BitmapFormat::Dxt1, step, wgpu::TextureFormat::Bc1RgbaUnorm),
            (BitmapFormat::Dxt3, step, wgpu::TextureFormat::Bc2RgbaUnorm),
            (BitmapFormat::Dxt5, step, wgpu::TextureFormat::Bc3RgbaUnorm),
            // Apple's BC5 interpolation weights are 6-bit (37/64 for the
            // spec's 4/7), so it differs from the CPU decode by up to 2.2
            // steps.
            (BitmapFormat::Dxn, 3.0 / 255.0 + 1e-4, wgpu::TextureFormat::Bc5RgUnorm),
            (BitmapFormat::DxnSnorm, 3.0 / 127.0 + 1e-4, wgpu::TextureFormat::Bc5RgSnorm),
            (BitmapFormat::Bc7, 1e-4, wgpu::TextureFormat::Bc7RgbaUnorm),
        ];
        for (stored, tol, format) in cases {
            let size = [64, 64, 3, 7];
            let mut payload = bytes(stored.surface_bytes(64, 64, 7) as usize * 3);
            if stored == BitmapFormat::Bc7 {
                // A BC7 block whose first byte is 0 names no mode, and
                // decoders differ on it. No encoder writes one.
                for block in payload.as_chunks_mut::<16>().0 {
                    block[0] |= u8::from(block[0] == 0);
                }
            }
            let (texture, differing) = uploaded_differences(gpu, stored, format, size, &payload, &payload, tol);
            assert_eq!(texture.format == format, native, "{stored:?} went up as {:?}", texture.format);
            assert_eq!(differing, 0, "{stored:?}");

            // The control: one payload byte flipped in layer 1's base.
            let mut flipped = payload.clone();
            flipped[stored.surface_bytes(64, 64, 7) as usize + 5] ^= 0xff;
            let (_, caught) = uploaded_differences(gpu, stored, format, size, &flipped, &payload, tol);
            assert!(caught > 0, "{stored:?}: a flipped byte went unseen");
        }

        // A BC base not a multiple of 4 is decoded on the CPU, exactly.
        let payload = bytes(BitmapFormat::Dxt1.surface_bytes(18, 10, 3) as usize);
        let (texture, differing) = uploaded_differences(gpu, BitmapFormat::Dxt1, wgpu::TextureFormat::Bc1RgbaUnorm, [18, 10, 1, 3], &payload, &payload, 1e-4);
        assert_eq!(texture.format, wgpu::TextureFormat::Rgba8Unorm);
        assert_eq!(differing, 0);
    }
}
