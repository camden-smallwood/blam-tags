//! Texture uploads: BC1 to BC7 natively, odd BC sizes padded or decoded on
//! the CPU (finding 12), formats with no GPU twin decoded to RGBA8. Owned by
//! B-1.
//!
//! What goes up as stored, with no CPU decode:
//! - `dxt1`/`dxt3`/`dxt5`/`bc7` as BC1/BC2/BC3/BC7, sRGB views when asked;
//!   `dxn` as BC5 unorm and the PC's `dxn` (`DxnSnorm`) as BC5 snorm, as MCC
//!   uploads them (Ares `c_rasterizer::bitmap_format_to_hardware_format_pc_unchecked`,
//!   cited at `blam_tags::bitmap::decode::bc4_texels`). The hardware decode of
//!   BC1–BC5 differs from `bcdec_rs` by up to 2/255 (research 3 section 3d).
//! - `a8r8g8b8` as BGRA8; `abgrfp16`, `abgrfp32`, `a16b16g16r16`,
//!   `signedr16g16b16a16`, `r16g16` and `16f_red` as their DXGI twins.
//!
//! Everything else goes through `blam_tags`' decoder first: the
//! Halo-only block formats whose channels the decoder routes (`dxt5a_mono`
//! replicates, `ctx1` and `dxt5nm` rebuild Z, …), since wgpu has no view
//! swizzle to say that on the GPU; packed formats with no twin (`x8r8g8b8`,
//! `r5g6b5`, `a2r10g10b10`, …); and any BC texture whose base is not a
//! multiple of 4, which wgpu refuses at creation
//! (`wgpu-core-30.0.0/src/device/resource.rs:1436-1457`; padding works only
//! for an unmipped clamped texture). [`upload_raw`] takes a wgpu format
//! directly, for block formats the tags never name (BC4, BC6H).
//!
//! Storage order: arrays and 2D chains follow `order` through
//! `blam_tags::bitmap::subresource_offset`; a cube's faces are stored in the
//! game's slots (`+X +Y -X -Y +Z -Z`, `bitmap_cube_map_address`) and land in
//! wgpu's `+X -X +Y -Y +Z -Z` layers; a volume is level-major with
//! `max(depth >> level, 1)` slices a level (Ares
//! `bitmap_mipmap_calculate_pixel_count`).
//!
//! The renderer's half of a game bitmap's stored blocks: the texture made
//! from them, read again from the tags. The decode itself, the stored levels
//! and the blocks are the engine's (`blam_sim::bitmaps`).

use blam_tags::bitmap::format::mip_extent;
use blam_tags::bitmap::{BitmapFormat, P8Palette, SubresourceOrder};

use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_errors::UploadError;
use crate::rasterizer::rasterizer_errors::with_error_scope;

/// A texture and its default view.
pub struct GpuTexture {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub format: wgpu::TextureFormat,
    /// Width, height, and depth or layers.
    pub size: [u32; 3],
    pub mips: u32,
}

/// A texture's dimensionality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureKind {
    D2,
    /// Layers.
    D2Array(u32),
    Cube,
    /// Depth.
    D3(u32),
}

impl TextureKind {
    /// Layers (or depth slices of the base level).
    pub fn layers(self) -> u32 {
        match self {
            Self::D2 => 1,
            Self::D2Array(layers) => layers.max(1),
            Self::Cube => 6,
            Self::D3(depth) => depth.max(1),
        }
    }

    fn dimension(self) -> wgpu::TextureDimension {
        match self {
            Self::D3(_) => wgpu::TextureDimension::D3,
            _ => wgpu::TextureDimension::D2,
        }
    }

    fn view_dimension(self) -> wgpu::TextureViewDimension {
        match self {
            Self::D2 => wgpu::TextureViewDimension::D2,
            Self::D2Array(_) => wgpu::TextureViewDimension::D2Array,
            Self::Cube => wgpu::TextureViewDimension::Cube,
            Self::D3(_) => wgpu::TextureViewDimension::D3,
        }
    }
}

/// A bitmap image as stored, to upload.
pub struct TextureUpload<'a> {
    pub format: BitmapFormat,
    pub kind: TextureKind,
    pub width: u32,
    pub height: u32,
    pub mips: u32,
    pub srgb: bool,
    pub order: SubresourceOrder,
    pub bytes: &'a [u8],
}

/// Where DirectX face `f` (wgpu layer `f`) is stored in a cube's level:
/// the game keeps `+X +Y -X -Y +Z -Z` (`blam_tags::bitmap`'s
/// `CUBE_FACE_SLOTS`, after `bitmap_cube_map_address`).
const CUBE_FACE_SLOTS: [u32; 6] = [0, 2, 1, 3, 4, 5];

/// How a bitmap format reaches the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Plan {
    /// The stored bytes, as this wgpu format.
    Native(wgpu::TextureFormat),
    /// Decoded to RGBA8 on the CPU.
    Decode,
}

/// The wgpu format a bitmap format uploads as without decoding, if this
/// device has one for this kind and size.
fn plan(gpu: &Gpu, up: &TextureUpload<'_>) -> Result<Plan, UploadError> {
    use BitmapFormat::*;
    use wgpu::TextureFormat as F;
    let srgb = up.srgb;
    let pick = |linear: F, srgb_twin: F| if srgb { srgb_twin } else { linear };
    let native = match up.format {
        Dxt1 => Some(pick(F::Bc1RgbaUnorm, F::Bc1RgbaUnormSrgb)),
        Dxt3 => Some(pick(F::Bc2RgbaUnorm, F::Bc2RgbaUnormSrgb)),
        Dxt5 => Some(pick(F::Bc3RgbaUnorm, F::Bc3RgbaUnormSrgb)),
        Bc7 => Some(pick(F::Bc7RgbaUnorm, F::Bc7RgbaUnormSrgb)),
        Dxn => Some(F::Bc5RgUnorm),
        DxnSnorm => Some(F::Bc5RgSnorm),
        A8r8g8b8 => Some(pick(F::Bgra8Unorm, F::Bgra8UnormSrgb)),
        Abgrfp16 => Some(F::Rgba16Float),
        Abgrfp32 => Some(F::Rgba32Float),
        F16Red => Some(F::R16Float),
        A16b16g16r16 if gpu.has(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM) => Some(F::Rgba16Unorm),
        Signedr16g16b16a16 if gpu.has(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM) => Some(F::Rgba16Snorm),
        R16g16 if gpu.has(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM) => Some(F::Rg16Unorm),
        P8 | P8Bump => {
            return Err(UploadError::Unsupported(format!(
                "{:?} needs its game's palette: decode it with `decode_to_rgba8` first",
                up.format
            )));
        }
        SoftwareRgbfp32 | Depth24 | Unused2 | Unused3 | Unused4 | Unused7 | Unused8 | Unused9 => {
            return Err(UploadError::Unsupported(format!("{:?} has no decoder", up.format)));
        }
        _ => None,
    };
    let Some(native) = native else { return Ok(Plan::Decode) };
    if native.is_compressed() && !block_ok(gpu, native, up.kind, up.width, up.height) {
        return Ok(Plan::Decode);
    }
    Ok(Plan::Native(native))
}

/// Whether a block format can be made at this kind and base size.
fn block_ok(gpu: &Gpu, format: wgpu::TextureFormat, kind: TextureKind, width: u32, height: u32) -> bool {
    let (bw, bh) = format.block_dimensions();
    let feature = match (format, kind) {
        (_, TextureKind::D3(_)) => wgpu::Features::TEXTURE_COMPRESSION_BC_SLICED_3D | format.required_features(),
        _ => format.required_features(),
    };
    gpu.has(feature) && width.is_multiple_of(bw) && height.is_multiple_of(bh)
}

/// The most mip levels a texture of this size has.
fn max_mips(kind: TextureKind, width: u32, height: u32) -> u32 {
    let largest = match kind {
        TextureKind::D3(depth) => width.max(height).max(depth),
        _ => width.max(height),
    };
    32 - largest.max(1).leading_zeros()
}

/// Upload `up` as a texture.
pub fn upload_texture(gpu: &Gpu, up: &TextureUpload<'_>) -> Result<GpuTexture, UploadError> {
    check_size(gpu, up.kind, up.width, up.height)?;
    match plan(gpu, up)? {
        Plan::Native(format) => {
            let shape = Shape::new(up.kind, up.width, up.height, up.mips, up.order);
            upload_subresources(gpu, format, &shape, |level, width, height, slices, offset| {
                let size = up.format.level_bytes(width, height) as usize * slices as usize;
                slice(up.bytes, offset, size, level).map(<[u8]>::to_vec)
            }, |w, h| up.format.level_bytes(w, h))
        }
        Plan::Decode => {
            // The signed BC5 decodes biased by 128 (`decode_bc5`): back to
            // two's complement under an SNORM view, so a device without BC
            // reads the values BC5_SNORM would (H4-WARTHOG).
            // An unsigned BC5 view also has fixed blue and alpha (0, 1).
            // Keep just RG: the decoder reconstructs Z for viewing normals.
            let format = match up.format {
                BitmapFormat::DxnSnorm => wgpu::TextureFormat::Rgba8Snorm,
                BitmapFormat::Dxn => wgpu::TextureFormat::Rg8Unorm,
                _ if up.srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
                _ => wgpu::TextureFormat::Rgba8Unorm,
            };
            let shape = Shape::new(up.kind, up.width, up.height, up.mips, up.order);
            upload_subresources(gpu, format, &shape, |level, width, height, slices, offset| {
                let one = up.format.level_bytes(width, height) as usize;
                let bytes_per_pixel = if format == wgpu::TextureFormat::Rg8Unorm { 2 } else { 4 };
                let mut out = Vec::with_capacity(width as usize * height as usize * bytes_per_pixel * slices as usize);
                for slice_index in 0..slices as usize {
                    let input = slice(up.bytes, offset + slice_index * one, one, level)?;
                    let rgba = blam_tags::bitmap::decode::decode_to_rgba8(up.format, width, height, input, P8Palette::Halo2)
                        .map_err(|error| UploadError::Unsupported(format!("{:?}: {error}", up.format)))?;
                    match format {
                        wgpu::TextureFormat::Rgba8Snorm => out.extend(rgba.iter().map(|byte| byte.wrapping_sub(128))),
                        wgpu::TextureFormat::Rg8Unorm => out.extend(rgba.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1]])),
                        _ => out.extend_from_slice(&rgba),
                    }
                }
                Ok(out)
            }, |w, h| up.format.level_bytes(w, h))
        }
    }
}

/// Upload bytes already in `format`'s layout (block rows for a block format),
/// stored as [`upload_texture`] reads a bitmap: chains or levels by `order`,
/// a cube's faces in the game's slots, a volume level-major. For formats the
/// tags never name (BC4, BC6H) and for tests.
#[allow(clippy::too_many_arguments, reason = "the fields of a TextureUpload, with a wgpu format in place of a bitmap format")]
pub fn upload_raw(
    gpu: &Gpu,
    format: wgpu::TextureFormat,
    kind: TextureKind,
    width: u32,
    height: u32,
    mips: u32,
    order: SubresourceOrder,
    bytes: &[u8],
) -> Result<GpuTexture, UploadError> {
    check_size(gpu, kind, width, height)?;
    if format.is_compressed() && !block_ok(gpu, format, kind, width, height) {
        return Err(UploadError::Unsupported(format!(
            "{format:?} at {width}×{height} ({kind:?}) on this device"
        )));
    }
    let Some(level_bytes) = raw_level_bytes(format) else {
        return Err(UploadError::Unsupported(format!("{format:?} has no single texel size")));
    };
    let shape = Shape::new(kind, width, height, mips, order);
    upload_subresources(gpu, format, &shape, |level, w, h, slices, offset| {
        slice(bytes, offset, level_bytes(w, h) as usize * slices as usize, level).map(<[u8]>::to_vec)
    }, &level_bytes)
}

/// A level's byte count in a raw wgpu format.
fn raw_level_bytes(format: wgpu::TextureFormat) -> Option<impl Fn(u32, u32) -> u64> {
    let (bw, bh) = format.block_dimensions();
    let block = u64::from(format.block_copy_size(None)?);
    Some(move |w: u32, h: u32| u64::from(w.div_ceil(bw).max(1)) * u64::from(h.div_ceil(bh).max(1)) * block)
}

fn check_size(gpu: &Gpu, kind: TextureKind, width: u32, height: u32) -> Result<(), UploadError> {
    if width == 0 || height == 0 {
        return Err(UploadError::Size(format!("{width}×{height}")));
    }
    let (limit, layers_limit) = match kind {
        TextureKind::D3(_) => (gpu.limits.max_texture_dimension_3d, gpu.limits.max_texture_dimension_3d),
        _ => (gpu.limits.max_texture_dimension_2d, gpu.limits.max_texture_array_layers),
    };
    if width > limit || height > limit || kind.layers() > layers_limit {
        return Err(UploadError::Size(format!("{width}×{height}×{} over the device's {limit}", kind.layers())));
    }
    if kind == TextureKind::Cube && width != height {
        return Err(UploadError::Size(format!("a cube of {width}×{height}")));
    }
    Ok(())
}

/// `bytes[offset..offset + size]`, or a size error naming the level.
fn slice(bytes: &[u8], offset: usize, size: usize, level: u32) -> Result<&[u8], UploadError> {
    offset.checked_add(size).and_then(|end| bytes.get(offset..end)).ok_or_else(|| {
        UploadError::Size(format!("level {level} wants bytes {offset}..{} of {}", offset + size, bytes.len()))
    })
}

/// A texture's dimensions and storage order.
struct Shape {
    kind: TextureKind,
    width: u32,
    height: u32,
    /// Levels the storage holds (for offsets).
    stored_mips: u32,
    /// Levels made: no more than the size allows.
    mips: u32,
    order: SubresourceOrder,
}

impl Shape {
    fn new(kind: TextureKind, width: u32, height: u32, mips: u32, order: SubresourceOrder) -> Self {
        let stored_mips = mips.max(1);
        Self { kind, width, height, stored_mips, mips: stored_mips.min(max_mips(kind, width, height)), order }
    }
}

/// Make the texture and write every subresource. `read(level, width,
/// height, slices, offset)` returns the bytes of `slices` consecutive
/// subresources of `level` at storage `offset`, in the texture's format;
/// `level_bytes(width, height)` is one stored subresource's size.
fn upload_subresources(
    gpu: &Gpu,
    format: wgpu::TextureFormat,
    shape: &Shape,
    read: impl Fn(u32, u32, u32, u32, usize) -> Result<Vec<u8>, UploadError>,
    level_bytes: impl Fn(u32, u32) -> u64,
) -> Result<GpuTexture, UploadError> {
    let layers = shape.kind.layers();
    let made = with_error_scope(gpu, || {
        gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bitmap"),
            size: wgpu::Extent3d { width: shape.width, height: shape.height, depth_or_array_layers: layers },
            mip_level_count: shape.mips,
            sample_count: 1,
            dimension: shape.kind.dimension(),
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    });
    let texture = made.map_err(|error| UploadError::Device(error.to_string()))?;
    let (bw, bh) = format.block_dimensions();
    let block = format.block_copy_size(None).ok_or_else(|| UploadError::Unsupported(format!("{format:?}")))?;

    let written = with_error_scope(gpu, || -> Result<(), UploadError> {
        for level in 0..shape.mips {
            let (w, h) = (mip_extent(shape.width, level), mip_extent(shape.height, level));
            // A block format's small levels are written at their physical,
            // block-rounded size (research 3 section 3d).
            let (pw, ph) = (w.next_multiple_of(bw), h.next_multiple_of(bh));
            let bytes_per_row = pw / bw * block;
            let rows = ph / bh;
            let write = |data: &[u8], z: u32, depth: u32| {
                gpu.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture,
                        mip_level: level,
                        origin: wgpu::Origin3d { x: 0, y: 0, z },
                        aspect: wgpu::TextureAspect::All,
                    },
                    data,
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bytes_per_row), rows_per_image: Some(rows) },
                    wgpu::Extent3d { width: pw, height: ph, depth_or_array_layers: depth },
                );
            };
            match shape.kind {
                TextureKind::D3(depth) => {
                    let offset: u64 = (0..level)
                        .map(|at| {
                            level_bytes(mip_extent(shape.width, at), mip_extent(shape.height, at))
                                * u64::from(mip_extent(depth, at))
                        })
                        .sum();
                    let slices = mip_extent(depth, level);
                    let data = read(level, w, h, slices, offset as usize)?;
                    write(&data, 0, slices);
                }
                _ => {
                    for layer in 0..layers {
                        let slot = if shape.kind == TextureKind::Cube { CUBE_FACE_SLOTS[layer as usize] } else { layer };
                        let offset = stored_offset(shape, layers, slot, level, &level_bytes);
                        let data = read(level, w, h, 1, offset as usize)?;
                        write(&data, layer, 1);
                    }
                }
            }
        }
        Ok(())
    });
    written.map_err(|error| UploadError::Device(error.to_string()))??;

    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("bitmap"),
        dimension: Some(shape.kind.view_dimension()),
        ..Default::default()
    });
    Ok(GpuTexture { texture, view, format, size: [shape.width, shape.height, layers], mips: shape.mips })
}

/// Where `(slot, level)` starts in storage. For bitmap formats this is
/// `subresource_offset`; the same arithmetic over `level_bytes` serves raw
/// formats, so both agree by construction for the formats both know.
fn stored_offset(shape: &Shape, layers: u32, slot: u32, level: u32, level_bytes: &impl Fn(u32, u32) -> u64) -> u64 {
    let size = |at: u32| level_bytes(mip_extent(shape.width, at), mip_extent(shape.height, at));
    match shape.order {
        SubresourceOrder::LevelMajor => (0..level).map(|at| size(at) * u64::from(layers)).sum::<u64>() + u64::from(slot) * size(level),
        SubresourceOrder::ChainMajor => {
            let chain: u64 = (0..shape.stored_mips).map(size).sum();
            u64::from(slot) * chain + (0..level).map(size).sum::<u64>()
        }
    }
}

/// The engine's own offsets, to keep [`stored_offset`] honest in tests.
#[cfg(test)]
fn engine_offset(format: BitmapFormat, shape: &Shape, layers: u32, slot: u32, level: u32) -> u64 {
    blam_tags::bitmap::subresource_offset(format, shape.width, shape.height, shape.stored_mips, layers, shape.order, slot, level)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The toolkit's storage offsets equal the engine's for every order,
    /// slot and level, compressed and not, odd sizes included.
    #[test]
    fn stored_offsets_match_the_engines() {
        let mut compared = 0;
        for format in [BitmapFormat::Dxt1, BitmapFormat::Bc7, BitmapFormat::A8r8g8b8, BitmapFormat::Abgrfp16] {
            for (width, height) in [(64, 64), (20, 12), (1, 8)] {
                for order in [SubresourceOrder::ChainMajor, SubresourceOrder::LevelMajor] {
                    let shape = Shape::new(TextureKind::D2Array(3), width, height, 5, order);
                    for slot in 0..3 {
                        for level in 0..shape.mips {
                            let ours = stored_offset(&shape, 3, slot, level, &|w, h| format.level_bytes(w, h));
                            assert_eq!(ours, engine_offset(format, &shape, 3, slot, level), "{format:?} {width}×{height} {order:?} {slot} {level}");
                            compared += 1;
                        }
                    }
                }
            }
        }
        assert!(compared > 100);
    }

    /// Mip counts stop at 1×1, whatever the tag declares.
    #[test]
    fn mip_counts_stop_at_one_texel() {
        assert_eq!(max_mips(TextureKind::D2, 64, 16), 7);
        assert_eq!(max_mips(TextureKind::D2, 1, 1), 1);
        assert_eq!(max_mips(TextureKind::D3(128), 4, 4), 8);
        assert_eq!(Shape::new(TextureKind::D2, 4, 4, 40, SubresourceOrder::ChainMajor).mips, 3);
    }
}

// ---- from Baboon model_preview/materials/levels.rs ----

// Which mip levels a map goes up with: the levels its bitmap stores, cut
// at the first that cannot go up, or, for an image no bitmap stores, a
// chain built on the CPU.

use std::borrow::Cow;

use blam_sim::bitmaps::bitmap_images::Image;
use blam_sim::bitmaps::bitmap_stored::stored_levels;

/// The stored levels of `top` that can go up: those up to the first that is
/// cut short of its size or not of `top`'s shape. MIP-RULE: a level that
/// cannot go up ends the levels; a generated chain never stands in for a
/// game bitmap's.
pub fn whole_levels<'a>(top: &Image, levels: &'a [Image]) -> &'a [Image] {
    let same_shape = |level: &Image| {
        matches!(
            (top, level),
            (Image::Flat(_), Image::Flat(_)) | (Image::Cube { .. }, Image::Cube { .. }) | (Image::Volume { .. }, Image::Volume { .. })
        )
    };
    let whole = levels.iter().take_while(|level| level.whole() && same_shape(level)).count();
    &levels[..whole]
}

/// The levels past `image` that go up: `mips` (its loader's), else those its
/// bitmap decode registered ([`stored_levels`]), cut to [`whole_levels`];
/// `None` only for an image no game bitmap stores.
pub fn upload_levels<'a>(image: &Image, mips: Option<&'a [Image]>) -> Option<Cow<'a, [Image]>> {
    match mips {
        Some(mips) => Some(Cow::Borrowed(whole_levels(image, mips))),
        None => stored_levels(image).map(|levels| Cow::Owned(whole_levels(image, &levels).to_vec())),
    }
}

/// The level below `rgba` (`width` × `height` RGBA8): each texel the mean
/// of its 2×2 block, an odd edge's last texel repeated, a ½ rounded up —
/// `(sum + 2) / 4`, Halo 3's `next_level` for linear texels. The one rule
/// both Halo 2 paths build a chain by where a bitmap stores none.
pub fn mip_below(rgba: &[u8], width: usize, height: usize) -> (Vec<u8>, usize, usize) {
    let (w, h) = ((width / 2).max(1), (height / 2).max(1));
    let mut out = vec![0u8; w * h * 4];
    for y in 0..h {
        let ys = [(2 * y).min(height - 1), (2 * y + 1).min(height - 1)];
        for x in 0..w {
            let xs = [(2 * x).min(width - 1), (2 * x + 1).min(width - 1)];
            for channel in 0..4 {
                let sum: u32 = ys
                    .iter()
                    .flat_map(|&sy| xs.iter().map(move |&sx| u32::from(rgba[(sy * width + sx) * 4 + channel])))
                    .sum();
                out[(y * w + x) * 4 + channel] = ((sum + 2) / 4) as u8;
            }
        }
    }
    (out, w, h)
}

/// The levels past `image` to 1×1 by [`mip_below`], for an image no game
/// bitmap stores (MIP-RULE: a bitmap's own are always its stored levels);
/// `None` for a volume (or an image short of its size), which keeps its
/// upload's own chain.
#[cfg(any(test, feature = "test-support"))]
pub fn generated_mips(image: &Image) -> Option<Vec<Image>> {
    if !image.whole() {
        return None;
    }
    match image {
        Image::Flat(top) => {
            let mut levels = Vec::new();
            let (mut rgba, mut width, mut height) = (top.rgba.to_vec(), top.width, top.height);
            while width > 1 || height > 1 {
                (rgba, width, height) = mip_below(&rgba, width, height);
                levels.push(Image::Flat(blam_sim::bitmaps::bitmap_texels::TextureImage {
                    rgba: std::sync::Arc::new(rgba.clone().into()),
                    width,
                    height,
                    repeat_x: top.repeat_x,
                    repeat_y: top.repeat_y,
                    scale: top.scale,
                }));
            }
            Some(levels)
        }
        Image::Cube { size, faces } => {
            let mut levels = Vec::new();
            let (mut faces, mut size): ([Vec<u8>; 6], usize) = (faces.each_ref().map(|face| face.to_vec()), *size);
            while size > 1 {
                faces = faces.map(|face| mip_below(&face, size, size).0);
                size /= 2;
                levels.push(Image::cube_of(size, faces.clone()));
            }
            Some(levels)
        }
        Image::Volume { .. } => None,
    }
}

#[cfg(test)]
mod levels_tests {
    use super::*;

    fn flat_of(rgba: Vec<u8>, side: usize) -> Image {
        Image::Flat(blam_sim::bitmaps::bitmap_texels::TextureImage {
            rgba: std::sync::Arc::new(rgba.into()),
            width: side,
            height: side,
            repeat_x: true,
            repeat_y: false,
            scale: [2.0, 3.0],
        })
    }

    /// A ½ rounds up, an odd edge repeats its last texel; and the control:
    /// a sum that is no tie rounds to nearest (5/4 down, 7/4 up).
    #[test]
    fn a_level_below_rounds_halves_up() {
        // Channels: sums 6 (1.5), 10 (2.5), 5 (1.25), 7 (1.75).
        let level = [1, 2, 1, 1, 2, 3, 1, 2, 1, 2, 2, 2, 2, 3, 1, 2];
        assert_eq!(mip_below(&level, 2, 2), (vec![2, 3, 1, 2], 1, 1));
        // 3 × 1: the last column pairs with itself.
        let row = [0, 0, 0, 0, 4, 4, 4, 4, 9, 9, 9, 9];
        assert_eq!(mip_below(&row, 3, 1), (vec![2, 2, 2, 2], 1, 1));
    }

    /// A chain to 1×1, each level `mip_below` the one above, keeping the
    /// top's addressing; a cube's six faces each; a volume none (its upload
    /// keeps its own), nor an image short of its size.
    #[test]
    fn a_generated_chain_halves_to_one_texel() {
        let top: Vec<u8> = (0..4 * 4 * 4).map(|at| (at * 7 % 256) as u8).collect();
        let levels = generated_mips(&flat_of(top.clone(), 4)).unwrap();
        let sides: Vec<usize> = levels.iter().map(|level| match level {
            Image::Flat(flat) => {
                assert!(flat.repeat_x && !flat.repeat_y && flat.scale == [2.0, 3.0]);
                flat.width
            }
            _ => panic!("flat"),
        }).collect();
        assert_eq!(sides, [2, 1]);
        let Image::Flat(first) = &levels[0] else { unreachable!() };
        assert_eq!(*first.rgba, mip_below(&top, 4, 4).0);
        let cube = Image::cube_of(2, std::array::from_fn(|face| vec![face as u8 * 10; 16]));
        let levels = generated_mips(&cube).unwrap();
        assert_eq!(levels.len(), 1, "2 to 1: one level past the top");
        let Image::Cube { size, faces } = &levels[0] else { panic!("a cube level") };
        assert_eq!((*size, faces[3].as_slice()), (1, &vec![30u8; 4][..]));
        let volume = Image::volume_of(2, 2, 2, vec![0; 32]);
        assert!(generated_mips(&volume).is_none());
        assert!(generated_mips(&flat_of(vec![0; 4], 4)).is_none(), "short of its size");
    }

    /// MIP-RULE: a bitmap's levels go up to the first cut short or of
    /// another shape, never a generated chain for the rest; a decode's
    /// registered levels stand in for none given, and only an image no
    /// bitmap stores has none (the control).
    #[test]
    fn a_bitmaps_levels_stop_at_one_cut_short() {
        let top = flat_of(vec![1; 4 * 4 * 4], 4);
        let levels = [flat_of(vec![2; 16], 2), flat_of(vec![3; 2], 1), flat_of(vec![4; 4], 1)];
        assert_eq!(whole_levels(&top, &levels).len(), 1, "the second is cut short");
        let cube = Image::cube_of(1, std::array::from_fn(|_| vec![0; 4]));
        assert_eq!(whole_levels(&top, &[cube]).len(), 0, "a cube level past a flat");
        assert_eq!(upload_levels(&top, Some(&levels)).map(|levels| levels.len()), Some(1));
        assert!(upload_levels(&top, None).is_none(), "the control: no bitmap stores it");
        let Image::Flat(decoded) = flat_of(vec![5; 4 * 4 * 4], 4) else { unreachable!() };
        blam_sim::bitmaps::bitmap_stored::register_flat_levels(&decoded.rgba, std::sync::Arc::from(Vec::new()));
        assert_eq!(upload_levels(&Image::Flat(decoded), None).map(|levels| levels.len()), Some(0), "built without mips: one level");
    }
}

use blam_sim::bitmaps::bitmap_images::ImageTexels;

pub use blam_sim::bitmaps::bitmap_images::read_gen3_bitmap;
pub use blam_sim::bitmaps::bitmap_stored::{
    BLOCKS_OFF, BlocksView, StoredBlocks, forget_stored_blocks, register_flat_blocks, register_stored_blocks, stored_blocks,
    stored_blocks_generation, stored_blocks_of,
};

/// The texture [`StoredBlocks`] make, read again from the tags.
pub trait StoredBlocksTexture {
    /// The texture, read again from the tags.
    fn load(&self) -> Result<crate::cache::texture_cache::OwnedTexture, String>;
}

impl StoredBlocksTexture for StoredBlocks {
    fn load(&self) -> Result<crate::cache::texture_cache::OwnedTexture, String> {
        use crate::cache::texture_cache::OwnedTexture;
        use crate::rasterizer::rasterizer_textures::TextureKind;
        let tag = self.reread.load(&self.path, "bitmap", *b"bitm").map_err(|e| format!("{}: {e:#}", self.path))?;
        let bitmap = blam_tags::bitmap::Bitmap::new(&tag).map_err(|e| format!("{}: {e}", self.path))?;
        let image = bitmap.image(self.index).ok_or_else(|| format!("{}: no image {}", self.path, self.index))?;
        let bytes = image.pixel_bytes().map_err(|e| format!("{}: {e}", self.path))?;
        let kind = match (self.cube, self.depth, self.array) {
            (true, ..) => TextureKind::Cube,
            (false, Some(depth), _) => TextureKind::D3(depth),
            (false, None, Some(layers)) => TextureKind::D2Array(layers),
            (false, None, None) => TextureKind::D2,
        };
        match self.view {
            BlocksView::Native { srgb } => Ok(OwnedTexture::Bitmap {
                format: self.format,
                kind,
                width: self.width,
                height: self.height,
                mips: self.mips,
                srgb,
                order: self.order,
                bytes: bytes.to_vec(),
            }),
            BlocksView::Decoded(texels) => {
                // Storage slots in order (a cube's are the game's, as
                // `OwnedTexture::Raw` takes them), each its chain.
                let mut out = Vec::new();
                let unsign = |rgba: Vec<u8>, out: &mut Vec<u8>| match texels {
                    ImageTexels::Signed => out.extend(rgba.iter().map(|byte| byte.wrapping_sub(128))),
                    _ => out.extend_from_slice(&rgba),
                };
                if let Some(depth) = self.depth {
                    // A volume level-major, each level's slices together.
                    for level in 0..self.mips {
                        let (w, h) = ((self.width >> level).max(1), (self.height >> level).max(1));
                        for slice in 0..(depth >> level).max(1) {
                            let input = image.volume_level_bytes(level, slice).map_err(|e| format!("{}: {e}", self.path))?;
                            unsign(blam_tags::bitmap::decode::decode_to_rgba8(self.format, w, h, input, bitmap.p8_palette()).map_err(|e| format!("{}: {e}", self.path))?, &mut out);
                        }
                    }
                }
                let layers = if self.cube { 6 } else if self.depth.is_some() { 0 } else { self.array.unwrap_or(1) };
                for slot in 0..layers {
                    for level in 0..self.mips {
                        let (w, h) = ((self.width >> level).max(1), (self.height >> level).max(1));
                        let at = blam_tags::bitmap::subresource_offset(self.format, self.width, self.height, self.mips, layers, self.order, slot, level) as usize;
                        let size = self.format.level_bytes(w, h) as usize;
                        let input = bytes.get(at..at + size).ok_or_else(|| format!("{}: level {level} past the stored bytes", self.path))?;
                        let rgba = blam_tags::bitmap::decode::decode_to_rgba8(self.format, w, h, input, bitmap.p8_palette()).map_err(|e| format!("{}: {e}", self.path))?;
                        match texels {
                            ImageTexels::Signed => out.extend(rgba.iter().map(|byte| byte.wrapping_sub(128))),
                            _ => out.extend_from_slice(&rgba),
                        }
                    }
                }
                let format = match texels {
                    ImageTexels::Linear => wgpu::TextureFormat::Rgba8Unorm,
                    ImageTexels::Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
                    ImageTexels::Signed => wgpu::TextureFormat::Rgba8Snorm,
                };
                // A volume's levels one after another, as `ImageSource` puts
                // a decode's.
                Ok(OwnedTexture::Raw { format, kind, width: self.width, height: self.height, mips: self.mips, order: blam_tags::bitmap::SubresourceOrder::ChainMajor, bytes: out })
            }
        }
    }
}

/// Match the BSP reader's interpretation of a cube on the flat environment
/// sampler. Select storage slot zero **at every mip**. Clearing the cube flag
/// alone would pick the wrong offsets for level-major storage.
pub(crate) fn flat_cube_face(blocks: &StoredBlocks) -> Result<crate::cache::texture_cache::OwnedTexture, String> {
    use crate::cache::texture_cache::OwnedTexture;
    use blam_tags::bitmap::SubresourceOrder;
    let mut texture = blocks.load()?;
    match &mut texture {
        OwnedTexture::Bitmap { format, kind: kind @ TextureKind::Cube, width, height, mips, bytes, order, .. } => {
            let mut length = 0;
            for level in 0..*mips {
                let at = blam_tags::bitmap::subresource_offset(*format, *width, *height, *mips, 6, *order, 0, level) as usize;
                let size = format.level_bytes(blam_tags::bitmap::format::mip_extent(*width, level), blam_tags::bitmap::format::mip_extent(*height, level)) as usize;
                if at.checked_add(size).is_none_or(|end| end > bytes.len()) {
                    return Err(format!("{}: cube face 0 level {level} past the data", blocks.path));
                }
                bytes.copy_within(at..at + size, length);
                length += size;
            }
            bytes.truncate(length);
            *kind = TextureKind::D2;
            *order = SubresourceOrder::ChainMajor;
        }
        OwnedTexture::Raw { kind: kind @ TextureKind::Cube, bytes, order: SubresourceOrder::ChainMajor, .. } => {
            // The CPU decoder above emits six complete equal-length chains.
            bytes.truncate(bytes.len() / 6);
            *kind = TextureKind::D2;
        }
        _ => return Err(format!("{}: expected a stored cube", blocks.path)),
    }
    Ok(texture)
}

#[cfg(test)]
mod tests_halo3 {
    use super::*;
    use std::sync::Arc;
    use blam_tags::bitmap::SamplerKind;
    use blam_sim::tag_files::test_kits::kit_source;
    use blam_tags::game::GameId;

    /// With `BLAM_TEST_H3EK`: the elite's head diffuse, built with `max
    /// mipmap level` 1, stores no mips and reads back with none, so the
    /// game's one level is all the preview samples too (its eyes, which a
    /// generated chain blurred to their orange surround far off); the
    /// helmet's stores its eight.
    #[test]
    fn a_bitmap_built_without_mips_reads_back_with_none() {
        let Some(source) = kit_source(GameId::Halo3) else {
            return;
        };
        let reader = crate::host::loader_for(&crate::host::test_host(), &source, true);
        let stored = |path: &str| {
            let (_, _, mips) = read_gen3_bitmap(&reader, path, 0, SamplerKind::Texture2D).unwrap();
            mips.map(|mips| mips.len())
        };
        assert_eq!(stored("objects\\characters\\elite\\bitmaps\\newelitehead_diffuse"), Some(0));
        assert_eq!(stored("objects\\characters\\elite\\bitmaps\\elite_helmet_diffuse"), Some(8));
    }

    /// With `BLAM_TEST_H3EK`: two asks for one map, as a vehicle's headlight
    /// flares make, hand back the one decode, which uploads as one texture.
    #[test]
    fn a_bitmap_read_twice_in_one_load_is_the_same_image() {
        let Some(source) = kit_source(GameId::Halo3) else {
            return;
        };
        let reader = crate::host::loader_for(&crate::host::test_host(), &source, true);
        let path = "objects\\characters\\elite\\bitmaps\\newelitehead_diffuse";
        let first = read_gen3_bitmap(&reader, path, 0, SamplerKind::Texture2D);
        let second = read_gen3_bitmap(&reader, path, 0, SamplerKind::Texture2D);
        let (Some((first, ..)), Some((second, ..))) = (first, second) else {
            panic!("the elite's head diffuse reads");
        };
        assert!(Arc::ptr_eq(&first, &second));
    }
}
