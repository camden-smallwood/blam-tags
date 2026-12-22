//! Xbox 360 (Xenos GPU) texture format handling.
//!
//! Reach's and Halo 4's X360 builds store bitmap pixels in two
//! GPU-friendly transforms relative to PC:
//!
//! 1. **2D-tiled layout.** Texture data is stored in a 32×32-tile
//!    swizzled order so the GPU can fetch any (x, y) with locality.
//!    See [`xg_address_2d_tiled_offset`] for the formula and
//!    [`detile_blocks`] for the bulk conversion to linear order.
//! 2. **Big-endian byte order.** Each word lands in memory with its
//!    bytes reversed relative to PC, at the width the format's Xenos
//!    endian field names: 16-bit for block and 16-bit formats
//!    ([`EndianSwap::In16`]), 32-bit for 32-bit texels
//!    ([`EndianSwap::In32`]), applied over the detiled buffer.
//!
//! Ported from TagTool's `XboxGraphics.XGAddress2DTiledOffset` and
//! `XGEndianSwapSurface` (Xbox-360 SDK reference implementations).

use crate::io::slice;
use crate::tag_files::tag_skim::TagDataAt;

/// Compute the BLOCK offset of `(x, y)` inside a tiled buffer.
/// `width_in_blocks` is the texture's per-row block count rounded
/// up to the nearest 32 (the tile width). `texel_pitch` is the byte
/// count of one block: 8 for BC1/BC4, 16 for BC2/BC3/BC5.
///
/// Returns the block index in the tiled source buffer. Multiply by
/// `texel_pitch` to get the byte offset.
pub fn xg_address_2d_tiled_offset(
    x: u32,
    y: u32,
    width_in_blocks: u32,
    texel_pitch: u32,
) -> u32 {
    let aligned_width = (width_in_blocks + 31) & !31;
    let log_bpp = xg_log2_le16(texel_pitch);

    let macro_part: u32 = ((x >> 5) + (y >> 5) * (aligned_width >> 5)) << (log_bpp + 7);
    let micro_part: u32 = ((x & 7) + ((y & 6) << 2)) << log_bpp;

    let offset = macro_part
        + ((micro_part & !15) << 1)
        + (micro_part & 15)
        + ((y & 8) << (3 + log_bpp))
        + ((y & 1) << 4);

    let tiled_byte_offset = ((offset & !511) << 3)
        + ((offset & 448) << 2)
        + (offset & 63)
        + ((y & 16) << 7)
        + (((((y & 8) >> 2) + (x >> 3)) & 3) << 6);

    tiled_byte_offset >> log_bpp
}

/// `log2` for inputs in `1..=16` — the texel pitch (bytes per
/// block) is always 1, 2, 4, 8, or 16 for the formats we handle.
fn xg_log2_le16(value: u32) -> u32 {
    debug_assert!(value > 0 && value <= 16, "xg_log2_le16: value out of range: {value}");
    value.trailing_zeros()
}

/// Convert a tiled compressed-block buffer into a linear one. Both
/// buffers hold `width_in_blocks * height_in_blocks` block records
/// of `texel_pitch` bytes each; the tiled buffer's bytes are laid
/// out in Xenos 32-block-tile swizzled order, the linear buffer in
/// plain row-major order.
///
/// The source buffer must be at least the size of one tile-aligned
/// surface — Xenos rounds each surface up to a 32×32-block multiple.
pub fn detile_blocks(
    tiled: &[u8],
    width_in_blocks: u32,
    height_in_blocks: u32,
    texel_pitch: u32,
) -> Vec<u8> {
    let pitch = texel_pitch as usize;
    let mut linear =
        vec![0u8; (width_in_blocks as usize) * (height_in_blocks as usize) * pitch];
    for y in 0..height_in_blocks {
        for x in 0..width_in_blocks {
            let src_block = xg_address_2d_tiled_offset(x, y, width_in_blocks, texel_pitch);
            let src_off = src_block as usize * pitch;
            let dst_off = ((y * width_in_blocks + x) as usize) * pitch;
            // A block past the end of a short tiled buffer stays zero.
            if let Ok(block) = slice::bytes(tiled, src_off, pitch)
                && let Some(destination) = linear.get_mut(dst_off..dst_off + pitch)
            {
                destination.copy_from_slice(block);
            }
        }
    }
    linear
}

//================================================================================
// Surface layout
//
// Ported from TagTool's `XboxBitmapUtils` and `Direct3D/Xbox360/D3D`, which are
// themselves a reading of the Xbox 360 SDK's `XGSetTextureHeader` family. The
// arithmetic is reproduced rather than re-derived: it decides where a mip level
// starts inside a resource, and being one 4KB page out gives a texture that
// decodes to noise rather than to an error.
//================================================================================

/// How the GPU swapped a surface's bytes on its way to memory.
///
/// The 360 stores a texture in the byte order its sampler wants, which is the
/// reverse of the PC's within each component. The unit is the *component*, not
/// the pixel: a DXT block is a run of 16-bit words however wide its pixels are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndianSwap {
    /// Single-byte components. Nothing to do.
    None,
    /// Swap each pair of bytes. 16-bit components, and every block format.
    In16,
    /// Reverse each group of four. 32-bit components.
    In32,
}

impl EndianSwap {
    /// Apply in place.
    pub fn apply(self, buffer: &mut [u8]) {
        match self {
            Self::None => {}
            Self::In16 => {
                for pair in buffer.as_chunks_mut::<2>().0.iter_mut() {
                    pair.swap(0, 1);
                }
            }
            Self::In32 => {
                for word in buffer.as_chunks_mut::<4>().0.iter_mut() {
                    word.reverse();
                }
            }
        }
    }
}

/// Round `value` up to a multiple of `multiple`, which must be a power of two.
///
/// TagTool's `NextMultipleOf`, kept in its bit form because the callers below
/// lean on it wrapping the same way.
#[inline]
pub fn next_multiple_of(value: u32, multiple: u32) -> u32 {
    debug_assert!(multiple.is_power_of_two(), "multiple must be a power of two");
    !(multiple - 1) & value.wrapping_add(multiple - 1)
}

/// TagTool's `Log2Ceiling`, which is really a bit length.
///
/// It shifts left until the sign bit lands and returns `32 - shifts`, so 4 gives
/// 3, not 2. Callers that want ceil(log2 x) for any `x` pass `x - 1`:
/// `bit_length(x - 1)` is the true ceiling of log2 for `x > 1`.
/// `round_up_to_power_of_two` passes `x` itself, because it returns powers of
/// two first and for every other `x` the bit length already is the ceiling.
/// Reproduced with the quirk intact, because the offset arithmetic is built on
/// it.
#[inline]
pub fn log2_ceiling(input: i32) -> u32 {
    if input < 0 {
        return 32;
    }
    32 - (input as u32).leading_zeros()
}

/// TagTool's `IsPowerOfTwo`, which answers `true` for zero.
///
/// Kept rather than corrected: it guards the "round a mip up to a power of two"
/// step, and a zero dimension there must not be rounded to one.
#[inline]
pub fn is_power_of_two(x: u32) -> bool {
    x & x.wrapping_sub(1) == 0
}

/// Which shape of texture a surface is, in the terms the alignment rules use.
///
/// The 360 packs a 1D texture, a 2D or array texture and a volume differently.
/// Numbered as TagTool's `GetXboxBitmapD3DTextureType` numbers them, because the
/// alignment code branches on the number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureType {
    /// 2D, and an array of 2D surfaces.
    Flat = 1,
    /// A volume texture.
    Volume = 2,
    /// Six faces.
    CubeMap = 3,
}

/// Round a surface up to the tile grid the GPU stores it on.
///
/// Returns the aligned dimensions of a `width` x `height` level of `def`. TagTool's
/// `AlignTextureDimensions`, minus the size it also returns and nothing here uses.
pub fn align_texture_dimensions(def: &SurfaceDef, width: u32, height: u32) -> (u32, u32, u32) {
    let SurfaceDef { depth, bits_per_pixel, block_width, block_height, texture_type, tiled, .. } = *def;
    let mut tile_width = 32;
    let tile_height = 32;
    let tile_depth = if texture_type == TextureType::Volume { 4 } else { 1 };

    // An untiled surface is packed to a 256-byte row instead, so a narrow
    // format aligns to more texels rather than fewer.
    if !tiled {
        let texel_pitch = (block_height * block_width * bits_per_pixel) >> 3;
        if texel_pitch > 0 && tile_width <= 0x100 / texel_pitch {
            tile_width = 0x100 / texel_pitch;
        }
    }

    (
        next_multiple_of(width, tile_width * block_width),
        next_multiple_of(height, tile_height * block_height),
        next_multiple_of(depth, tile_depth),
    )
}

/// Round a mip's aligned dimension up to a power of two.
///
/// Every level past the base is stored at a power-of-two size whatever the base
/// was, which is what makes a 640x480 texture's mip chain reachable at all.
#[inline]
fn round_up_to_power_of_two(value: u32) -> u32 {
    if is_power_of_two(value) {
        return value;
    }
    1u32 << log2_ceiling(value as i32)
}

/// One Xbox 360 surface, as the layout rules need to see it.
///
/// Everything here comes off the tag's own `xenon bitmaps[i]` element. The
/// resource header carries the same facts as a packed D3D format word, but a
/// hydrated resource does not yet resolve its own struct definition, so the
/// image block is the source that can be trusted.
#[derive(Debug, Clone, Copy)]
pub struct SurfaceDef {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub texture_type: TextureType,
    /// Bits per *pixel*, so 4 for DXT1 and 32 for a8r8g8b8.
    pub bits_per_pixel: u32,
    pub block_width: u32,
    pub block_height: u32,
    /// `xbox360 tiled texture`. A Reach build ships plenty of small textures
    /// stored linear, and un-tiling one of those scrambles it.
    pub tiled: bool,
    pub endian_swap: EndianSwap,
    /// Levels *beyond* the base, matching the tag's own `mipmap count`.
    pub mipmap_count: u32,
    /// The base level lives in the resource's secondary buffer rather than at
    /// the head of the primary one.
    pub high_res_in_secondary: bool,
}

impl SurfaceDef {
    /// Bytes for one block of this format.
    #[inline]
    fn texel_pitch(&self) -> u32 {
        self.block_width * self.block_height * self.bits_per_pixel / 8
    }

    /// How many surfaces are stacked under one image: faces, or array layers.
    pub fn layer_count(&self) -> u32 {
        match self.texture_type {
            TextureType::CubeMap => 6,
            TextureType::Volume => 1,
            TextureType::Flat => self.depth.max(1),
        }
    }

    /// How many layers one level's offset advances by.
    ///
    /// A cube map's six faces are stored as six, an array's layers round up to
    /// a multiple of four (TagTool's `arrayFactor = 2`), and a plain 2D
    /// texture is one.
    fn array_stride(&self) -> u32 {
        match self.texture_type {
            TextureType::CubeMap => 6,
            TextureType::Flat if self.depth > 1 => next_multiple_of(self.depth, 4),
            _ => 1,
        }
    }

    /// Total levels including the base.
    pub fn level_count(&self) -> u32 {
        self.mipmap_count + 1
    }

    /// Whether the small end of the chain is packed into one shared tile.
    fn is_packed(&self) -> bool {
        self.level_count() > 1
    }

    /// The level at which the chain becomes packed, i.e. the first whose
    /// smaller dimension is 16 texels or under.
    ///
    /// TagTool's `GetMipLevelRequiresOffset`. Zero means the base itself is
    /// already that small, and the whole chain shares one tile.
    fn packed_from_level(&self) -> u32 {
        let log_width = log2_ceiling(self.width as i32 - 1);
        let log_height = log2_ceiling(self.height as i32 - 1);
        log_width.min(log_height).saturating_sub(4)
    }

    /// The aligned, power-of-two-rounded size of one level, in texels.
    fn aligned_level(&self, level: u32) -> (u32, u32, u32) {
        let level_width = super::format::mip_extent(self.width, level);
        let level_height = super::format::mip_extent(self.height, level);
        let (mut aligned_width, mut aligned_height, aligned_depth) =
            align_texture_dimensions(self, level_width, level_height);
        if level > 0 {
            aligned_width = round_up_to_power_of_two(aligned_width);
            aligned_height = round_up_to_power_of_two(aligned_height);
        }
        (aligned_width, aligned_height, aligned_depth)
    }
}

/// What [`level_data`] and [`interleaved_level_data`] need to find and untile a
/// level of one image, so that no other image of the tag is converted for it.
#[derive(Clone, Debug)]
pub struct XenonTiling {
    pub surface: SurfaceDef,
    /// Two pictures in one buffer, in `interleaved texture index` order, and
    /// which of them this one is.
    pub pair: Option<([SurfaceDef; 2], usize)>,
    /// Where the largest level lies when it is not in the main buffer.
    pub secondary: Option<TagDataAt>,
}

impl XenonTiling {
    /// Level `level` as a PC tag stores it: linear, little-endian, its faces or
    /// layers one behind the other in the PC's order.
    ///
    /// `bytes` is the whole buffer that holds the level: the secondary one for
    /// the largest level where there is one, else the main one.
    pub fn linear_level(&self, bytes: &[u8], level: u32) -> Result<Vec<u8>, super::BitmapError> {
        let mut out = Vec::new();
        for layer in 0..self.surface.layer_count() {
            out.extend_from_slice(&self.linear_layer(bytes, level, layer)?);
        }
        Ok(out)
    }

    /// One face or layer of [`Self::linear_level`], counted in the PC's order.
    pub(super) fn linear_layer(&self, bytes: &[u8], level: u32, layer: u32) -> Result<Vec<u8>, super::BitmapError> {
        let layer = resource_layer(self.surface.texture_type, layer);
        let (primary, secondary): (&[u8], &[u8]) =
            if level == 0 && self.surface.high_res_in_secondary { (&[], bytes) } else { (bytes, &[]) };
        match &self.pair {
            Some(([first, second], current)) => {
                interleaved_level_data([first, second], *current, primary, secondary, level, layer)
            }
            None => level_data(&self.surface, primary, secondary, level, layer),
        }
    }
}

/// The layer of the resource that holds a PC tag's layer `layer`.
///
/// Xenos exchanges a cube's second and third face; the rest sit where they
/// are, and a surface that is no cube is untouched.
pub(super) fn resource_layer(texture_type: TextureType, layer: u32) -> u32 {
    match (texture_type, layer) {
        (TextureType::CubeMap, 1) => 2,
        (TextureType::CubeMap, 2) => 1,
        _ => layer,
    }
}

/// Where a level's bytes start inside the buffer that holds them.
///
/// TagTool's `GetXboxBitmapLevelOffset`, checked against the Xbox 360 XG
/// (`XGGetMipLevelOffset`, statically linked in `halo3_cache_debug.xex` at
/// 0x831ECF80, run in an emulator). The shape is a running sum over the levels
/// before this one: each level is one layer rounded up to a 4KB page, times
/// the layers a mip level stacks (six faces, or
/// an array's layers rounded up to four). The base level in a single buffer
/// stacks only the image's own layers (an array of three takes three pages,
/// not four). A flat array's layer is not also multiplied by its depth: that
/// counted the layers twice. Two details carry the weight:
///
/// - The sum stops as soon as a level's smaller side reaches 16 texels, because
///   from there down the chain shares one tile and is addressed by
///   [`mip_tail_offset`] instead.
/// - When the base level lives in the secondary buffer it contributes nothing to
///   an offset into the primary one, so it is skipped rather than added.
///
/// Sizes are summed in 64 bits and `None` comes back when the offset does not
/// fit a `u32`: a corrupt `mipmap count` or size must not wrap into some other
/// level's bytes.
pub fn level_offset(def: &SurfaceDef, array_index: u32, level: u32, has_high_res: bool) -> Option<u32> {
    // One layer of an aligned level, in bytes, and that rounded up to a page.
    let layer_bytes = |width: u32, height: u32| {
        u64::from(def.bits_per_pixel)
            .checked_mul(u64::from(width))?
            .checked_mul(u64::from(height))
            .map(|bits| bits >> 3)
    };
    let page = |bytes: u64| bytes.checked_next_multiple_of(0x1000);

    let packed = def.is_packed();
    if level == 0 && !(packed && (def.width <= 16 || def.height <= 16)) {
        // The base level of an unpacked image: nothing before it but whichever
        // layers of itself come first.
        let (aligned_width, aligned_height, _) = align_texture_dimensions(def, def.width, def.height);
        let offset = page(layer_bytes(aligned_width, aligned_height)?)?.checked_mul(u64::from(array_index))?;
        return u32::try_from(offset).ok();
    }

    let array_stride = u64::from(def.array_stride());
    let base_layers = u64::from(def.layer_count());
    let mut offset = 0u64;
    for i in 0..level {
        let level_width = super::format::mip_extent(def.width, i);
        let level_height = super::format::mip_extent(def.height, i);
        let (aligned_width, aligned_height, aligned_depth) = def.aligned_level(i);

        // The base sits in the other buffer, so it takes up none of this one.
        if has_high_res && i == 0 {
            continue;
        }
        // From here down the chain is one shared tile.
        if (level_width <= 16 || level_height <= 16) && packed {
            break;
        }
        let layer_size = layer_bytes(aligned_width, aligned_height)?;
        let level_size = if def.texture_type == TextureType::Volume {
            page(u64::from(aligned_depth).checked_mul(layer_size)?)?
        } else {
            page(layer_size)?
        };
        let layers = if i == 0 { base_layers } else { array_stride };
        offset = offset.checked_add(layers.checked_mul(level_size)?)?;
    }

    // The loop above covers every layer of every earlier level; this steps into
    // the right layer of *this* one.
    if array_index > 0 {
        let (aligned_width, aligned_height, _) = def.aligned_level(level);
        let size = page(layer_bytes(aligned_width, aligned_height)?)?;
        offset = offset.checked_add(u64::from(array_index).checked_mul(size)?)?;
    }
    u32::try_from(offset).ok()
}

/// Where a level of one texture of an interleaved pair starts inside the
/// buffer that holds it.
///
/// A port of TagTool's `GetXboxInterleavedBitmapOffset`
/// (`XboxBitmapUtils.cs:29-190`), its re-implementation of the XDK's
/// `XGSetTextureHeaderPair` (statically linked in `halo3_cache_debug.xex`,
/// core at 0x831E5E40; the game builds both headers of a pair with it in
/// `tag_d3d_texture_interleaved_fixup`, 0x82C9B5C0). The XG rule it follows:
/// the pair are square power-of-two 4x4-block textures of one bit depth,
/// one of them at most 128; the smaller texture `S` is tucked into the
/// larger `L`'s packed mip tail, half a tile (`tile = bytes per block *
/// 1024`) into the tile that holds `L`'s level of `S`'s size, so `L`'s data
/// is laid out as alone and `S`'s levels follow `L`'s from the level of its
/// own size down. Two textures of one size put the second a tile after the
/// first at the base level when they are over 64.
///
/// `pair` is the pair in `interleaved texture index` order and `current`
/// the index of the texture asked about; `has_high_res` says, as for
/// [`level_offset`], that the base level lives in the secondary buffer and
/// so takes up none of this one. `None` when an offset does not fit, or
/// for two textures of one size over 128, which XG refuses to pair and
/// TagTool leaves unported.
///
/// Not ported from XG: its fallback, when the packed layout would be larger
/// than the two laid side by side, to separate layouts (base at `base`,
/// the other's at `base` plus the first's size). TagTool has no such case.
pub fn interleaved_level_offset(
    pair: [&SurfaceDef; 2],
    current: usize,
    array_index: u32,
    level: u32,
    has_high_res: bool,
) -> Option<u32> {
    let [first, second] = pair;
    let (this, other) = if current & 1 == 0 { (first, second) } else { (second, first) };
    let high_res_in_secondary = this.high_res_in_secondary;
    let tile = u64::from(this.block_width * this.block_width * 32 * 32 * this.bits_per_pixel) >> 3;
    let array_stride = u64::from(this.array_stride());

    // The smaller texture (on a tie, the second) is the one offset.
    let offset_this = if this.width == other.width { current != 0 } else { this.width < other.width };
    let mut offset = 0u64;
    if offset_this && (this.width >> level) <= 64 {
        offset += tile / 2;
    }

    // The levels of the larger texture down to the one the smaller one's
    // level shares a tile with.
    let tail_from = |larger: &SurfaceDef, smaller: &SurfaceDef| -> Option<u64> {
        let mut extra = 0u64;
        if high_res_in_secondary && level == 0 {
            extra += array_stride * u64::from(other.width) * u64::from(other.width) * u64::from(this.bits_per_pixel) / 8;
        }
        let stop = if (this.width >> level) <= 64 {
            Some(if this.width > 16 { 64 } else { 16 })
        } else if (smaller.width >> level) <= 64 {
            Some(smaller.width >> level)
        } else {
            None
        };
        if let Some(stop) = stop {
            let mut target = 0u32;
            let mut width = larger.width;
            loop {
                target += 1;
                width = (width >> 1).max(1);
                if !(width > stop && target <= larger.mipmap_count) {
                    break;
                }
            }
            extra += u64::from(level_offset(larger, 0, target, larger.high_res_in_secondary)?);
        }
        Some(extra)
    };

    if first.width != second.width {
        if offset_this {
            let (larger, smaller) = if first.width > second.width { (first, second) } else { (second, first) };
            offset += tail_from(larger, smaller)?;
        } else {
            offset = 0;
        }
    } else {
        if first.width > 64 && level == 0 && offset_this {
            offset += array_stride * tile;
        }
        if first.width > 128 {
            return None;
        }
    }

    offset += u64::from(level_offset(this, array_index, level, has_high_res)?);
    u32::try_from(offset).ok()
}

/// Where a packed level sits inside the shared tail tile, in texels.
///
/// Once a level's smaller side is 16 texels or less the 360 stops giving it a
/// page of its own and tucks it into a corner of the last full tile. This is
/// TagTool's `GetMipTailLevelOffsetCoords` reduced to the 2D case. Volumes have
/// a 3D tail of their own; [`super::Bitmap`] refuses Xbox 360 volumes, so only
/// 2D surfaces and cube faces reach this.
pub fn mip_tail_offset(def: &SurfaceDef, level: u32) -> (u32, u32) {
    let packed_from = def.packed_from_level();
    if level < packed_from {
        return (0, 0);
    }
    let log_width = log2_ceiling(def.width as i32 - 1);
    let log_height = log2_ceiling(def.height as i32 - 1);
    let tail_width = 1u32 << log_width.saturating_sub(packed_from);
    let tail_height = 1u32 << log_height.saturating_sub(packed_from);
    let tail_level = level - packed_from;

    let tail_log_width = log2_ceiling(tail_width as i32 - 1);
    let tail_log_height = log2_ceiling(tail_height as i32 - 1);

    let (offset_x, offset_y) = if tail_level < 3 {
        // The first few sit beside the level above, on whichever axis is longer.
        if tail_log_height < tail_log_width {
            (0, 16 >> tail_level)
        } else {
            (16 >> tail_level, 0)
        }
    } else {
        // A corrupt `mipmap count` runs `tail_level` far past the 32-bit
        // shift width; those levels sit at the tile's corner, not a panic.
        let shift = |log: u32| (1u32 << log).checked_shr(tail_level - 2).unwrap_or(0);
        if tail_log_width > tail_log_height {
            (shift(tail_log_width), 0)
        } else {
            (0, shift(tail_log_height))
        }
    };

    // Reported in blocks, because everything downstream indexes in blocks.
    (offset_x / def.block_width, offset_y / def.block_height)
}

/// One level of one layer, in the shape a PC tag stores it.
///
/// TagTool's `GetXboxBitmapLevelData`, in order: pick the buffer, slice at the
/// level's offset, un-tile, crop out of the tail tile and off the alignment
/// padding, then swap the bytes.
///
/// `primary` and `secondary` are the resource's two buffers. A build truncates
/// a buffer it did not need all of, so a short slice is padded rather than
/// refused — the padding lands in alignment rows the crop then drops. A level
/// that starts past the end of its buffer is
/// [`super::BitmapError::X360LevelOutOfBounds`], naming the level, the layer,
/// the computed offset and size, and the buffer's length; one whose offset or
/// size overflows says so with an offset of `u64::MAX`.
pub fn level_data(
    def: &SurfaceDef,
    primary: &[u8],
    secondary: &[u8],
    level: u32,
    array_index: u32,
) -> Result<Vec<u8>, super::BitmapError> {
    level_data_from(def, primary, secondary, level, array_index, &|use_secondary| {
        if use_secondary {
            level_offset(def, array_index, level, false)
        } else {
            level_offset(def, array_index, level, def.high_res_in_secondary)
        }
    })
}

/// [`level_data`] for one texture of an interleaved pair, its offsets from
/// [`interleaved_level_offset`]. `pair` is in `interleaved texture index`
/// order and `current` is the texture read.
pub fn interleaved_level_data(
    pair: [&SurfaceDef; 2],
    current: usize,
    primary: &[u8],
    secondary: &[u8],
    level: u32,
    array_index: u32,
) -> Result<Vec<u8>, super::BitmapError> {
    let [first, second] = pair;
    let def = if current & 1 == 0 { first } else { second };
    level_data_from(def, primary, secondary, level, array_index, &|use_secondary| {
        // As TagTool's `GetXboxBitmapLevelData`: the base level read from
        // the secondary buffer takes no high-res skip.
        interleaved_level_offset(pair, current, array_index, level, !use_secondary && def.high_res_in_secondary)
    })
}

/// [`level_data`] with the level's offset into its buffer from `offset_in`,
/// given whether that buffer is the secondary one.
fn level_data_from(
    def: &SurfaceDef,
    primary: &[u8],
    secondary: &[u8],
    level: u32,
    array_index: u32,
    offset_in: &dyn Fn(bool) -> Option<u32>,
) -> Result<Vec<u8>, super::BitmapError> {
    let use_secondary = level == 0 && def.high_res_in_secondary;
    let buffer_len = (if use_secondary { secondary.len() } else { primary.len() }) as u64;
    let out_of_bounds = |offset: u64, size: u64| super::BitmapError::X360LevelOutOfBounds {
        level,
        layer: array_index,
        offset,
        size,
        available: buffer_len,
    };
    let overflow = || out_of_bounds(u64::MAX, 0);

    let (aligned_width, aligned_height, _) = def.aligned_level(level);
    let (point_x, point_y) = if def.level_count() > 1 {
        mip_tail_offset(def, level)
    } else {
        (0, 0)
    };

    // A packed level whose corner falls outside the first tile needs the tiles
    // it spills into read as well.
    let mut aligned_width = aligned_width;
    let mut aligned_height = aligned_height;
    if point_x >= 32 {
        aligned_width = aligned_width.checked_mul(1 + point_x / 32).ok_or_else(overflow)?;
    }
    if point_y >= 32 {
        aligned_height = aligned_height.checked_mul(1 + point_y / 32).ok_or_else(overflow)?;
    }

    let texel_pitch = def.texel_pitch();
    // Each packed level is page-aligned, which is what lets the un-tiler read a
    // whole number of tiles. Sized in 64 bits so a corrupt size is refused
    // rather than wrapped.
    let size = u64::from(aligned_width)
        .checked_mul(u64::from(aligned_height))
        .and_then(|texels| texels.checked_mul(u64::from(def.bits_per_pixel)))
        .map(|bits| bits / 8)
        .and_then(|bytes| bytes.checked_next_multiple_of(0x1000))
        .ok_or_else(overflow)?;
    let size_u64 = size;
    let size = usize::try_from(size).map_err(|_| overflow())?;

    let (buffer, offset) = if use_secondary {
        (secondary, offset_in(true))
    } else {
        (primary, offset_in(false))
    };
    let offset = offset.ok_or_else(overflow)? as usize;
    let Some(rest) = buffer.get(offset..).filter(|rest| !rest.is_empty()) else {
        return Err(out_of_bounds(offset as u64, size_u64));
    };

    // A level the buffer ends inside reads its missing tail as zero.
    let mut data = rest.get(..size).unwrap_or(rest).to_vec();
    data.resize(size, 0);

    if def.tiled {
        let block_columns = aligned_width / def.block_width;
        let block_rows = aligned_height / def.block_height;
        data = detile_blocks(&data, block_columns, block_rows, texel_pitch);
    }

    // Crop to the level's own block grid, out of whatever tile it shares.
    let level_width = super::format::mip_extent(def.width, level);
    let level_height = super::format::mip_extent(def.height, level);
    let level_width = next_multiple_of_any(level_width, def.block_width);
    let level_height = next_multiple_of_any(level_height, def.block_height);
    let out_columns = level_width / def.block_width;
    let out_rows = level_height / def.block_height;
    let slice_columns = aligned_width / def.block_width;

    let mut out = vec![0u8; (out_columns * out_rows * texel_pitch) as usize];
    if point_x == 0 && point_y == 0 && out.len() == data.len() {
        out.copy_from_slice(&data);
    } else {
        for row in 0..out_rows {
            for column in 0..out_columns {
                let pitch = texel_pitch as usize;
                let from = (((row + point_y) as usize * slice_columns as usize)
                    + (column + point_x) as usize)
                    * pitch;
                let to = ((row * out_columns) + column) as usize * pitch;
                // A texel past the end of the level's tiles stays zero.
                if let Ok(texel) = slice::bytes(&data, from, pitch)
                    && let Some(destination) = out.get_mut(to..to + pitch)
                {
                    destination.copy_from_slice(texel);
                }
            }
        }
    }

    def.endian_swap.apply(&mut out);
    Ok(out)
}

/// Round up to a multiple that is not necessarily a power of two.
///
/// Block dimensions are 1 or 4 in practice, but the crop above must not depend
/// on that.
#[inline]
fn next_multiple_of_any(value: u32, multiple: u32) -> u32 {
    if multiple == 0 || value.is_multiple_of(multiple) {
        value
    } else {
        value + multiple - value % multiple
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dxt1(width: u32, height: u32, mipmap_count: u32) -> SurfaceDef {
        SurfaceDef {
            width,
            height,
            depth: 1,
            texture_type: TextureType::Flat,
            bits_per_pixel: 4,
            block_width: 4,
            block_height: 4,
            tiled: true,
            endian_swap: EndianSwap::In16,
            mipmap_count,
            high_res_in_secondary: false,
        }
    }

    /// A `mipmap count` of 127 runs the tail level far past the shift width;
    /// the tail offset and level data stay defined instead of panicking.
    #[test]
    fn a_corrupt_mipmap_count_does_not_overflow_the_tail_shift() {
        let def = dxt1(64, 64, 127);
        assert_eq!(mip_tail_offset(&def, 127), (0, 0));
        let primary = vec![0u8; 0x10000];
        assert!(level_data(&def, &primary, &[], 127, 0).is_ok());
    }

    /// A level starting past its buffer's end is reported with the level, the
    /// layer, where it would start and how long the buffer is, not as an
    /// empty range.
    #[test]
    fn a_level_past_its_buffer_names_the_level_offset_and_buffer_length() {
        // Two levels: the first is a whole 4 KiB page, so level 1 starts at
        // 0x1000 in a buffer only 0x800 long.
        let def = dxt1(128, 128, 1);
        let primary = vec![0u8; 0x800];
        let Err(error) = level_data(&def, &primary, &[], 1, 0) else {
            panic!("a level past the buffer converted");
        };
        match error {
            super::super::BitmapError::X360LevelOutOfBounds { level, layer, offset, available, .. } => {
                assert_eq!((level, layer, available), (1, 0, 0x800));
                assert!(offset >= 0x800, "offset {offset}");
            }
            other => panic!("unexpected error {other}"),
        }
    }

    /// Cut anywhere, a level's buffer gives the level with its missing tail
    /// as zero, or (cut before the level starts) an out-of-bounds error;
    /// neither panics in the copy, the detile or the crop to a packed mip.
    #[test]
    fn a_buffer_cut_at_any_length_reads_short_or_is_out_of_bounds() {
        let def = dxt1(64, 64, 4);
        let whole: Vec<u8> = (0..0x10000u32).map(|i| (i * 7) as u8).collect();
        for level in 0..4 {
            let full = level_data(&def, &whole, &[], level, 0).expect("the whole buffer reads");
            for length in (0..whole.len()).step_by(13) {
                match level_data(&def, &whole[..length], &[], level, 0) {
                    Ok(data) => assert_eq!(data.len(), full.len(), "level {level} cut at {length}"),
                    Err(error) => assert!(
                        matches!(error, super::super::BitmapError::X360LevelOutOfBounds { .. }),
                        "level {level} cut at {length}: {error}"
                    ),
                }
            }
        }
    }

    /// A cube's faces come out in the PC's order, the resource's second and
    /// third exchanged, and the largest level is looked for in the buffer it
    /// is in.
    #[test]
    fn a_level_comes_out_with_its_faces_in_the_order_of_a_pc_tag() {
        // One byte a texel and not tiled: a row takes 256 bytes and a face of
        // 32 rows two pages.
        let surface = SurfaceDef {
            depth: 1,
            texture_type: TextureType::CubeMap,
            bits_per_pixel: 8,
            block_width: 1,
            block_height: 1,
            tiled: false,
            endian_swap: EndianSwap::None,
            ..dxt1(32, 32, 0)
        };
        let buffer: Vec<u8> = (0..6u8).flat_map(|face| vec![face; 0x2000]).collect();
        for high_res_in_secondary in [false, true] {
            let surface = SurfaceDef { high_res_in_secondary, ..surface };
            let tiling = XenonTiling { surface, pair: None, secondary: None };
            let level = tiling.linear_level(&buffer, 0).expect("the whole buffer reads");
            let faces: Vec<u8> = level.chunks(32 * 32).map(|face| face[0]).collect();
            assert_eq!(faces, [0, 2, 1, 3, 4, 5]);
            assert!(level.chunks(32 * 32).all(|face| face.iter().all(|&texel| texel == face[0])));
        }
    }

    /// Within one 32x32-block tile the tiled address is a reordering: every
    /// block lands on its own slot and every slot is used, for the 4-, 8- and
    /// 16-byte elements the block and 32-bit formats use (narrower elements
    /// tile over a taller region). A formula slip shows as two blocks on one
    /// slot.
    #[test]
    fn a_tile_maps_its_blocks_one_to_one() {
        for pitch in [4u32, 8, 16] {
            let mut slots: Vec<u32> = (0..32)
                .flat_map(|y| (0..32).map(move |x| xg_address_2d_tiled_offset(x, y, 32, pitch)))
                .collect();
            slots.sort_unstable();
            assert_eq!(slots, (0..1024).collect::<Vec<u32>>(), "pitch {pitch}");
        }
    }

    /// Detiling then reading back each block from where the address says
    /// returns it to its row-major place.
    #[test]
    fn detiled_blocks_land_in_row_major_order() {
        let (width, height, pitch) = (32u32, 32u32, 8u32);
        let mut tiled = vec![0u8; (width * height * pitch) as usize];
        for y in 0..height {
            for x in 0..width {
                let at = (xg_address_2d_tiled_offset(x, y, width, pitch) * pitch) as usize;
                tiled[at..at + 2].copy_from_slice(&((y * width + x) as u16).to_le_bytes());
            }
        }
        let linear = detile_blocks(&tiled, width, height, pitch);
        for (index, block) in linear.chunks_exact(pitch as usize).enumerate() {
            assert_eq!(u16::from_le_bytes([block[0], block[1]]) as usize, index);
        }
    }

    /// Byte swaps turn each component round at its own width and leave a
    /// single-byte format alone.
    #[test]
    fn endian_swaps_turn_each_component_at_its_width() {
        let mut bytes = [1u8, 2, 3, 4];
        EndianSwap::In16.apply(&mut bytes);
        assert_eq!(bytes, [2, 1, 4, 3]);
        let mut bytes = [1u8, 2, 3, 4];
        EndianSwap::In32.apply(&mut bytes);
        assert_eq!(bytes, [4, 3, 2, 1]);
        let mut bytes = [1u8, 2, 3, 4];
        EndianSwap::None.apply(&mut bytes);
        assert_eq!(bytes, [1, 2, 3, 4]);
    }

    /// An offset past 4 GiB is refused, not wrapped into an earlier level.
    #[test]
    fn an_offset_past_four_gigabytes_is_refused() {
        let mut def = dxt1(1 << 15, 1 << 15, 0);
        def.bits_per_pixel = 128;
        assert_eq!(level_offset(&def, 1, 0, false), None);
        assert_eq!(level_offset(&dxt1(64, 64, 0), 0, 0, false), Some(0));
    }

    /// The interleaved offsets follow the XG pairing rule (0x831E5E40) as
    /// TagTool ports it: the larger texture reads as if alone; the smaller
    /// sits half a tile into the larger's tile for its size; two textures of
    /// one size over 64 put the second a tile on at the base.
    #[test]
    fn interleaved_offsets_follow_the_pairing_rule() {
        let large = surface(128, 128, 4, 4, 1);
        let small = surface(32, 32, 4, 4, 1);
        let tile = 4 * 4 * 32 * 32 * 4 / 8;
        // DXT1, 128 and 32, no mips: L at 0; S half a tile into L's
        // 64-texel level, the first level that holds it.
        assert_eq!(interleaved_level_offset([&large, &small], 0, 0, 0, false), Some(0));
        let large_64 = level_offset(&large, 0, 1, false).unwrap();
        assert_eq!(
            interleaved_level_offset([&large, &small], 1, 0, 0, false),
            Some(tile / 2 + large_64),
        );
        // Order does not decide which is offset; size does.
        assert_eq!(interleaved_level_offset([&small, &large], 1, 0, 0, false), Some(0));
        assert_eq!(
            interleaved_level_offset([&small, &large], 0, 0, 0, false),
            Some(tile / 2 + large_64),
        );
        // One size: the second is offset, by a tile when over 64 and half a
        // tile when 64 or under.
        let a = surface(128, 128, 4, 4, 1);
        assert_eq!(interleaved_level_offset([&a, &a], 1, 0, 0, false), Some(tile));
        let b = surface(64, 64, 4, 4, 1);
        assert_eq!(interleaved_level_offset([&b, &b], 1, 0, 0, false), Some(tile / 2));
        assert_eq!(interleaved_level_offset([&b, &b], 0, 0, 0, false), Some(0));
        // XG refuses to pair two textures over 128.
        let c = surface(256, 256, 4, 4, 1);
        assert_eq!(interleaved_level_offset([&c, &c], 1, 0, 0, false), None);
    }

    fn surface(width: u32, height: u32, bits_per_pixel: u32, block: u32, levels: u32) -> SurfaceDef {
        SurfaceDef { bits_per_pixel, block_width: block, block_height: block, ..dxt1(width, height, levels - 1) }
    }

    /// XG's offset of every level (level 0 from the base buffer, the rest from
    /// the mip buffer) includes the level's byte offset inside the shared tail
    /// tile, under a page in every case here; the tile base is that rounded
    /// down to a page. Checks [`level_offset`] against the tile base and
    /// [`mip_tail_offset`] against XG's tail coordinates (in blocks).
    fn assert_matches_xg(def: &SurfaceDef, layer: u32, xg: &[(u32, (u32, u32))], case: &str) {
        assert_eq!(xg.len() as u32, def.level_count(), "{case}");
        for (level, &(offset, coords)) in xg.iter().enumerate() {
            let level = level as u32;
            assert_eq!(level_offset(def, layer, level, level >= 1), Some(offset & !0xFFF), "{case} layer {layer} level {level}");
            assert_eq!(mip_tail_offset(def, level), coords, "{case} level {level}");
        }
    }

    /// Golden values from the Xbox 360 XG in `halo3_cache_debug.xex`
    /// (`XGAddress2DTiledOffset` 0x8241CFA0), run in an emulator.
    #[test]
    fn tiled_offsets_match_the_xbox_360_xg() {
        for (x, y, width, pitch, expected) in [
            (0, 0, 64, 8, 0), (1, 0, 64, 8, 1), (0, 1, 64, 8, 2), (5, 9, 64, 8, 563), (31, 31, 64, 8, 1007),
            (32, 0, 64, 8, 1024), (40, 37, 64, 16, 3333), (7, 3, 128, 4, 79), (100, 50, 128, 4, 7752),
        ] {
            assert_eq!(xg_address_2d_tiled_offset(x, y, width, pitch), expected, "({x}, {y}, {width}, {pitch})");
        }
    }

    /// Golden level offsets and tail coordinates from the Xbox 360 XG
    /// (`XGSetTextureHeader` 0x831E6850, `XGGetMipLevelOffset` 0x831ECF80,
    /// `GetMipTailLevelOffsetCoords` 0x831EDAC0 in `halo3_cache_debug.xex`),
    /// with the mips in their own buffer.
    #[test]
    fn level_offsets_match_the_xbox_360_xg() {
        let z = (0, 0);
        assert_matches_xg(&surface(256, 256, 4, 4, 9), 0, &[
            (0, z), (0, z), (0x2000, z), (0x4000, z), (0x6020, (4, 0)), (0x6010, (2, 0)), (0x6008, (1, 0)),
            (0x6200, (0, 2)), (0x6100, (0, 1)),
        ], "DXT1 256x256");
        assert_matches_xg(&surface(512, 128, 8, 4, 10), 0, &[
            (0, z), (0, z), (0x8000, z), (0xC800, (0, 4)), (0xC400, (0, 2)), (0xC200, (0, 1)), (0xC080, (8, 0)),
            (0xC040, (4, 0)), (0xC020, (2, 0)), (0xC010, (1, 0)),
        ], "DXT5 512x128");
        assert_matches_xg(&surface(128, 128, 8, 4, 8), 0, &[
            (0, z), (0, z), (0x4000, z), (0x8040, (4, 0)), (0x8020, (2, 0)), (0x8010, (1, 0)), (0x8400, (0, 2)),
            (0x8200, (0, 1)),
        ], "DXN 128x128");
        assert_matches_xg(&surface(64, 64, 32, 1, 7), 0, &[
            (0, z), (0, z), (0x1040, (16, 0)), (0x1020, (8, 0)), (0x1010, (4, 0)), (0x1400, (0, 8)), (0x1200, (0, 4)),
        ], "A8R8G8B8 64x64");
        assert_matches_xg(&surface(640, 480, 4, 4, 10), 0, &[
            (0, z), (0, z), (0x10000, z), (0x14000, z), (0x16000, z), (0x18400, (0, 4)), (0x18200, (0, 2)),
            (0x18100, (0, 1)), (0x18020, (4, 0)), (0x18010, (2, 0)),
        ], "DXT1 640x480");
        // Every level packed into the base buffer's one tile.
        assert_matches_xg(&surface(16, 16, 4, 4, 5), 0, &[
            (0x20, (4, 0)), (0x10, (2, 0)), (0x8, (1, 0)), (0x200, (0, 2)), (0x100, (0, 1)),
        ], "DXT1 16x16");
    }

    /// A cube's face adds a whole level-0 face at level 0 and one page at
    /// every level after it (XG `XGSetCubeTextureHeader` 0x831E6BC8).
    #[test]
    fn cube_level_offsets_match_the_xbox_360_xg() {
        let cube = SurfaceDef { texture_type: TextureType::CubeMap, ..surface(64, 64, 32, 1, 7) };
        for face in 0..6 {
            let xg = [(0, (0, 0)), (0, (0, 0)), (0x6040, (16, 0)), (0x6020, (8, 0)), (0x6010, (4, 0)), (0x6400, (0, 8)), (0x6200, (0, 4))];
            for (level, &(offset, coords)) in xg.iter().enumerate() {
                let level = level as u32;
                let step = if level == 0 { 0x4000 } else { 0x1000 };
                let expected = (offset + face * step) & !0xFFF;
                assert_eq!(level_offset(&cube, face, level, level >= 1), Some(expected), "face {face} level {level}");
                assert_eq!(mip_tail_offset(&cube, level), coords, "level {level}");
            }
        }
    }

    /// E06-14: a flat array advances each mip level by its layers rounded up
    /// to four, times one layer's page, and does not count the layers twice
    /// (XG `XGSetArrayTextureHeader` 0x831E6DE0: DXT1 128x128 x3, L2 at
    /// 0x8000, where the layers counted twice gave 0x18000). In one buffer the
    /// base level takes the three layers' pages (XG's base size 0x6000).
    #[test]
    fn array_level_offsets_match_the_xbox_360_xg() {
        let array = SurfaceDef { depth: 3, ..surface(128, 128, 4, 4, 8) };
        for layer in 0..3 {
            let xg = [
                (0, (0, 0)), (0, (0, 0)), (0x8000, (0, 0)), (0x10020, (4, 0)), (0x10010, (2, 0)), (0x10008, (1, 0)),
                (0x10200, (0, 2)), (0x10100, (0, 1)),
            ]
            .map(|(offset, coords)| (offset + layer * 0x2000, coords));
            assert_matches_xg(&array, layer, &xg, "DXT1 128x128 x3");
        }
        assert_eq!(level_offset(&array, 0, 1, false), Some(0x6000));
    }
}
