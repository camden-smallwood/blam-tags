//! What a view keeps of a bitmap: its flags, sequences and images, and where in
//! the tag each image's pixels lie, but not the pixels.
//!
//! A header is read from a tag whose big payloads were passed over
//! ([`TagSkim`](crate::tag_files::tag_skim::TagSkim)). Whoever needs texels
//! asks it for a level ([`BitmapHeader::levels`],
//! [`BitmapHeader::level_covering`]), reads that level's bytes from the store
//! and decodes them with [`decode_level`], or hands them on as they are.
//! [`Bitmap`](super::Bitmap) is the other way, over a tag that was read whole:
//! for export, import and Reimport.
//!
//! Field order and names follow Ares' `bitmaps/bitmap_group.h`
//! (`bitmap_group_v2`) and `bitmaps/bitmaps.h` (`bitmap_data`). Fields are read
//! by name, so one reader serves every game's order of them.

use crate::math::{Point2d, RealRgbColor};
use crate::tag_files::tag_fields::TagFieldData;
use crate::tag_files::tag_groups::{TagBlock, TagStruct};
use crate::tag_files::tag_skim::TagDataAt;
use crate::typed_enums::{Enum, EnumRead, Flags};

use super::layout::StoredShape;
use super::xbox360::{EndianSwap, XenonTiling};
use super::{
    BitmapCurve, BitmapCurveOverride, BitmapDataFlags, BitmapDicerFlags, BitmapDownsampleFilter,
    BitmapDownsampleFlags, BitmapError, BitmapForceFormat, BitmapFormat, BitmapGroupFlags,
    BitmapMoreFlags, BitmapPacker, BitmapSequence, BitmapSlicer, BitmapSwizzle, BitmapType,
    BitmapUsage, BitmapUsageFlags, P8Palette, X360Textures, data_len, endian_swap_for,
    format_name_of, image_block, picture_holder, speartest_format,
    read_sequence_block, sampled_format, x360_secondary_len, x360_surface,
};

pub use super::level::decode_level;

/// A bitmap tag without its pixels: Ares' `bitmap_group_v2`.
///
/// Not comparable: a header names bytes of one version of the tag, so an equal
/// looking one of another version is not equal.
#[derive(Clone, Debug, Default)]
pub struct BitmapHeader {
    /// `usage_index`: how the bitmap is used (drives the cache-build format,
    /// e.g. [`BitmapUsage::WarpMap`] = EMBM distortion). Engine stores it raw.
    /// `None` when the tag has no `Usage` or names an option
    /// [`BitmapUsage`] lacks (CE's `default` and `height map`), rather
    /// than a real usage it is not.
    pub usage: Option<Enum<BitmapUsage, i32>>,
    pub flags: Flags<BitmapGroupFlags, u16>,
    /// `sprite spacing` as stored. Tool resolves 0 and negatives at import;
    /// the game reads the stored value (H3 `chud_draw.cpp`, `antenna.cpp`).
    pub sprite_spacing: i16,
    /// `bump_height`: apparent bump height, in texture repeats.
    pub bump_height: f32,
    /// `detail_fade_factor`: detail/illum-map mip fade, `[0,1]`.
    pub detail_fade_factor: f32,
    /// `curve mode`; `None` when absent or not an option this names.
    pub curve_override: Option<Enum<BitmapCurveOverride, i8>>,
    /// `mipmap_limit`: max authored mip level (0 = usage default).
    pub mipmap_limit: i8,
    /// `force bitmap format`; `None` when absent or not an option this
    /// names, never [`BitmapForceFormat::UseDefault`] in its place.
    pub force_format: Option<Enum<BitmapForceFormat, i16>>,
    /// `usage_override` block: per-usage import overrides (authoring tooling).
    pub usage_overrides: Vec<BitmapUsageOverride>,
    /// `sequences[]`: what tool built, and what the game reads.
    pub sequences: Vec<BitmapSequence>,
    /// `manual_sequences[]` (H3 on): authored windows that tool neither reads
    /// nor rebuilds. The game reads them only for decals (a random one, else
    /// `sequences`) and the GPU particle frame list
    /// ([`Self::gpu_frame_sequence`]).
    pub manual_sequences: Vec<BitmapSequence>,
    /// The images, with the place of their pixels.
    pub images: Vec<BitmapImageDef>,
    /// What the images' pixels are known by.
    pub pixel_id: PixelId,
    /// Halo CE, Halo 2: the artist's picture is in the tag
    /// ([`super::color_plate`]). It is never read here.
    pub has_color_plate: bool,
    /// What the palettized formats of the tag's engine index.
    pub palette: P8Palette,
}

/// Names the pixels of one bitmap: the same id means the same pixels.
///
/// For a file or a package member it is the tag's stamp. For an open document
/// it is a hash of its pixel bytes, so changing a sprite or a flag keeps the
/// texture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PixelId(pub u64);

/// One image without its pixels: Ares' `bitmap_data`, a `bitmaps[]` element.
#[derive(Clone, Debug)]
pub struct BitmapImageDef {
    pub width: u16,
    pub height: u16,
    pub depth: u8,
    pub more_flags: Flags<BitmapMoreFlags, u8>,
    pub bitmap_type: Enum<BitmapType, i16>,
    /// The format the texels are read as (Ares `e_bitmap_format`): the `dxn` of
    /// a PC tag is [`BitmapFormat::DxnSnorm`]. `None` if unrecognized.
    pub format: Option<BitmapFormat>,
    pub flags: Flags<BitmapDataFlags, u16>,
    /// Integer `point2d`: the bitmap "center" (e.g. for particles).
    pub registration_point: Point2d,
    /// `mipmap_count_excluding_highest`: total mips is this `+ 1`.
    pub mipmap_count_excluding_highest: i8,
    pub curve: Enum<BitmapCurve, i8>,
    pub interleaved_interop_index: i8,
    pub interleaved_texture_index: i8,
    pub pixels_offset: i32,
    pub pixels_size: i32,
    pub high_res_pixels_offset: i32,
    pub high_res_pixels_size: i32,
    /// Where the pixels are, or why there are none to read.
    pub pixels: Result<StoredPixels, BitmapFault>,
}

/// An image of no size, without pixels.
impl Default for BitmapImageDef {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            depth: 0,
            more_flags: Flags::default(),
            bitmap_type: Enum::default(),
            format: None,
            flags: Flags::default(),
            registration_point: Point2d::default(),
            mipmap_count_excluding_highest: 0,
            curve: Enum::default(),
            interleaved_interop_index: 0,
            interleaved_texture_index: 0,
            pixels_offset: 0,
            pixels_size: 0,
            high_res_pixels_offset: 0,
            high_res_pixels_size: 0,
            pixels: Err(BitmapFault::NoPixels),
        }
    }
}

/// Where one image's pixels are, and what makes texels of them.
#[derive(Clone, Debug)]
pub struct StoredPixels {
    /// [`PixelEncoding::Plain`], [`PixelEncoding::BigEndian`]: the image
    /// alone, from its first byte.
    /// [`PixelEncoding::Tiled`]: the main buffer of its texture resource.
    /// [`PixelEncoding::Plate`]: the compressed color plate.
    pub at: TagDataAt,
    pub encoding: PixelEncoding,
}

/// How stored bytes become an image's levels.
#[derive(Clone, Debug)]
pub enum PixelEncoding {
    /// The levels as a PC tag stores them, side by side
    /// ([`super::SubresourceOrder`]).
    Plain,
    /// As [`Self::Plain`], but each texel's bytes in the largest level are the
    /// other way round: the 1999 Halo CE tools', which turned that level alone
    /// and left the smaller ones as the PC had them.
    BigEndian(EndianSwap),
    /// Xbox 360: a level is found in its buffer and untiled.
    Tiled(XenonTiling),
    /// Halo 2's images rebuilt from the color plate, `sheet` (width, height).
    Plate { sheet: [u32; 2], layout: PlateLayout },
}

#[derive(Clone, Debug, Hash)]
pub enum PlateLayout {
    /// A single rectangle (x, y, width, height), with mips averaged from it.
    Rect([u32; 4]),
    /// A packed Halo 2 sprite page.
    Sprites(super::SpritePlate),
}

/// Why an image has no pixels to read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitmapFault {
    /// The tag holds none for it: no blob, no texture resource, or a size of
    /// zero.
    NoPixels,
    /// They are there, in a format or an Xbox 360 storage that no reader knows.
    UnknownFormat,
    /// Fewer bytes than its size and format ask for.
    TooShort,
}

/// One mip of one image, all faces and layers unless the first alone was asked
/// for ([`BitmapHeader::level_covering`]).
#[derive(Clone, Debug)]
pub struct StoredLevel {
    /// [`PixelEncoding::Plain`] and [`PixelEncoding::BigEndian`]: from the
    /// first byte of the level's first face,
    /// layer or slice to the last byte of its last. They are side by side, but
    /// for an array with mips: that stores each layer's whole chain together,
    /// so the layers of a level start `(at.len() - one) / (layers - 1)` bytes
    /// apart, `one` being a layer's own size. A cube's faces are in stored
    /// order, `+X +Y -X -Y +Z -Z`.
    ///
    /// [`PixelEncoding::Tiled`]: the buffer that holds the level, whole.
    /// [`PixelEncoding::Plate`]: the compressed color plate, whole.
    pub at: TagDataAt,
    pub encoding: PixelEncoding,
    pub format: BitmapFormat,
    pub curve: BitmapCurve,
    /// Which mip, 0 being the largest.
    pub level: u32,
    pub width: u32,
    pub height: u32,
    /// Slices of a volume at this level, else 1.
    pub depth: u32,
    /// Faces of a cube, layers of an array, else 1.
    pub layers: u32,
    /// What a palettized `format` indexes.
    pub palette: P8Palette,
}

/// What a game shows for an image number past the last image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PastEnd {
    /// Halo CE: the number starts over.
    Wrap,
    /// Halo 3 on: the last image, for -1 too (H3 0x14081D93E).
    Last,
    /// Halo 2: no image.
    None,
}

/// Ares `bitmap_usage_block`: a per-usage import override.
#[derive(Debug, Clone, Default)]
pub struct BitmapUsageOverride {
    /// `source gamma`: 0.0 uses the Xenon-curve default.
    pub source_gamma: f32,
    pub bitmap_curve: Enum<BitmapCurve, i32>,
    pub flags: Flags<BitmapUsageFlags, u8>,
    pub slicer: Enum<BitmapSlicer, i8>,
    pub dicer_flags: Flags<BitmapDicerFlags, u16>,
    pub packer: Enum<BitmapPacker, i8>,
    pub bitmap_type: Enum<BitmapType, i8>,
    pub mipmap_limit: i16,
    pub downsample_filter: Enum<BitmapDownsampleFilter, i16>,
    pub downsample_flags: Flags<BitmapDownsampleFlags, u16>,
    pub sprite_background_color: RealRgbColor,
    pub swizzle_red: Enum<BitmapSwizzle, i8>,
    pub swizzle_green: Enum<BitmapSwizzle, i8>,
    pub swizzle_blue: Enum<BitmapSwizzle, i8>,
    pub swizzle_alpha: Enum<BitmapSwizzle, i8>,
    pub bitmap_format: Enum<BitmapForceFormat, i32>,
}

impl BitmapHeader {
    /// The header of the bitmap tag whose root this is. `pixel_id` is what its
    /// pixels are known by from now on.
    ///
    /// [`BitmapError::NotABitmapTag`]: there is no block of images at all. An
    /// image whose pixels cannot be read says why in
    /// [`BitmapImageDef::pixels`] and leaves the others alone.
    pub fn read(root: &TagStruct<'_>, pixel_id: PixelId) -> Result<Self, BitmapError> {
        let (images, x360) = image_block(root).ok_or(BitmapError::NotABitmapTag)?;
        let (holder, _) = picture_holder(root);
        let sequences = |name: &str| read_sequence_block(&holder, name);
        let has_side = |name: &str| root.read_int_any(name).unwrap_or(0) > 0;
        Ok(Self {
            usage: root.enum_value("Usage").and_then(EnumRead::known),
            flags: root.flags_named("Flags").or_else(|| root.flags_named("flags")).unwrap_or_default(),
            sprite_spacing: root.read_int_any("sprite spacing").unwrap_or(0) as i16,
            bump_height: root.read_real("bump map height").unwrap_or(0.0),
            detail_fade_factor: root.read_real("fade factor").unwrap_or(0.0),
            curve_override: root.enum_value("curve mode").and_then(EnumRead::known),
            mipmap_limit: root.read_int_any("max mipmap level").unwrap_or(0) as i8,
            force_format: root.enum_value("force bitmap format").and_then(EnumRead::known),
            usage_overrides: read_usage_overrides(root),
            sequences: sequences("sequences"),
            manual_sequences: sequences("manual_sequences"),
            images: read_images(root, &images, x360),
            pixel_id,
            // A plate without a size is no picture: Halo 2's load leaves such a
            // bitmap as it is (MCC Sapien 0x5F4630).
            has_color_plate: has_side("color plate width")
                && has_side("color plate height")
                && root.field("compressed color plate data").is_some_and(|field| data_len(&field) >= 4),
            palette: P8Palette::of(root),
        })
    }

    /// The image that an image number of another tag means, with its index
    /// here. `number` is the stored 16 bits read unsigned, so -1 is 65,535 and
    /// past the end like any other; `rule` says what the game makes of that.
    pub fn image(&self, number: u32, rule: PastEnd) -> Option<(u32, &BitmapImageDef)> {
        let count = u32::try_from(self.images.len()).ok()?;
        let index = match rule {
            PastEnd::Wrap => number.checked_rem(count)?,
            PastEnd::Last => number.min(count.checked_sub(1)?),
            PastEnd::None => number,
        };
        self.images.get(index as usize).map(|image| (index, image))
    }

    /// Stored mips of an image, largest first. Empty when it has no pixels to
    /// read.
    pub fn levels(&self, image: u32) -> Vec<StoredLevel> {
        let Some(image) = self.images.get(image as usize) else { return Vec::new() };
        (0..StoredShape::of(image).levels).map_while(|level| self.stored_level(image, level, false)).collect()
    }

    /// The smallest stored level whose longer side covers `edge`, else the
    /// largest. The first face of a cube, the first layer of an array, the
    /// first slice of a volume.
    pub fn level_covering(&self, image: u32, edge: u32) -> Option<StoredLevel> {
        let image = self.images.get(image as usize)?;
        let covering = StoredShape::of(image).covering(edge);
        self.first_part(image, covering)
    }

    /// The first face, layer or slice of a particular mip, or of the
    /// smallest available mip if `level` is past the end.
    pub fn first_part_of_level(&self, image: u32, level: u32) -> Option<StoredLevel> {
        let image = self.images.get(image as usize)?;
        self.first_part(image, level.min(StoredShape::of(image).levels - 1))
    }

    fn first_part(&self, image: &BitmapImageDef, covering: u32) -> Option<StoredLevel> {
        (0..=covering).rev().find_map(|level| self.stored_level(image, level, true))
    }

    /// Level `level` of `image`, whole or its `first` face, layer or slice
    /// alone. `None` when its bytes are not there.
    fn stored_level(&self, image: &BitmapImageDef, level: u32, first: bool) -> Option<StoredLevel> {
        let pixels = image.pixels.as_ref().ok()?;
        let format = image.format?;
        let place = StoredShape::of(image).level(format, level);
        let at = match &pixels.encoding {
            PixelEncoding::Plain | PixelEncoding::BigEndian(_) => {
                let range = if first { place.first } else { place.all };
                if range.end > pixels.at.len() as u64 {
                    return None;
                }
                pixels.at.part(range.start as usize..range.end as usize)
            }
            PixelEncoding::Tiled(tiling) => match &tiling.secondary {
                Some(secondary) if level == 0 => secondary.clone(),
                _ => pixels.at.clone(),
            },
            PixelEncoding::Plate { .. } => pixels.at.clone(),
        };
        Some(StoredLevel {
            at,
            encoding: match &pixels.encoding {
                PixelEncoding::BigEndian(_) if level > 0 => PixelEncoding::Plain,
                encoding => encoding.clone(),
            },
            format,
            curve: image.curve.get(),
            level,
            width: place.width,
            height: place.height,
            depth: if first { 1 } else { place.depth },
            layers: if first { 1 } else { place.layers },
            palette: self.palette,
        })
    }

    /// The sequence a GPU particle takes its frame list from: the manual
    /// sequences when there are any, else the processed ones, at
    /// `(first_sequence_index + 1) % count`. Take at most
    /// [`GPU_PARTICLE_MOST_FRAMES`](super::GPU_PARTICLE_MOST_FRAMES) of its
    /// sprites.
    pub fn gpu_frame_sequence(&self, first_sequence_index: usize) -> Option<&BitmapSequence> {
        let listed = if self.manual_sequences.is_empty() { &self.sequences } else { &self.manual_sequences };
        listed.get((first_sequence_index + 1) % listed.len().max(1))
    }
}

/// The elements of `images`, the block that describes the tag's images; `x360`
/// says that it is the Xbox 360 one.
fn read_images<'a>(root: &TagStruct<'a>, images: &TagBlock<'a>, x360: bool) -> Vec<BitmapImageDef> {
    let (holder, pixels) = picture_holder(root);
    let blob = holder.field(pixels).and_then(|f| f.data_at());
    let big_endian = speartest_format(root).is_some();
    let textures = X360Textures::of(root);
    images
        .iter()
        .enumerate()
        .map(|(index, e)| {
            let mut image = read_image(&e, x360);
            image.pixels = if x360 {
                tiled_pixels(index, e, images, &textures)
            } else {
                plain_pixels(&image, blob.as_ref(), big_endian)
            };
            image
        })
        .collect()
}

/// One image's fields, its pixels not looked for yet.
fn read_image(e: &TagStruct<'_>, x360: bool) -> BitmapImageDef {
    BitmapImageDef {
        width: e.read_int_any("width").unwrap_or(0).max(0) as u16,
        height: e.read_int_any("height").unwrap_or(0).max(0) as u16,
        depth: e.read_int_any("depth").unwrap_or(1).max(0) as u8,
        more_flags: e.flags_named("more flags").unwrap_or_default(),
        bitmap_type: e.enum_or_default("type"),
        format: format_name_of(e)
            .and_then(|name| BitmapFormat::from_schema_name(&name))
            .map(|format| sampled_format(format, x360)),
        flags: e.flags_named("flags").unwrap_or_default(),
        registration_point: match e.field("registration point").and_then(|f| f.value()) {
            Some(TagFieldData::Point2d(point)) => point,
            _ => Point2d::default(),
        },
        mipmap_count_excluding_highest: e.read_int_any("mipmap count").unwrap_or(0) as i8,
        curve: e.enum_or_default("curve"),
        interleaved_interop_index: e.read_int_any("interleaved interop").unwrap_or(-1) as i8,
        interleaved_texture_index: e.read_int_any("interleaved texture index").unwrap_or(0) as i8,
        pixels_offset: e.read_int_any("pixels offset").unwrap_or(0) as i32,
        pixels_size: e.read_int_any("pixels size").unwrap_or(0) as i32,
        high_res_pixels_offset: e.read_int_any("high res pixels offset offset").unwrap_or(0) as i32,
        high_res_pixels_size: e.read_int_any("high res pixels size").unwrap_or(0) as i32,
        pixels: Err(BitmapFault::NoPixels),
    }
}

/// A PC image's part of `processed pixel data`. How long it is follows from
/// the image's shape and not from `pixels size`, which is stale in some MCC
/// tags (twice as large, from a layout with split resources).
fn plain_pixels(image: &BitmapImageDef, blob: Option<&TagDataAt>, big_endian: bool) -> Result<StoredPixels, BitmapFault> {
    let blob = blob.filter(|_| image.width > 0 && image.height > 0).ok_or(BitmapFault::NoPixels)?;
    let format = image.format.ok_or(BitmapFault::UnknownFormat)?;
    let shape = StoredShape::of(image);
    let whole = shape.bytes(format) as usize;
    if whole == 0 {
        // A slot of the list of formats that holds no format.
        return Err(BitmapFault::UnknownFormat);
    }
    let offset = image.pixels_offset.max(0) as usize;
    let there = blob.len().saturating_sub(offset);
    let needed = if shape.needs_every_level() { whole } else { shape.level(format, 0).all.end as usize };
    if there < needed {
        return Err(BitmapFault::TooShort);
    }
    let encoding = if big_endian { PixelEncoding::BigEndian(endian_swap_for(format)) } else { PixelEncoding::Plain };
    Ok(StoredPixels { at: blob.part(offset..offset + whole.min(there)), encoding })
}

/// An Xbox 360 image's buffers in its texture resource. The resource holds the
/// secondary buffer first and the main one behind it.
fn tiled_pixels<'a>(
    index: usize,
    e: TagStruct<'a>,
    images: &TagBlock<'a>,
    textures: &X360Textures<'a>,
) -> Result<StoredPixels, BitmapFault> {
    let texture = textures.texture(index, &e, images).map_err(|error| x360_fault(&error))?;
    let payload = texture.field.data_at().ok_or(BitmapFault::NoPixels)?;
    let seam = x360_secondary_len(&texture.resource).min(payload.len());
    let surface = x360_surface(e, seam > 0).map_err(|error| x360_fault(&error))?;
    let pair = match texture.pair {
        Some((partner, current)) => {
            let other = x360_surface(partner, seam > 0).map_err(|error| x360_fault(&error))?;
            Some((if current == 0 { [surface, other] } else { [other, surface] }, current))
        }
        None => None,
    };
    Ok(StoredPixels {
        at: payload.part(seam..payload.len()),
        encoding: PixelEncoding::Tiled(XenonTiling {
            surface,
            pair,
            secondary: (seam > 0).then(|| payload.part(0..seam)),
        }),
    })
}

/// Why an Xbox 360 image's texture cannot be read, as a fault: it is not there,
/// or its storage is none we know.
fn x360_fault(error: &BitmapError) -> BitmapFault {
    match error {
        BitmapError::X360ResourceMissing { .. } | BitmapError::EmptySurface { .. } => BitmapFault::NoPixels,
        _ => BitmapFault::UnknownFormat,
    }
}

fn read_usage_overrides(root: &TagStruct<'_>) -> Vec<BitmapUsageOverride> {
    let Some(block) = root.field("usage override").and_then(|f| f.as_block()) else { return Vec::new() };
    block
        .iter()
        .map(|e| BitmapUsageOverride {
            source_gamma: e.read_real("source gamma").unwrap_or(0.0),
            bitmap_curve: e.enum_or_default("bitmap curve"),
            flags: e.flags_named("flags").unwrap_or_default(),
            slicer: e.enum_or_default("slicer"),
            dicer_flags: e.flags_named("dicer flags").unwrap_or_default(),
            packer: e.enum_or_default("packer"),
            bitmap_type: e.enum_or_default("type"),
            mipmap_limit: e.read_int_any("mipmap limit").unwrap_or(0) as i16,
            downsample_filter: e.enum_or_default("downsample filter"),
            downsample_flags: e.flags_named("downsample flags").unwrap_or_default(),
            sprite_background_color: e.read_rgb("sprite background color"),
            swizzle_red: e.enum_or_default("swizzle red"),
            swizzle_green: e.enum_or_default("swizzle green"),
            swizzle_blue: e.enum_or_default("swizzle blue"),
            swizzle_alpha: e.enum_or_default("swizzle alpha"),
            bitmap_format: e.enum_or_default("bitmap format"),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_images(widths: &[u16]) -> BitmapHeader {
        let image = |&width: &u16| BitmapImageDef { width, height: 1, format: Some(BitmapFormat::A8), ..Default::default() };
        BitmapHeader { images: widths.iter().map(image).collect(), ..Default::default() }
    }

    /// A stored -1 is an image number past the end like any other, and what is
    /// past the end is each game's own rule.
    #[test]
    fn an_image_number_past_the_end_follows_the_games_rule() {
        let header = with_images(&[10, 11, 12]);
        let shown = |number: i16, rule| {
            header.image(u32::from(number as u16), rule).map(|(index, image)| (index, image.width))
        };
        for rule in [PastEnd::Wrap, PastEnd::Last, PastEnd::None] {
            assert_eq!(shown(1, rule), Some((1, 11)));
        }
        assert_eq!(shown(4, PastEnd::Wrap), Some((1, 11)));
        assert_eq!(shown(4, PastEnd::Last), Some((2, 12)));
        assert_eq!(shown(4, PastEnd::None), None);
        // 65,535 is a multiple of three.
        assert_eq!(shown(-1, PastEnd::Wrap), Some((0, 10)));
        assert_eq!(shown(-1, PastEnd::Last), Some((2, 12)));
        assert_eq!(shown(-1, PastEnd::None), None);
        let empty = with_images(&[]);
        for rule in [PastEnd::Wrap, PastEnd::Last, PastEnd::None] {
            assert!(empty.image(0, rule).is_none());
        }
    }

    /// An image without pixels keeps its fields and lists no levels.
    #[test]
    fn an_image_without_pixels_has_no_levels() {
        let header = with_images(&[4]);
        assert!(header.levels(0).is_empty() && header.level_covering(0, 1).is_none());
        assert!(header.levels(7).is_empty() && header.level_covering(7, 1).is_none());
    }
}
