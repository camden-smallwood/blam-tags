//! `.bitmap` tags: their header for drawing and viewing, and their pixels for
//! export.
//!
//! Three layers:
//!
//! 1. [`BitmapFormat`] — the schema's `bitmap_formats` options this
//!    reader knows. Those a DDS header can name are written verbatim;
//!    the rest (`dxn_mono_alpha`, `ctx1`, etc.) go through
//!    [`decode`] first. A format name it does not know is
//!    [`BitmapError::FormatNotSupported`].
//!
//! 2. [`BitmapHeader`] — everything a view keeps of a bitmap: flags,
//!    sequences, and each image's shape and the place of its pixels in the
//!    tag, but no pixels. A level's bytes are read from that place when they
//!    are needed and decoded with [`decode_level`].
//!
//! 3. [`Bitmap`] / [`BitmapImage`] — high-level accessors over a
//!    parsed [`TagFile`] with its pixels, for export, import and Reimport.
//!    They wrap the `bitmaps[]` block + the top-level `processed pixel
//!    data` blob. Each image carries the metadata (format, dimensions,
//!    mipmap levels, type) plus a sliced view of its raw pixel bytes.
//!
//! Block-compressed math: BC formats store one block (8 or 16 bytes)
//! per 4×4 pixel region. Mips smaller than 4×4 still cost one block.
//! See [`BitmapFormat::level_bytes`].
//!
//! PC/MCC bitmaps keep their pixels inline in `processed pixel data`.
//! Xbox 360 builds keep them in each image's `hardware textures`
//! resource instead; those are detiled and byte-swapped through
//! [`xbox360`] into the same linear layout, whole mip chain included.

// Data reaches every reader here, so none of them may end the process on it:
// a malformed file is an error. Tests may panic; that is how they say no. The
// source scan in `crate::panic_scan` keeps the rule in the test suite too.
#![deny(clippy::panic, clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::unreachable)]
#![cfg_attr(test, allow(clippy::panic, clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::unreachable))]

use std::io::{Read, Write};

use flate2::read::ZlibDecoder;

use crate::tag_files::tag_fields::TagFieldData;
use crate::tag_files::tag_groups::{TagBlock, TagField, TagResource, TagStruct};
use crate::tag_files::single_tag_file::TagFile;
use crate::typed_enums::{Flags, SchemaEnum};
use xbox360::{EndianSwap, SurfaceDef, TextureType, level_data};

pub mod dds;
pub mod decode;
pub mod encode;
pub mod format;
pub mod header;
pub mod layout;
pub mod level;
mod p8;
mod sprite_plate;
pub use p8::P8Palette;
pub use sprite_plate::SpritePlate;
pub mod tiff;
pub mod unreal;
pub mod xbox360;

pub use decode::decode_block_rgba8;
pub use format::{
    BitmapCurve, BitmapCurveOverride, BitmapDataFlags, BitmapDicerFlags, BitmapDownsampleFilter,
    BitmapDownsampleFlags, BitmapForceFormat, BitmapFormat, BitmapGroupFlags, BitmapMoreFlags,
    BitmapPacker, BitmapSlicer, BitmapSwizzle, BitmapType, BitmapUsage, BitmapUsageFlags,
    SamplerKind,
};
pub use header::*;
pub use level::{ThumbnailImage, decode_linear_layer_into, downscale_rgba, smallest_mip_covering};

use dds::{needs_decode_for_dds, write_dds, write_dds_dx10};

/// Errors returned by the bitmap walkers and DDS writer.
#[derive(Debug)]
pub enum BitmapError {
    /// Root struct doesn't expose the fields we expect from a
    /// `.bitmap` tag (no `bitmaps` block or no `processed pixel data`).
    NotABitmapTag,
    /// `format` enum value resolved to a name that isn't in
    /// [`BitmapFormat::from_schema_name`]. Carries the name so callers
    /// can report which format failed.
    FormatNotSupported(String),
    /// `bitmaps[i].pixels offset/size` walks past the end of the
    /// `processed pixel data` blob.
    PixelSliceOutOfBounds { offset: u64, size: u64, available: u64 },
    /// Bitmap type isn't 2D / cube / array. 3D textures are read per slice
    /// ([`BitmapImage::volume_slice_bytes`]) but not exported to DDS/TIFF.
    UnsupportedTextureType(String),
    /// A bitmap type the TIFF writer has no layout for (3D textures; cube
    /// maps go to a cross and arrays to a strip).
    TiffLayoutDeferred(String),
    /// Underlying `tiff` crate failure (carries the error string —
    /// we don't expose the crate's error enum publicly to keep our
    /// API surface stable across `tiff` versions).
    Tiff(String),
    Io(std::io::Error),
    /// A cube face or mip level the image does not have: faces run 0-5,
    /// levels up to `mipmap_levels() - 1`.
    NoSuchSurface { face: u32, level: u32 },
    /// One level of one layer of an Xbox 360 image lies past the resource
    /// buffer it is read from. `offset` is `u64::MAX` when the level's offset
    /// or size does not fit at all (a corrupt size or `mipmap count`).
    X360LevelOutOfBounds { level: u32, layer: u32, offset: u64, size: u64, available: u64 },
    /// An image with a zero width or height, which has no pixels to convert.
    EmptySurface { width: u32, height: u32 },
    /// An Xbox 360 storage shape this reader does not convert, named.
    X360Unsupported(&'static str),
    /// An Xbox 360 image whose texture resource is absent: no element at its
    /// index in `block`, or one with no payload. The game reads an image's
    /// pixels only from that resource (`bitmap_group_get_xenon_hardware_format`,
    /// `halo3_cache_debug.xex` 0x82C9A9B8), with no fallback.
    X360ResourceMissing { image: usize, block: &'static str },
}

impl std::fmt::Display for BitmapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotABitmapTag => write!(f, "tag is not a recognizable bitmap (missing `bitmaps` or `processed pixel data`)"),
            Self::FormatNotSupported(name) => write!(f, "bitmap format `{name}` is not one this reader knows"),
            Self::PixelSliceOutOfBounds { offset, size, available } =>
                write!(f, "pixels slice [{offset}..{}] exceeds processed pixel data ({available} bytes)", offset.saturating_add(*size)),
            Self::NoSuchSurface { face, level } =>
                write!(f, "the image has no cube face {face} at mip level {level}"),
            Self::UnsupportedTextureType(name) => write!(f, "bitmap type `{name}` is not supported (only `2D texture`, `cube map`, and `array`)"),
            Self::TiffLayoutDeferred(kind) => write!(f, "TIFF has no layout for bitmap type `{kind}` (2D, cube maps and arrays are written)"),
            Self::Tiff(msg) => write!(f, "tiff error: {msg}"),
            Self::Io(e) => write!(f, "io error: {e}"),
            Self::X360LevelOutOfBounds { level, layer, offset: u64::MAX, .. } =>
                write!(f, "Xbox 360 level {level} of layer {layer} has an offset or size that does not fit"),
            Self::X360LevelOutOfBounds { level, layer, offset, size, available } =>
                write!(f, "Xbox 360 level {level} of layer {layer} at bytes [{offset}..{}] lies past its resource buffer ({available} bytes)", offset.saturating_add(*size)),
            Self::EmptySurface { width, height } =>
                write!(f, "the image is {width}x{height}, with no pixels to convert"),
            Self::X360Unsupported(what) => write!(f, "Xbox 360 {what} are not supported"),
            Self::X360ResourceMissing { image, block } =>
                write!(f, "Xbox 360 image {image} has no texture resource in `{block}`"),
        }
    }
}

/// [`Bitmap`] keeps the error that stopped one image's pixels and hands a
/// copy to every accessor of that image, so the error has to clone.
/// `std::io::Error` does not, so a cloned `Io` keeps its kind and message.
impl Clone for BitmapError {
    fn clone(&self) -> Self {
        match self {
            Self::NotABitmapTag => Self::NotABitmapTag,
            Self::FormatNotSupported(name) => Self::FormatNotSupported(name.clone()),
            Self::PixelSliceOutOfBounds { offset, size, available } =>
                Self::PixelSliceOutOfBounds { offset: *offset, size: *size, available: *available },
            Self::UnsupportedTextureType(name) => Self::UnsupportedTextureType(name.clone()),
            Self::TiffLayoutDeferred(kind) => Self::TiffLayoutDeferred(kind.clone()),
            Self::Tiff(msg) => Self::Tiff(msg.clone()),
            Self::Io(e) => Self::Io(std::io::Error::new(e.kind(), e.to_string())),
            Self::NoSuchSurface { face, level } => Self::NoSuchSurface { face: *face, level: *level },
            Self::X360LevelOutOfBounds { level, layer, offset, size, available } => Self::X360LevelOutOfBounds {
                level: *level,
                layer: *layer,
                offset: *offset,
                size: *size,
                available: *available,
            },
            Self::EmptySurface { width, height } => Self::EmptySurface { width: *width, height: *height },
            Self::X360Unsupported(what) => Self::X360Unsupported(what),
            Self::X360ResourceMissing { image, block } => Self::X360ResourceMissing { image: *image, block },
        }
    }
}

impl std::error::Error for BitmapError {}

impl From<crate::io::slice::OutOfBounds> for BitmapError {
    fn from(error: crate::io::slice::OutOfBounds) -> Self {
        Self::PixelSliceOutOfBounds {
            offset: error.offset as u64,
            size: error.size as u64,
            available: error.length as u64,
        }
    }
}

impl From<std::io::Error> for BitmapError {
    fn from(value: std::io::Error) -> Self { Self::Io(value) }
}

/// High-level view of a `.bitmap` tag — the `bitmaps[]` block plus
/// each image's resolved pixel bytes. Construct from a parsed
/// [`TagFile`] via [`Bitmap::new`].
///
/// Pixel storage varies by build:
///
/// - **MCC (and other PC tags):** all images share a top-level
///   `processed pixel data` blob; each image's `pixels offset`
///   indexes into it.
/// - **Xbox 360 monolithic builds:** each image's pixels live in
///   its own per-image `texture resource` (a pageable resource
///   whose contents are streamed from a `cache_N` partition and
///   pre-hydrated by [`crate::monolithic::MonolithicCache::read_tag`]).
///
/// `Bitmap` normalizes both cases with one byte run per image —
/// borrowed from the shared blob for MCC, or converted from each
/// resource's payload for X360. Per-image consumers
/// ([`BitmapImage`]) get a borrowed `&[u8]` covering just their
/// own data.
pub struct Bitmap<'a> {
    bitmaps: TagBlock<'a>,
    /// Borrowed from the shared blob for PC tags — copying it cost one copy
    /// of the blob's tail per image, quadratic in the image count — and owned
    /// for X360, whose pixels are detiled and converted.
    per_image_pixels: Vec<std::borrow::Cow<'a, [u8]>>,
    /// Why an image's pixels could not be resolved, beside an empty run in
    /// `per_image_pixels`. One image failing leaves the others readable, and
    /// every pixel accessor of the failed image reports this error.
    per_image_error: Vec<Option<BitmapError>>,
    /// Per-image override of the mipmap level count. `None` means
    /// trust the tag's `mipmap count` field. `Some(n)` is the level
    /// count of the chain an X360 image was converted to.
    per_image_mip_override: Vec<Option<u32>>,
    /// Which engine's p8 palette to decode palettized-normal images with
    /// (Halo 1 and Halo 2 use different tables). Derived from the tag.
    p8_palette: P8Palette,
    /// `true` when the image metadata, and so the pixels, are the Xbox 360
    /// side of the tag (`xenon bitmaps[]` + per-image texture resources)
    /// rather than the PC `bitmaps[]` and `processed pixel data`. Only `dxn`
    /// cares: the two builds disagree about whether its endpoints are signed.
    x360: bool,
}

impl<'a> Bitmap<'a> {
    /// Wrap a parsed `.bitmap` tag. Errors with [`BitmapError::NotABitmapTag`]
    /// if the tag doesn't expose a `bitmaps[]` (or `xenon bitmaps[]`)
    /// block, or if it has images and none of them has pixel data. A tag
    /// whose block is empty wraps fine and is [`Self::is_empty`].
    ///
    /// An image whose pixels cannot be resolved does not fail the tag: it
    /// keeps its error, which its pixel accessors return, and the other
    /// images stay readable. Only when every image fails is the first
    /// image's error returned here.
    ///
    /// Halo 4 bitmap tags carry **two parallel image-metadata blocks**
    /// — `bitmaps[]` (the PC-format mirror) and `xenon bitmaps[]`
    /// (the Xbox-360-format mirror with tiling / byte-order flags)
    /// — plus a third parallel `hardware textures[]` block that
    /// carries each image's pageable `texture resource`. MCC tags
    /// keep `bitmaps[]` populated and put pixels in
    /// `processed pixel data`; monolithic X360 builds use
    /// `xenon bitmaps[]` for metadata and per-image
    /// `hardware textures[i]/texture resource` for pixel bytes.
    pub fn new(tag: &'a TagFile) -> Result<Self, BitmapError> {
        let root = tag.root();
        let x360_textures = X360Textures::of(&root);

        let (holder, pixels_field) = picture_holder(&root);
        let shared_pc_pixels = holder
            .field(pixels_field)
            .and_then(|f| f.as_data())
            .unwrap_or(&[]);

        // Choose the metadata block (drives image count + format); it also
        // decides which side the pixels are read from:
        // `xenon bitmaps[]` describes Xbox 360 surfaces, which only the
        // per-image resources hold in a form this reader converts.
        let (bitmaps, from_xenon) = image_block(&root).ok_or(BitmapError::NotABitmapTag)?;
        let source = if from_xenon {
            PixelSource::Xenon(&x360_textures)
        } else if speartest_format(&root).is_some() {
            PixelSource::BigEndian(shared_pc_pixels)
        } else {
            PixelSource::Pc(shared_pc_pixels)
        };

        let mut per_image_pixels = Vec::with_capacity(bitmaps.len());
        let mut per_image_error = Vec::with_capacity(bitmaps.len());
        let mut per_image_mip_override: Vec<Option<u32>> = Vec::with_capacity(bitmaps.len());
        for (i, elem) in bitmaps.iter().enumerate() {
            match resolve_image_pixels(i, elem, &bitmaps, &source) {
                Ok((pixels, mip_override)) => {
                    per_image_pixels.push(pixels);
                    per_image_error.push(None);
                    per_image_mip_override.push(mip_override);
                }
                Err(error) => {
                    per_image_pixels.push(std::borrow::Cow::Borrowed(&[][..]));
                    per_image_error.push(Some(error));
                    per_image_mip_override.push(None);
                }
            }
        }

        // If no image produced data, this isn't a usable bitmap: say why
        // the first one failed when one did. A tag with no images at all
        // is still a bitmap, an empty one.
        if !per_image_pixels.is_empty() && per_image_pixels.iter().all(|p| p.is_empty()) {
            return Err(per_image_error
                .iter()
                .flatten()
                .next()
                .cloned()
                .unwrap_or(BitmapError::NotABitmapTag));
        }

        Ok(Self {
            bitmaps,
            per_image_pixels,
            per_image_error,
            per_image_mip_override,
            p8_palette: P8Palette::of(&root),
            x360: from_xenon,
        })
    }

    /// Number of images in the tag's `bitmaps[]` block.
    pub fn len(&self) -> usize { self.bitmaps.len() }

    /// `true` if this tag has no images.
    pub fn is_empty(&self) -> bool { self.bitmaps.is_empty() }

    /// Get the image at `index`, or `None` if out of range.
    pub fn image(&self, index: usize) -> Option<BitmapImage<'_>> {
        let elem = self.bitmaps.element(index)?;
        let pixels = self.per_image_pixels.get(index)?.as_ref();
        let mip_override = self.per_image_mip_override.get(index).copied().flatten();
        Some(BitmapImage {
            elem,
            pixels,
            pixel_error: self.per_image_error.get(index).and_then(Option::as_ref),
            mip_override,
            p8_palette: self.p8_palette,
            x360: self.x360,
        })
    }

    /// Iterate every image in declaration order.
    pub fn iter(&self) -> impl Iterator<Item = BitmapImage<'_>> + '_ {
        let per_image = &self.per_image_pixels;
        let errors = &self.per_image_error;
        let overrides = &self.per_image_mip_override;
        let p8_palette = self.p8_palette;
        let x360 = self.x360;
        self.bitmaps.iter().enumerate().map(move |(i, elem)| BitmapImage {
            elem,
            pixels: per_image.get(i).map_or(&[][..], |pixels| pixels.as_ref()),
            pixel_error: errors.get(i).and_then(Option::as_ref),
            mip_override: overrides.get(i).copied().flatten(),
            p8_palette,
            x360,
        })
    }

    /// The engine p8 palette this tag's palettized-normal images decode with.
    pub fn p8_palette(&self) -> P8Palette {
        self.p8_palette
    }
}

/// One `sequences[]` (or `manual_sequences[]`) element: a run of frames.
///
/// A sequence either lists `sprites`, each a rectangle on one image, or
/// leaves them out and names a run of whole images, `first_bitmap_index ..
/// first_bitmap_index + bitmap_count`. Tool writes `bitmap_count` on a sprite
/// sequence as `last page - first page`, so it is often 0 there: count the
/// sprites instead ([`Self::frame_count`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BitmapSequence {
    /// Free text no game reads. Tool names an imported sequence `import #N`;
    /// [`Self::display_name`] leaves those out.
    pub name: String,
    /// `NONE` (-1) for an empty sequence.
    pub first_bitmap_index: i16,
    pub bitmap_count: i16,
    pub sprites: Vec<BitmapSprite>,
}

impl BitmapSequence {
    /// The name, unless it is empty or the `import #N` tool gives an
    /// imported sequence.
    pub fn display_name(&self) -> Option<&str> {
        let name = self.name.trim();
        let imported = name
            .strip_prefix("import #")
            .is_some_and(|number| !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()));
        (!name.is_empty() && !imported).then_some(name)
    }

    /// How many frames the sequence steps through: its sprites, or its run
    /// of images where it has no sprites.
    pub fn frame_count(&self) -> usize {
        if self.sprites.is_empty() { self.bitmap_count.max(0) as usize } else { self.sprites.len() }
    }

    /// The image a frame of this sequence shows, as
    /// `bitmap_group_get_bitmap_index_from_sequence` (Ares
    /// `bitmaps/bitmap_group.cpp`) picks it: from the run of images when it
    /// has one, else the sprite's own image, else the frame itself. The game
    /// reads `sprites[frame]` unwrapped; here a frame past the end wraps, as
    /// its bounds lookup beside it does.
    pub fn frame_bitmap(&self, frame: usize) -> usize {
        let index = if self.bitmap_count > 0 {
            i64::from(self.first_bitmap_index) + (frame % self.bitmap_count as usize) as i64
        } else if let Some(sprite) = self.sprites.get(frame.checked_rem(self.sprites.len()).unwrap_or(0)) {
            i64::from(sprite.bitmap_index)
        } else {
            -1
        };
        if index == -1 { frame } else { index.max(0) as usize }
    }
}

/// One sprite: a rectangle on one image and the point it hangs from.
///
/// `left`, `right`, `top` and `bottom` are fractions of the image's stored
/// width and height, y down. Tool includes the group's sprite spacing on
/// every side, so a rect can overhang the image by that much; the game's
/// HUD and antennas take `sprite spacing` pixels back off each side.
///
/// In processed `sequences[]` the registration point is an offset from the
/// rect's top-left corner, in the same units (every game's `build_sprite`
/// adds it to `left`, `top`). A `manual_sequences[]` sprite is a window in
/// repeat space instead: its rect may lie outside `[0, 1]` and be mirrored.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BitmapSprite {
    pub bitmap_index: i16,
    pub left: f32,
    pub right: f32,
    pub top: f32,
    pub bottom: f32,
    pub registration_point: [f32; 2],
}

impl BitmapSprite {
    /// `[left, right, top, bottom]`.
    pub fn rect(&self) -> [f32; 4] { [self.left, self.right, self.top, self.bottom] }

    /// The registration point on the image: the rect's top-left plus the
    /// stored offset. For processed sequences only.
    pub fn registration_uv(&self) -> [f32; 2] {
        [self.left + self.registration_point[0], self.top + self.registration_point[1]]
    }

    /// The rect in pixels of an image `width` by `height`, as
    /// `[left, right, top, bottom]`. Not rounded: MCC interface sheets with
    /// non-power-of-two pages have fractional edges.
    pub fn pixel_rect(&self, width: u32, height: u32) -> [f32; 4] {
        let (w, h) = (width as f32, height as f32);
        [self.left * w, self.right * w, self.top * h, self.bottom * h]
    }
}

/// Read a `sequences[]`-shaped block of `holder`. A sprite's missing edge reads
/// as 0.
fn read_sequence_block(holder: &TagStruct<'_>, name: &str) -> Vec<BitmapSequence> {
    let Some(block) = holder.field(name).and_then(|field| field.as_block()) else { return Vec::new() };
    let side = |image: &TagStruct<'_>, name: &str| image.read_int_any(name).unwrap_or(0) as f32;
    let sizes: Vec<_> = holder.elements("bitmaps").iter().map(|image| [side(image, "width"), side(image, "height")]).collect();
    (0..block.len())
        .filter_map(|i| block.element(i))
        .map(|seq| BitmapSequence {
            name: seq.read_string("name").unwrap_or_default(),
            first_bitmap_index: seq.read_int_any("first bitmap index").unwrap_or(0) as i16,
            bitmap_count: seq.read_int_any("bitmap count").unwrap_or(0) as i16,
            sprites: seq
                .field("sprites")
                .and_then(|f| f.as_block())
                .map(|sprites| {
                    (0..sprites.len())
                        .filter_map(|j| sprites.element(j))
                        .map(|sp| {
                            if let Some(sprite) = speartest_sprite(&sp, &sizes) {
                                return sprite;
                            }
                            let reg = sp.read_point2d("registration point");
                            BitmapSprite {
                                bitmap_index: sp.read_int_any("bitmap index").unwrap_or(0) as i16,
                                left: sp.read_real("left").unwrap_or(0.0),
                                right: sp.read_real("right").unwrap_or(0.0),
                                top: sp.read_real("top").unwrap_or(0.0),
                                bottom: sp.read_real("bottom").unwrap_or(0.0),
                                registration_point: [reg.x, reg.y],
                            }
                        })
                        .collect()
                })
                .unwrap_or_default(),
        })
        .collect()
}

/// How many frames a GPU particle's frame list holds at most (H3, Reach and
/// Halo 4 `postprocess_frame_animation`).
pub const GPU_PARTICLE_MOST_FRAMES: usize = 15;

/// An image element's `type`, by option name.
fn texture_type_of(elem: &TagStruct<'_>) -> Option<BitmapType> {
    elem.read_enum_name("type").and_then(|name| BitmapType::from_schema_name(&name))
}

/// How many bytes a data field holds, those of a payload that a skim passed
/// over included: such a field reads as empty.
fn data_len(field: &TagField<'_>) -> usize {
    match field.as_data() {
        Some(bytes) if !bytes.is_empty() => bytes.len(),
        _ => field.data_at().map_or(0, |at| at.len()),
    }
}

/// The block that describes a tag's images: `bitmaps[]`, unless the PC
/// pixel data is empty and there is a `xenon bitmaps[]` (a monolithic Xbox
/// 360 tag) or there is no `bitmaps[]` at all. The flag is `true` for the
/// Xbox 360 block. [`Bitmap::new`] and [`BitmapHeader::read`] both choose
/// with this, so the two views of one tag agree on how many images it has.
fn image_block<'r>(root: &TagStruct<'r>) -> Option<(TagBlock<'r>, bool)> {
    if let Some(format) = speartest_format(root) {
        return Some((format.field("bitmaps")?.as_block()?, false));
    }
    let pc = root.field_path("bitmaps").and_then(|f| f.as_block());
    let xenon = root.field_path("xenon bitmaps").and_then(|f| f.as_block());
    let pc_pixels_empty = root
        .field_path("processed pixel data")
        .is_none_or(|field| data_len(&field) == 0);
    match (pc, xenon) {
        (_, Some(x)) if pc_pixels_empty => Some((x, true)),
        (Some(p), _) => Some((p, false)),
        (None, Some(x)) => Some((x, true)),
        (None, None) => None,
    }
}

/// The 1999 Halo CE tools keep every picture of a bitmap tag in up to five
/// forms (`formats`), each with images, sequences and pixels of its own, and
/// the game took the one its card had room for. This is the best of them: by
/// size first, then by depth. `None` for the bitmap tag of any other game.
fn speartest_format<'r>(root: &TagStruct<'r>) -> Option<TagStruct<'r>> {
    const BEST_FIRST: [&str; 5] =
        ["32-bit full-size", "16-bit full-size", "32-bit half-size", "16-bit half-size", "16-bit quarter-size"];
    let place = |format: &TagStruct<'_>| {
        let name = format.read_enum_option("format");
        BEST_FIRST.iter().position(|best| Some(*best) == name.as_deref()).unwrap_or(BEST_FIRST.len())
    };
    root.field("formats")?.as_block()?.iter().min_by_key(place)
}

/// What the 1999 Halo CE takes a pixel of a bitmap's sprites times, so that they
/// are as large in every form: the stored `scale`, or where that is 0 the
/// form's own (`blambeta.exe` 0x4028B0). `None` for the tag of another game.
pub fn speartest_sprite_scale(root: &TagStruct<'_>) -> Option<f32> {
    let format = speartest_format(root)?;
    let stored = format.read_real("scale").unwrap_or(0.0);
    if stored != 0.0 {
        return Some(stored);
    }
    Some(match format.read_enum_option("format").as_deref() {
        Some("16-bit quarter-size") => 2.0,
        Some("32-bit full-size" | "16-bit full-size") => 0.5,
        _ => 1.0,
    })
}

/// The edges and the registration point of a sprite of the 1999 Halo CE, which
/// are pixels of the image `sizes` has the size of, as shares of that image.
fn speartest_sprite(sprite: &TagStruct<'_>, sizes: &[[f32; 2]]) -> Option<BitmapSprite> {
    let Some(TagFieldData::Rectangle2d(bounds)) = sprite.field("bounds")?.value() else { return None };
    let Some(TagFieldData::Point2d(point)) = sprite.field("registration point")?.value() else { return None };
    let bitmap_index = sprite.read_int_any("bitmap index").unwrap_or(0) as i16;
    let [width, height] = usize::try_from(bitmap_index).ok().and_then(|index| sizes.get(index)).copied().unwrap_or([1.0; 2]).map(|side| side.max(1.0));
    Some(BitmapSprite {
        bitmap_index,
        left: f32::from(bounds.left) / width,
        right: f32::from(bounds.right) / width,
        top: f32::from(bounds.top) / height,
        bottom: f32::from(bounds.bottom) / height,
        registration_point: [f32::from(point.x) / width, f32::from(point.y) / height],
    })
}

/// The struct that holds a bitmap tag's images, sequences and pixels, and the
/// name of the pixels' field.
fn picture_holder<'r>(root: &TagStruct<'r>) -> (TagStruct<'r>, &'static str) {
    match speartest_format(root) {
        Some(format) => (format, "pixels"),
        None => (*root, "processed pixel data"),
    }
}

/// The schema name of an image's format. The 1999 Halo CE tools call it the
/// `encoding`, with names of their own; those no kit bitmap has and whose
/// texels were not read off the game keep their name, which no reader knows.
fn format_name_of(image: &TagStruct<'_>) -> Option<String> {
    image.read_enum_name("format").or_else(|| {
        let encoding = image.read_enum_option("encoding")?;
        Some(match encoding.as_str() {
            "8bit intensity" => "y8",
            "16bit 565" => "r5g6b5",
            "16bit 4444" => "a4r4g4b4",
            "32bit 888" => "x8r8g8b8",
            "32bit 8888" => "a8r8g8b8",
            _ => return Some(encoding),
        }.to_owned())
    })
}

/// The format an image's texels are read as. The schema spells both DXN
/// encodings `dxn`, but PC builds store signed endpoints and Xbox 360 builds
/// unsigned ones.
fn sampled_format(format: BitmapFormat, x360: bool) -> BitmapFormat {
    match format {
        BitmapFormat::Dxn if !x360 => BitmapFormat::DxnSnorm,
        other => other,
    }
}

/// Where [`Bitmap::new`] reads image pixels from, as chosen by which
/// metadata block describes the images.
enum PixelSource<'a, 'b> {
    /// PC/MCC: the shared `processed pixel data` blob.
    Pc(&'a [u8]),
    /// The 1999 Halo CE tools: the shared `pixels` blob. An image's largest
    /// level has big-endian texels, like the rest of the tag; its smaller ones
    /// are little-endian.
    BigEndian(&'a [u8]),
    /// Xbox 360: each image's own texture resource.
    Xenon(&'b X360Textures<'a>),
}

/// The two blocks of an Xbox 360 bitmap whose elements hold texture resources.
/// The `xenon processed pixel data` blob is not one of them: the game has no
/// path from an image to it.
struct X360Textures<'a> {
    /// `hardware textures[i]` belongs to image `i`.
    hardware: Option<TagBlock<'a>>,
    /// Pairs of images in one buffer, by the images' `interleaved interop`.
    interleaved: Option<TagBlock<'a>>,
}

/// One image's Xbox 360 texture.
struct X360Texture<'a> {
    /// The field that `resource` was read from.
    field: TagField<'a>,
    resource: TagResource<'a>,
    /// For one half of an interleaved pair: the other image, and which half
    /// this one is (its `interleaved texture index`, 0 or 1).
    pair: Option<(TagStruct<'a>, usize)>,
}

impl<'a> X360Textures<'a> {
    fn of(root: &TagStruct<'a>) -> Self {
        let block = |name: &str| root.field_path(name).and_then(|f| f.as_block());
        Self { hardware: block("hardware textures"), interleaved: block("interleaved hardware textures") }
    }

    /// The texture of image `index` of `images`, whose element is `elem`.
    ///
    /// On Xbox 360 the resource is the only source, as in the game's
    /// `bitmap_group_get_xenon_hardware_format` (`halo3_cache_debug.xex`
    /// 0x82C9A9B8; Ares bitmap_xenon_access_inlines.inl:59-71): an interleaved
    /// image (`more flags` "xbox360 use interleaved textures") reads
    /// `interleaved hardware textures[interleaved interop]`, sub-image
    /// `interleaved texture index`, and never `hardware textures[i]`; any other
    /// image reads `hardware textures[i]`. A missing resource is
    /// [`BitmapError::X360ResourceMissing`]; nothing falls back to slicing
    /// `xenon processed pixel data`, which the game never reads. An interleaved
    /// image is read through its pair's layout
    /// ([`xbox360::interleaved_level_offset`]); its partner is the other image
    /// of `images` with the same `interleaved interop`.
    fn texture(&self, index: usize, elem: &TagStruct<'a>, images: &TagBlock<'a>) -> Result<X360Texture<'a>, BitmapError> {
        let resource_in = |block: Option<&TagBlock<'a>>, element: usize, name: &str| {
            let field = block?.element(element)?.field(name)?;
            let resource = field.as_resource().filter(|resource| resource.exploded_payload().is_some())?;
            Some((field, resource))
        };
        let more_flags: Flags<BitmapMoreFlags, u8> = elem.flags_named("more flags").unwrap_or_default();
        if !more_flags.contains(BitmapMoreFlags::X360Interleaved) {
            let (field, resource) = resource_in(self.hardware.as_ref(), index, "texture resource")
                .ok_or(BitmapError::X360ResourceMissing { image: index, block: "hardware textures" })?;
            return Ok(X360Texture { field, resource, pair: None });
        }
        let interop = elem.read_int_any("interleaved interop").unwrap_or(-1);
        let (field, resource) = usize::try_from(interop)
            .ok()
            .and_then(|interop| resource_in(self.interleaved.as_ref(), interop, "interleaved texture resource"))
            .ok_or(BitmapError::X360ResourceMissing { image: index, block: "interleaved hardware textures" })?;
        let current = elem.read_int_any("interleaved texture index").unwrap_or(0);
        let partner = images
            .iter()
            .enumerate()
            .find(|(i, other)| {
                *i != index
                    && other.read_int_any("interleaved interop") == Some(interop)
                    && other.read_int_any("interleaved texture index").unwrap_or(0) != current
            })
            .map(|(_, other)| other)
            .ok_or(BitmapError::X360Unsupported("interleaved textures without a partner image"))?;
        Ok(X360Texture { field, resource, pair: Some((partner, usize::from(current != 0))) })
    }
}

/// Resolve image `index`'s pixel byte slice plus an optional mip-count
/// override. On X360 builds the bytes come from the image's texture resource
/// ([`X360Textures::texture`]), get detiled + byte-swapped, and the returned
/// override is the level count of the whole chain converted. On PC/MCC they're
/// sliced from the shared `processed pixel data` blob at this image's `pixels
/// offset` and no override is set.
fn resolve_image_pixels<'a>(
    index: usize,
    elem: TagStruct<'a>,
    images: &TagBlock<'a>,
    source: &PixelSource<'a, '_>,
) -> Result<(std::borrow::Cow<'a, [u8]>, Option<u32>), BitmapError> {
    use std::borrow::Cow;
    match *source {
        PixelSource::Xenon(textures) => {
            let texture = textures.texture(index, &elem, images)?;
            let (primary, secondary) = x360_buffers(&texture.resource);
            match texture.pair {
                Some((partner, current)) => convert_x360_interleaved_image(elem, partner, current, primary, secondary),
                None => convert_x360_image_full(elem, primary, secondary),
            }
            .map(|(pixels, mips)| (Cow::Owned(pixels), mips))
        }
        PixelSource::BigEndian(shared_pixels) => {
            let (pixels, mips) = resolve_image_pixels(index, elem, images, &PixelSource::Pc(shared_pixels))?;
            let Some(format) = format_name_of(&elem).and_then(|name| BitmapFormat::from_schema_name(&name)) else {
                return Ok((pixels, mips));
            };
            let side = |name: &str| elem.read_int_any(name).unwrap_or(0).max(0) as u32;
            let bytes = |levels| format.surface_bytes(side("width"), side("height"), levels) as usize;
            let mut pixels = pixels.into_owned();
            pixels.truncate(bytes(side("mipmap count") + 1));
            let largest = bytes(1).min(pixels.len());
            if let Some(largest) = pixels.get_mut(..largest) {
                endian_swap_for(format).apply(largest);
            }
            Ok((Cow::Owned(pixels), mips))
        }
        PixelSource::Pc(shared_pixels) => {
            if shared_pixels.is_empty() {
                return Ok((Cow::Borrowed(&[]), None));
            }
            let offset = elem.read_int_any("pixels offset").unwrap_or(0).max(0) as u64;
            match shared_pixels.get(offset as usize..) {
                Some(pixels) => Ok((Cow::Borrowed(pixels), None)),
                // Reported with the image's own offset and the whole blob's
                // length, which is what is wrong; measured later against the
                // empty run it would read as "0 bytes available".
                None => Err(BitmapError::PixelSliceOutOfBounds {
                    offset,
                    size: elem.read_int_any("pixels size").unwrap_or(0).max(0) as u64,
                    available: shared_pixels.len() as u64,
                }),
            }
        }
    }
}

/// How the GPU swapped this format's bytes.
///
/// As the Xenos D3D format's endian field says: 8IN16 for 16-bit and block
/// formats (every block format is a run of 16-bit words whatever its pixels
/// are), 8IN32 for 32-bit texels such as `a8r8g8b8`. A format with no
/// `block_dims_and_size` cannot be reasoned about and is left alone.
pub fn endian_swap_for(format: BitmapFormat) -> EndianSwap {
    let Some((block_width, _, bytes_per_block)) = format.block_dims_and_size() else {
        return EndianSwap::None;
    };
    if block_width > 1 {
        return EndianSwap::In16;
    }
    match bytes_per_block {
        1 => EndianSwap::None,
        4 | 12 | 16 => EndianSwap::In32,
        _ => EndianSwap::In16,
    }
}

/// Read one `xenon bitmaps[i]` element into the shape the layout rules want.
///
/// Everything is taken from the tag rather than assumed: whether the surface was
/// tiled, whether its bytes were swapped, and whether the base level was moved
/// into the high-resolution buffer are all flags the build wrote, and a Reach
/// corpus disagrees with every guess about them.
fn surface_def(elem: TagStruct<'_>) -> Result<SurfaceDef, BitmapError> {
    let format_name = elem.read_enum_name("format").ok_or(BitmapError::NotABitmapTag)?;
    let format = BitmapFormat::from_schema_name(&format_name)
        .ok_or_else(|| BitmapError::FormatNotSupported(format_name.clone()))?;
    let (block_width, block_height, bytes_per_block) = format
        .block_dims_and_size()
        .ok_or(BitmapError::FormatNotSupported(format_name))?;

    let bitmap_type = texture_type_of(&elem);
    let texture_type = if bitmap_type == Some(BitmapType::CubeMap) {
        TextureType::CubeMap
    } else if bitmap_type == Some(BitmapType::ThreeDimensional) {
        // Refused until volumes are ported: `level_data` converts one slice
        // per level, and Xenos tiles volumes with their own address function
        // (`XGAddress3DTiledOffset`, 0x831F06C8 in `halo3_cache_debug.xex`:
        // 32x32 texel tiles in groups of four slices), which the 2D detile
        // scrambles even for slice 0. A half-converted buffer would read as
        // a valid image with the wrong pixels.
        return Err(BitmapError::UnsupportedTextureType("3D texture (x360)".to_owned()));
    } else {
        TextureType::Flat
    };

    let more_flags: Flags<BitmapMoreFlags, u8> =
        elem.flags_named("more flags").unwrap_or_default();

    Ok(SurfaceDef {
        width: elem.read_int_any("width").unwrap_or(0).max(0) as u32,
        height: elem.read_int_any("height").unwrap_or(0).max(0) as u32,
        depth: (elem.read_int_any("depth").unwrap_or(1).max(1) as u32).max(1),
        texture_type,
        bits_per_pixel: bytes_per_block * 8 / (block_width * block_height),
        block_width,
        block_height,
        tiled: more_flags.contains(BitmapMoreFlags::X360Tiled),
        endian_swap: if more_flags.contains(BitmapMoreFlags::X360ByteOrder) {
            endian_swap_for(format)
        } else {
            EndianSwap::None
        },
        mipmap_count: elem.read_int_any("mipmap count").unwrap_or(0).max(0) as u32,
        // Filled in by the caller, which is the only side that can see whether
        // there is a secondary buffer at all.
        high_res_in_secondary: false,
    })
}

/// Convert an Xbox 360 image into the linear, PC-ordered pixel buffer a
/// `processed pixel data` blob holds, in the [`SubresourceOrder`] every reader
/// here expects of the image's type.
///
/// A cube map is level-major: all six faces of the base, then all six of the
/// next level, and so on. That is the order a shipped MCC cube map holds --
/// checked against the kit's own `processed pixel data`, where the first six
/// face-sized runs are the six base faces rather than one face's whole chain.
/// An array is chain-major, each layer's whole chain before the next layer's,
/// which is what the layer readers and the DDS array writer take; writing
/// arrays level-major as well left every layer after the first garbled in a
/// mipped array. For a single-layer or single-level image the two orders are
/// the same sequence.
///
/// The faces themselves are not in D3D order in the resource: Xenos exchanges
/// the second and third, so the kit's face 1 is the resource's face 2 and the
/// other way round. Measured by finding each of the kit's faces in the
/// resource, not assumed.
///
/// The two buffers are the resource's own. A hydrated monolithic resource
/// concatenates them secondary-first; [`x360_buffers`] splits them apart again.
fn convert_x360_image_full(
    elem: TagStruct<'_>,
    primary: &[u8],
    secondary: &[u8],
) -> Result<(Vec<u8>, Option<u32>), BitmapError> {
    let def = x360_surface(elem, !secondary.is_empty())?;
    convert_x360_levels(&def, |level, layer| level_data(&def, primary, secondary, level, layer))
}

/// [`convert_x360_image_full`] for one image of an interleaved pair:
/// `current` (its `interleaved texture index`, 0 or 1) picks its half,
/// `partner` is the other image.
fn convert_x360_interleaved_image(
    elem: TagStruct<'_>,
    partner: TagStruct<'_>,
    current: usize,
    primary: &[u8],
    secondary: &[u8],
) -> Result<(Vec<u8>, Option<u32>), BitmapError> {
    let def = x360_surface(elem, !secondary.is_empty())?;
    let other = x360_surface(partner, !secondary.is_empty())?;
    let pair = if current == 0 { [&def, &other] } else { [&other, &def] };
    convert_x360_levels(&def, |level, layer| {
        xbox360::interleaved_level_data(pair, current, primary, secondary, level, layer)
    })
}

/// An image's [`SurfaceDef`], refusing an empty one, with the base level in
/// the secondary buffer when the resource has one.
fn x360_surface(elem: TagStruct<'_>, has_secondary: bool) -> Result<SurfaceDef, BitmapError> {
    let mut def = surface_def(elem)?;
    if def.width == 0 || def.height == 0 {
        return Err(BitmapError::EmptySurface { width: def.width, height: def.height });
    }
    // Where the base level lives, asked of the data rather than of a flag. A
    // resource with a secondary buffer keeps its highest-resolution level there
    // and the rest of the chain in the primary one; a resource with only one
    // buffer keeps everything in it. The image's own
    // `xbox360 high resolution offset is valid` bit does not track this - it is
    // set on images with no secondary buffer at all, and trusting it reads the
    // mip chain as though it were the base.
    def.high_res_in_secondary = has_secondary;
    Ok(def)
}

/// Every level of every layer of `def`, each read by `level_data(level,
/// layer)`, in the image type's [`SubresourceOrder`].
fn convert_x360_levels(
    def: &SurfaceDef,
    level_data: impl Fn(u32, u32) -> Result<Vec<u8>, BitmapError>,
) -> Result<(Vec<u8>, Option<u32>), BitmapError> {
    let order = if def.texture_type == xbox360::TextureType::CubeMap {
        SubresourceOrder::LevelMajor
    } else {
        SubresourceOrder::ChainMajor
    };
    let mut out = Vec::new();
    for (layer, level) in order.walk(def.layer_count(), def.level_count()) {
        let data = level_data(level, xbox360::resource_layer(def.texture_type, layer))?;
        out.extend_from_slice(&data);
    }
    if out.is_empty() {
        return Err(BitmapError::EmptySurface { width: def.width, height: def.height });
    }
    Ok((out, Some(def.level_count())))
}

/// Split a hydrated resource's payload back into its primary and secondary
/// buffers.
///
/// `MonolithicCache` concatenates them secondary-first so a consumer reading
/// mip 0 first sees the high-resolution buffer; the layout rules need them
/// apart, and the xsync header says where the seam is. A resource that was
/// already exploded on disk has no seam and is all primary.
fn x360_buffers<'a>(resource: &TagResource<'a>) -> (&'a [u8], &'a [u8]) {
    let payload = resource.exploded_payload().unwrap_or(&[]);
    let (secondary, primary) = payload.split_at(x360_secondary_len(resource).min(payload.len()));
    (primary, secondary)
}

/// How many bytes at the head of a hydrated resource's payload are its
/// secondary buffer, as [`x360_buffers`] splits it. May say more than the
/// payload holds.
fn x360_secondary_len(resource: &TagResource<'_>) -> usize {
    resource.xsync_state().map_or(0, |state| state.header.optional_location_size as usize)
}

/// A bitmap tag's **color plate** — the artist's original source sheet
/// (the input Tool.exe compiled the bitmap from), recovered as straight
/// RGBA8. Distinct from the per-image `processed pixel data` (the
/// compiled game texture): the color plate is lossless ARGB regardless
/// of the final compressed format, carries the full sprite-sheet layout,
/// and re-imports directly. Present on classic CE/H2 tags (gen3+ MCC
/// tags ship with the source stripped). See [`color_plate`].
pub struct ColorPlate {
    pub width: u32,
    pub height: u32,
    /// Row-major RGBA8 (`[R, G, B, A]` per pixel), `width*height*4` bytes.
    pub rgba: Vec<u8>,
}

impl ColorPlate {
    /// Write the color plate as a Tool-importable RGBA8 TIFF (the
    /// natural source format).
    pub fn write_tiff(&self, out: &mut impl Write) -> Result<(), BitmapError> {
        tiff::write_rgba8_tiff(out, self.width, self.height, &self.rgba)
    }

    /// Write the color plate as a single-mip A8R8G8B8 DDS.
    pub fn write_dds(&self, out: &mut impl Write) -> Result<(), BitmapError> {
        let mut bgra = self.rgba.clone();
        rgba_to_bgra_in_place(&mut bgra);
        write_dds(out, BitmapFormat::A8r8g8b8, self.width, self.height, 1, false, &bgra)?;
        Ok(())
    }
}

/// Reorder memory-order RGBA8 texels to the BGRA8 a legacy A8R8G8B8 DDS
/// stores (a little-endian ARGB word).
fn rgba_to_bgra_in_place(texels: &mut [u8]) {
    for texel in texels.as_chunks_mut::<4>().0.iter_mut() {
        texel.swap(0, 2);
    }
}

/// Recover a bitmap tag's color plate, or `None` if it carries no source
/// (`compressed color plate data` empty / absent — common for tags
/// re-saved without source, and all gen3+ MCC tags).
///
/// On-disk shape (verified on CE + H2, cross-checked vs SnowyMouse's
/// `halo2-color-plate-extractor`): `compressed color plate data` is a
/// big-endian `u32` uncompressed-size prefix followed by a zlib stream
/// that inflates to `width*height` ARGB8888 pixels (little-endian
/// `0xAARRGGBB`, i.e. memory order `[B, G, R, A]`); we swap R↔B to get
/// RGBA. The fields sit at the tag root in both CE and H2.
pub fn color_plate(tag: &TagFile) -> Result<Option<ColorPlate>, BitmapError> {
    let src = tag.root();

    let Some(blob) = src.field("compressed color plate data").and_then(|f| f.as_data()) else {
        return Ok(None);
    };
    let width = src.read_int_any("color plate width").unwrap_or(0).max(0) as u32;
    let height = src.read_int_any("color plate height").unwrap_or(0).max(0) as u32;
    if blob.len() < 4 || width == 0 || height == 0 {
        return Ok(None);
    }

    let rgba = color_plate_rgba(blob, width, height)?;
    Ok(Some(ColorPlate { width, height, rgba }))
}

/// The straight RGBA8 of a compressed color plate of `width × height`.
fn color_plate_rgba(blob: &[u8], width: u32, height: u32) -> Result<Vec<u8>, BitmapError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or(BitmapError::PixelSliceOutOfBounds { offset: 0, size: u64::MAX, available: 0 })?;

    let mut rgba = inflate_color_plate(blob, expected)?;

    // Stored ARGB8888 (memory `[B, G, R, A]`) → straight RGBA8.
    for px in rgba.as_chunks_mut::<4>().0.iter_mut() {
        px.swap(0, 2);
    }
    Ok(rgba)
}

/// Inflate a color plate blob, `[big-endian u32 uncompressed size][zlib
/// stream]`, that must come to exactly `expected` bytes. The width and
/// height are shorts, so `expected` can be gigabytes: room is reserved only
/// when the stream's own size prefix agrees, and inflation stops one byte
/// past `expected`, so a stream that would inflate further (a zlib bomb) is
/// refused by the length check instead of filling memory.
fn inflate_color_plate(blob: &[u8], expected: usize) -> Result<Vec<u8>, BitmapError> {
    let (prefix, stream) = blob.split_first_chunk::<4>().ok_or(BitmapError::PixelSliceOutOfBounds {
        offset: 0,
        size: expected as u64,
        available: blob.len() as u64,
    })?;
    let declared = u32::from_be_bytes(*prefix) as usize;
    let mut rgba = Vec::with_capacity(if declared == expected { expected } else { 0 });
    ZlibDecoder::new(stream)
        .take(expected as u64 + 1)
        .read_to_end(&mut rgba)
        .map_err(BitmapError::Io)?;
    if rgba.len() != expected {
        return Err(BitmapError::PixelSliceOutOfBounds {
            offset: 0,
            size: expected as u64,
            available: rgba.len() as u64,
        });
    }
    Ok(rgba)
}

/// One element of `bitmaps[]` — metadata plus the slice of pixel
/// bytes this image owns. Pixel storage is normalized by
/// [`Bitmap::new`]: the slice always starts at this image's first
/// pixel byte, regardless of MCC vs X360 origin.
#[derive(Clone, Copy)]
pub struct BitmapImage<'a> {
    elem: TagStruct<'a>,
    pixels: &'a [u8],
    /// Why [`Bitmap::new`] could not resolve this image's pixels; `pixels`
    /// is then empty and every pixel accessor returns this instead.
    pixel_error: Option<&'a BitmapError>,
    /// `Some(n)` overrides the schema-derived mip count. Set only
    /// when [`Bitmap::new`] synthesized a mip chain shorter than
    /// what the tag declares (an X360 image's converted chain).
    mip_override: Option<u32>,
    /// Engine p8 palette to use for palettized-normal decode (from the tag).
    p8_palette: P8Palette,
    /// `true` when these pixels came from the tag's Xbox 360 side.
    /// It decides how `dxn` endpoints are read.
    x360: bool,
}

/// Where a cube stores each face of [`BitmapImage::cube_face_bytes`]'s order.
/// Each level holds all six, as `bitmap_cube_map_address` reads them, in a ring
/// around the Z-up world: `+X +Y -X -Y +Z -Z`.
const CUBE_FACE_SLOTS: [u32; 6] = [0, 2, 1, 3, 4, 5];

/// Where DirectX face `face` is stored. A face past the sixth is an error:
/// read as its own slot it would land in the next level's faces.
fn cube_face_slot(face: u32, level: u32) -> Result<u32, BitmapError> {
    CUBE_FACE_SLOTS
        .get(face as usize)
        .copied()
        .ok_or(BitmapError::NoSuchSurface { face, level })
}

/// How a multi-layer image's subresources follow one another in `processed
/// pixel data`. One order per texture type, which every reader and writer in
/// the engine uses ([`BitmapImage::subresource_order`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubresourceOrder {
    /// Each level's layers together: all faces of the base, then all faces of
    /// the next level. Cube maps, as the MCC kits store them.
    LevelMajor,
    /// Each layer's whole mip chain, then the next layer's. 2D textures and
    /// arrays.
    ChainMajor,
}

impl SubresourceOrder {
    /// Every `(layer, level)` pair in storage order.
    pub fn walk(self, layers: u32, levels: u32) -> impl Iterator<Item = (u32, u32)> {
        let (layers, levels) = (layers.max(1), levels.max(1));
        let total = layers * levels;
        (0..total).map(move |i| match self {
            Self::LevelMajor => (i % layers, i / layers),
            Self::ChainMajor => (i / levels, i % levels),
        })
    }
}

/// Where subresource `(layer, level)` starts, in bytes, in an image of
/// `format` laid out in `order`. `layer` is a storage slot (a cube's faces in
/// the game's order, not DirectX's).
#[allow(clippy::too_many_arguments)]
pub fn subresource_offset(
    format: BitmapFormat,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    order: SubresourceOrder,
    layer: u32,
    level: u32,
) -> u64 {
    let level_size = |at: u32| format.level_bytes(format::mip_extent(width, at), format::mip_extent(height, at));
    match order {
        SubresourceOrder::LevelMajor => {
            (0..level).map(|at| level_size(at) * u64::from(layers.max(1))).sum::<u64>()
                + u64::from(layer) * level_size(level)
        }
        SubresourceOrder::ChainMajor => {
            let chain: u64 = (0..levels.max(1)).map(level_size).sum();
            u64::from(layer) * chain + (0..level).map(level_size).sum::<u64>()
        }
    }
}

impl<'a> BitmapImage<'a> {
    /// This image's pixel bytes, or the error that kept [`Bitmap::new`] from
    /// resolving them.
    fn pixels(&self) -> Result<&'a [u8], BitmapError> {
        match self.pixel_error {
            Some(error) => Err(error.clone()),
            None => Ok(self.pixels),
        }
    }

    /// Base-mip width in pixels.
    pub fn width(&self) -> u32 { self.elem.read_int_any("width").unwrap_or(0).max(0) as u32 }

    /// Base-mip height in pixels.
    pub fn height(&self) -> u32 { self.elem.read_int_any("height").unwrap_or(0).max(0) as u32 }

    /// 3D-texture depth (or array layer count for arrays). Always `>= 1`.
    pub fn depth(&self) -> u32 { self.elem.read_int_any("depth").unwrap_or(1).max(1) as u32 }

    /// Total mipmap levels including the base level. The schema's
    /// `mipmap count` excludes the base, so this is `that + 1` —
    /// unless [`Bitmap::new`] overrode the count, which happens
    /// for the chain an X360 image was converted to.
    pub fn mipmap_levels(&self) -> u32 {
        if let Some(n) = self.mip_override {
            return n;
        }
        self.elem.read_int_any("mipmap count").unwrap_or(0).max(0) as u32 + 1
    }

    /// The schema's per-image format name (e.g. `"dxt5"`, `"dxn"`).
    /// h3 uses `short_enum` while reach uses `char_enum`; both map the
    /// same way through the wider enum-name reader.
    pub fn format_name(&self) -> Option<String> {
        format_name_of(&self.elem)
    }

    /// The format mapped to a known [`BitmapFormat`], if supported.
    ///
    /// The schema spells both DXN encodings `dxn`, but PC builds store
    /// signed endpoints and Xbox 360 builds store unsigned ones, so
    /// this resolves the PC spelling to [`BitmapFormat::DxnSnorm`].
    /// [`Self::format_name`] still reports what the tag says.
    pub fn format(&self) -> Result<BitmapFormat, BitmapError> {
        let name = self.format_name().ok_or(BitmapError::NotABitmapTag)?;
        let format = BitmapFormat::from_schema_name(&name)
            .ok_or(BitmapError::FormatNotSupported(name))?;
        Ok(sampled_format(format, self.x360))
    }

    /// The schema's per-image type name (e.g. `"2D texture"`, `"cube map"`).
    pub fn type_name(&self) -> Option<String> {
        self.elem.read_enum_name("type")
    }

    /// The per-image type, resolved by option name (compared without regard
    /// to case, to be safe). `None` when the field is missing or names no
    /// [`BitmapType`].
    pub fn texture_type(&self) -> Option<BitmapType> {
        texture_type_of(&self.elem)
    }

    /// The bitmap's gamma curve. Defaults to [`BitmapCurve::Unknown`]
    /// when the field is missing or out of range — the engine treats
    /// "unknown" as "use default for this format/usage" anyway.
    pub fn curve(&self) -> BitmapCurve {
        // Resolve by embedded schema name (drift-immune); fall back to
        // Unknown when the field is absent or its name doesn't resolve.
        self.elem
            .read_enum_name("curve")
            .and_then(|n| BitmapCurve::from_schema_name(&n))
            .unwrap_or(BitmapCurve::Unknown)
    }

    /// `true` for cube map textures (six 2D surfaces under one image).
    pub fn is_cube(&self) -> bool {
        self.texture_type() == Some(BitmapType::CubeMap)
    }

    /// `true` for texture arrays (`depth` layers of 2D surfaces).
    pub fn is_array(&self) -> bool {
        self.texture_type() == Some(BitmapType::Array)
    }

    /// The order this image's layers and levels follow one another in its
    /// pixel data: level-major for a cube, chain-major otherwise.
    pub fn subresource_order(&self) -> SubresourceOrder {
        if self.is_cube() {
            SubresourceOrder::LevelMajor
        } else {
            SubresourceOrder::ChainMajor
        }
    }

    /// `true` for 3D (volume) textures, `depth` slices deep.
    pub fn is_volume(&self) -> bool {
        self.texture_type() == Some(BitmapType::ThreeDimensional)
    }

    /// Number of stacked surfaces beyond the base mip chain:
    /// - 2D: 1
    /// - cube map: 6 (faces)
    /// - array: `depth` (layer count)
    /// - 3D texture: 1, because its slices are not a stack of whole chains:
    ///   each level holds its own `max(depth >> level, 1)` slices (see
    ///   [`Self::volume_level_bytes`]).
    pub fn layer_count(&self) -> u32 {
        if self.is_cube() {
            6
        } else if self.is_array() {
            self.depth()
        } else {
            1
        }
    }

    /// Byte slice covering this image's full mipmap chain across
    /// all faces / layers, and for a 3D texture every slice of every
    /// level.
    ///
    /// The slice length is computed from format + dimensions +
    /// mipmap count + layer count rather than the tag's `pixels
    /// size` field, because the size field is sometimes stale on
    /// MCC tags (e.g. inflated by 2× from an original split-resource
    /// layout). The slice starts at offset 0 of this image's
    /// per-image pixel buffer; [`Bitmap::new`] has already resolved
    /// the right base (either the shared `processed pixel data` at
    /// the image's `pixels offset`, or the hydrated per-image
    /// `texture resource`).
    pub fn pixel_bytes(&self) -> Result<&'a [u8], BitmapError> {
        let format = self.format()?;
        let expected = if self.is_volume() {
            self.volume_bytes_before(format, self.mipmap_levels()) as usize
        } else {
            let layers = self.layer_count() as u64;
            format.surface_bytes(self.width(), self.height(), self.mipmap_levels())
                .saturating_mul(layers) as usize
        };

        let pixels = self.pixels()?;
        pixels.get(..expected).ok_or(BitmapError::PixelSliceOutOfBounds {
            offset: 0,
            size: expected as u64,
            available: pixels.len() as u64,
        })
    }

    /// The top level of one cube face, `face` counted in the DirectX order
    /// `+X -X +Y -Y +Z -Z` whatever order the game stores them in.
    pub fn cube_face_bytes(&self, face: u32) -> Result<&'a [u8], BitmapError> {
        let size = self.format()?.level_bytes(self.width(), self.height());
        let slot = cube_face_slot(face, 0)?;
        self.level_bytes_at(slot as u64 * size, size)
    }

    /// One face of a cube map at mip `level`. The levels lie one after the
    /// other, with each level's six faces in [`Self::cube_face_bytes`]' order.
    pub fn cube_face_level_bytes(&self, level: u32, face: u32) -> Result<&'a [u8], BitmapError> {
        let format = self.format()?;
        if level >= self.mipmap_levels() {
            return Err(BitmapError::NoSuchSurface { face, level });
        }
        let slot = cube_face_slot(face, level)?;
        let side = format::mip_extent;
        let (width, height) = (self.width(), self.height());
        let before: u64 = (0..level)
            .map(|at| format.level_bytes(side(width, at), side(height, at)) * 6)
            .sum();
        let size = format.level_bytes(side(width, level), side(height, level));
        let offset = before + slot as u64 * size;
        let pixels = self.pixels()?;
        (offset as usize)
            .checked_add(size as usize)
            .and_then(|end| pixels.get(offset as usize..end))
            .ok_or(BitmapError::PixelSliceOutOfBounds {
                offset,
                size,
                available: pixels.len() as u64,
            })
    }

    /// One slice of a volume's top level: [`Self::volume_level_bytes`] at
    /// level 0.
    pub fn volume_slice_bytes(&self, slice: u32) -> Result<&'a [u8], BitmapError> {
        let size = self.format()?.level_bytes(self.width(), self.height());
        self.level_bytes_at(slice as u64 * size, size)
    }

    /// One slice of a volume at mip `level`.
    ///
    /// A volume is stored level-major, each level holding
    /// `max(depth >> level, 1)` slices of that level's size, as Ares'
    /// `bitmap_mipmap_calculate_pixel_count` (`bitmaps/bitmaps.cpp`) counts
    /// it: so level 1 starts after all of level 0's slices, not after one.
    pub fn volume_level_bytes(&self, level: u32, slice: u32) -> Result<&'a [u8], BitmapError> {
        let format = self.format()?;
        let side = format::mip_extent;
        if level >= self.mipmap_levels() || slice >= side(self.depth(), level) {
            return Err(BitmapError::NoSuchSurface { face: slice, level });
        }
        let size = format.level_bytes(side(self.width(), level), side(self.height(), level));
        let offset = self.volume_bytes_before(format, level) + u64::from(slice) * size;
        let pixels = self.pixels()?;
        (offset as usize)
            .checked_add(size as usize)
            .and_then(|end| pixels.get(offset as usize..end))
            .ok_or(BitmapError::PixelSliceOutOfBounds { offset, size, available: pixels.len() as u64 })
    }

    /// The bytes a volume's levels below `level` take, every slice of each.
    fn volume_bytes_before(&self, format: BitmapFormat, level: u32) -> u64 {
        let side = format::mip_extent;
        let (width, height, depth) = (self.width(), self.height(), self.depth());
        (0..level)
            .map(|at| format.level_bytes(side(width, at), side(height, at)).saturating_mul(u64::from(side(depth, at))))
            .fold(0u64, u64::saturating_add)
    }

    /// `size` bytes (a top level's worth) at `offset` into this image's pixels.
    fn level_bytes_at(&self, offset: u64, size: u64) -> Result<&'a [u8], BitmapError> {
        let pixels = self.pixels()?;
        (offset as usize)
            .checked_add(size as usize)
            .and_then(|end| pixels.get(offset as usize..end))
            .ok_or(BitmapError::PixelSliceOutOfBounds {
                offset,
                size,
                available: pixels.len() as u64,
            })
    }

    /// Write a DDS file representing this image. Picks the legacy
    /// DDS pixelformat when possible; falls back to the DXT10
    /// extension when the format or type requires it (texture
    /// arrays, or formats with no legacy fourcc / pixelformat).
    /// Halo-specific decoder-only formats (`dxn_mono_alpha`, `ctx1`,
    /// the `dxt3a*` family, `dxt5nm`, …) are CPU-decompressed to
    /// A8R8G8B8 first, then routed through the normal DDS writer.
    pub fn write_dds(&self, out: &mut impl Write) -> Result<(), BitmapError> {
        let format = self.format()?;
        let type_name = self.type_name();
        let is_cube = self.is_cube();
        let is_array = self.is_array();
        // 3D textures are read per slice (`volume_slice_bytes`) but not
        // exported: their layer / depth semantics need a different writer
        // path, so they are refused here.
        // No type field at all reads as 2D; a type that names something
        // else is refused below.
        let is_2d = type_name.is_none() || self.texture_type() == Some(BitmapType::TwoDimensional);
        if !is_cube && !is_array && !is_2d {
            return Err(BitmapError::UnsupportedTextureType(type_name.unwrap_or_default()));
        }
        let chains;
        let bytes = if is_cube {
            chains = self.cube_face_chains(format)?;
            &chains
        } else {
            self.pixel_bytes()?
        };

        // A format the chosen header cannot name gets decoded to RGBA8 per
        // mip-and-face, then written as A8R8G8B8. So do DXT10-only formats
        // laid out as a cube map, which the DXT10 writer can't express yet.
        let dx10 = is_array || format.requires_dxt10();
        if needs_decode_for_dds(format, dx10) || (is_cube && format.requires_dxt10()) {
            // The decoder yields memory-order RGBA, and the A8R8G8B8 header
            // (and its DX10 `B8G8R8A8` twin) declares BGRA: without the swap
            // every decoded DDS had red and blue exchanged.
            let mut decoded = self.decode_all_to_rgba8(format, bytes)?;
            rgba_to_bgra_in_place(&mut decoded);
            return self.write_dds_with_format(
                out, BitmapFormat::A8r8g8b8, &decoded, is_cube, is_array,
            );
        }

        self.write_dds_with_format(out, format, bytes, is_cube, is_array)
    }

    /// A cube's pixels as a DDS holds them: each face's whole chain in the
    /// DirectX order, where the tag keeps each level's six faces together.
    fn cube_face_chains(&self, format: BitmapFormat) -> Result<Vec<u8>, BitmapError> {
        let pixels = self.pixel_bytes()?;
        let mut chains = Vec::with_capacity(pixels.len());
        let (width, height, levels) = (self.width(), self.height(), self.mipmap_levels());
        for slot in CUBE_FACE_SLOTS {
            let mut level_start = 0;
            for level in 0..levels {
                let side = |side: u32| format::mip_extent(side, level);
                let size = format.level_bytes(side(width), side(height)) as usize;
                let face_start = level_start + slot as usize * size;
                chains.extend_from_slice(crate::io::slice::bytes(pixels, face_start, size)?);
                level_start += size * CUBE_FACE_SLOTS.len();
            }
        }
        Ok(chains)
    }

    /// Decode every mip of every face/layer to RGBA8, concatenated in
    /// the same `[face0_mips ... faceN_mips]` order the original
    /// bytes were laid out. Used to substitute A8R8G8B8 for formats
    /// that have no native DDS pixelformat.
    fn decode_all_to_rgba8(
        &self,
        format: BitmapFormat,
        bytes: &[u8],
    ) -> Result<Vec<u8>, BitmapError> {
        let width = self.width();
        let height = self.height();
        let levels = self.mipmap_levels();
        let layers = self.layer_count();
        // Each face's mip chain is the surface-bytes count for the
        // source format; the decoded chain (RGBA8) has the same mip
        // count and dimensions but a different per-pixel byte count.
        let face_src_bytes = format.surface_bytes(width, height, levels) as usize;
        let mut out: Vec<u8> = Vec::new();
        for face in 0..layers as usize {
            let face_start = face * face_src_bytes;
            let mut cursor = face_start;
            for level in 0..levels {
                let w = format::mip_extent(width, level);
                let h = format::mip_extent(height, level);
                let level_size = format.level_bytes(w, h) as usize;
                let level = crate::io::slice::bytes(bytes, cursor, level_size)?;
                let decoded = decode::decode_to_rgba8(format, w, h, level, self.p8_palette)?;
                out.extend_from_slice(&decoded);
                cursor += level_size;
            }
        }
        Ok(out)
    }

    /// Write this image as a Tool-importable RGBA8 TIFF of mip 0.
    /// Decodes the source format to straight-RGBA8 first; HDR formats
    /// are clamped to `[0, 1]`, signed-normalmap formats are biased into
    /// the unsigned range. Cube maps are laid out as a cross and arrays
    /// as a strip; a 3D texture returns
    /// [`BitmapError::TiffLayoutDeferred`].
    pub fn write_tiff(&self, out: &mut impl Write) -> Result<(), BitmapError> {
        tiff::write_image_tiff(self, out)
    }

    fn write_dds_with_format(
        &self,
        out: &mut impl Write,
        format: BitmapFormat,
        bytes: &[u8],
        is_cube: bool,
        is_array: bool,
    ) -> Result<(), BitmapError> {
        let needs_dx10 = is_array || format.requires_dxt10();
        if needs_dx10 {
            // `write_dds` decodes a cube whose format needs the DXT10
            // header before it gets here, and a type is never both cube
            // and array, so a DXT10 cube cannot arrive.
            debug_assert!(!is_cube, "a DXT10 cube map reached the DXT10 writer");
            let layers = if is_array { self.layer_count() } else { 1 };
            write_dds_dx10(out, format, self.width(), self.height(), self.mipmap_levels(), layers, bytes)?;
        } else {
            write_dds(out, format, self.width(), self.height(), self.mipmap_levels(), is_cube, bytes)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zlib_blob(declared: u32, payload: &[u8]) -> Vec<u8> {
        let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(payload).unwrap();
        let mut blob = declared.to_be_bytes().to_vec();
        blob.extend_from_slice(&encoder.finish().unwrap());
        blob
    }

    #[test]
    fn a_seventh_cube_face_is_an_error_not_the_next_level() {
        assert_eq!(cube_face_slot(2, 0).unwrap(), 1);
        assert!(matches!(cube_face_slot(6, 1), Err(BitmapError::NoSuchSurface { face: 6, level: 1 })));
    }

    #[test]
    fn a_color_plate_that_inflates_past_its_size_is_refused_without_inflating_it_all() {
        assert_eq!(inflate_color_plate(&zlib_blob(8, &[7; 8]), 8).unwrap(), [7; 8]);
        // A megabyte of zeros where 8 bytes were promised stops at 9.
        let err = inflate_color_plate(&zlib_blob(8, &vec![0; 1 << 20]), 8).unwrap_err();
        assert!(
            matches!(err, BitmapError::PixelSliceOutOfBounds { size: 8, available: 9, .. }),
            "{err:?}"
        );
        assert!(inflate_color_plate(&[0, 0], 8).is_err());
    }

    /// A usage the tag names reads as that usage; a value past the option
    /// list reads as `None`, not as the default usage.
    #[test]
    fn an_unknown_usage_reads_as_none_not_the_default() {
        use crate::tag_files::tag_fields::TagFieldData;
        let mut tag = h3_bitmap(&[], &[]);
        let header = BitmapHeader::read(&tag.root(), PixelId(0)).unwrap();
        assert!(header.usage.is_some());
        assert!(header.force_format.is_some());
        tag.root_mut().field_mut("Usage").unwrap().set(TagFieldData::LongEnum { value: 999, name: None }).unwrap();
        assert_eq!(BitmapHeader::read(&tag.root(), PixelId(0)).unwrap().usage, None);
    }

    /// A Halo 3 bitmap tag holding `blob` as its pixel data and one `a8`
    /// image per `(type option, width, height, depth, mipmap count, pixels
    /// offset)`. Type option 0 is `2D texture`, 1 `3D texture`.
    fn h3_bitmap(blob: &[u8], images: &[(i16, i16, i16, i8, i8, i32)]) -> TagFile {
        use crate::tag_files::tag_fields::TagFieldData;
        let mut tag = TagFile::new(crate::test_kits::definition("halo3_mcc/bitmap.json")).unwrap();
        {
            let mut root = tag.root_mut();
            root.field_mut("processed pixel data").unwrap().set(TagFieldData::Data(blob.to_vec())).unwrap();
            let mut field = root.field_mut("bitmaps").unwrap();
            let mut block = field.as_block_mut().unwrap();
            for &(kind, width, height, depth, mips, offset) in images {
                let i = block.add_element();
                let mut e = block.element_mut(i).unwrap();
                e.field_mut("type").unwrap().set(TagFieldData::ShortEnum { value: kind, name: None }).unwrap();
                e.field_mut("width").unwrap().set(TagFieldData::ShortInteger(width)).unwrap();
                e.field_mut("height").unwrap().set(TagFieldData::ShortInteger(height)).unwrap();
                e.field_mut("depth").unwrap().set(TagFieldData::CharInteger(depth)).unwrap();
                e.field_mut("mipmap count").unwrap().set(TagFieldData::CharInteger(mips)).unwrap();
                e.field_mut("pixels offset").unwrap().set(TagFieldData::LongInteger(offset)).unwrap();
            }
        }
        tag
    }

    /// An image whose offset runs past the pixel blob fails alone, and says
    /// where it pointed and how long the blob is; the image beside it reads.
    #[test]
    fn an_image_past_the_pixel_blob_fails_alone_with_its_own_offset() {
        let tag = h3_bitmap(&[7; 8], &[(0, 2, 2, 1, 0, 0), (0, 2, 2, 1, 0, 1000)]);
        let bitmap = Bitmap::new(&tag).unwrap();
        assert_eq!(bitmap.image(0).unwrap().pixel_bytes().unwrap(), &[7; 4]);
        let Err(error) = bitmap.image(1).unwrap().pixel_bytes() else {
            panic!("an image past the blob read");
        };
        assert!(
            matches!(error, BitmapError::PixelSliceOutOfBounds { offset: 1000, available: 8, .. }),
            "{error:?}"
        );
    }

    /// When every image fails, the tag's error is the first image's, not a
    /// claim that the tag is not a bitmap.
    #[test]
    fn a_bitmap_whose_every_image_fails_reports_the_first_images_error() {
        let tag = h3_bitmap(&[7; 8], &[(0, 2, 2, 1, 0, 500)]);
        let Err(error) = Bitmap::new(&tag) else { panic!("a bitmap with no readable image wrapped") };
        assert!(matches!(error, BitmapError::PixelSliceOutOfBounds { offset: 500, .. }), "{error:?}");
    }

    /// An Xbox 360 image with no resource payload, whose pixels sit tiled in
    /// `xenon processed pixel data`, is refused as missing its resource (the
    /// game has no path to the inline blob) rather than handed out as linear
    /// pixels (E06-S1-03).
    #[test]
    fn inline_xenon_pixels_are_refused_rather_than_read_as_linear() {
        use crate::tag_files::tag_fields::TagFieldData;
        let mut tag = h3_bitmap(&[], &[]);
        {
            let mut root = tag.root_mut();
            root.field_mut("xenon processed pixel data").unwrap().set(TagFieldData::Data(vec![1; 16])).unwrap();
            let mut field = root.field_mut("xenon bitmaps").unwrap();
            let mut block = field.as_block_mut().unwrap();
            let i = block.add_element();
            let mut e = block.element_mut(i).unwrap();
            e.field_mut("width").unwrap().set(TagFieldData::ShortInteger(4)).unwrap();
            e.field_mut("height").unwrap().set(TagFieldData::ShortInteger(4)).unwrap();
        }
        let Err(error) = Bitmap::new(&tag) else { panic!("tiled inline pixels wrapped as linear") };
        assert!(
            matches!(error, BitmapError::X360ResourceMissing { image: 0, block: "hardware textures" }),
            "{error:?}"
        );
    }

    /// An interleaved Xbox 360 image reads its pair from `interleaved
    /// hardware textures`, never `hardware textures[i]`: with no pair
    /// there, its resource is missing (E06-S2-01).
    #[test]
    fn an_interleaved_image_reads_only_its_interleaved_pair() {
        use crate::tag_files::tag_fields::TagFieldData;
        let mut tag = h3_bitmap(&[], &[]);
        {
            let mut root = tag.root_mut();
            let mut field = root.field_mut("xenon bitmaps").unwrap();
            let mut block = field.as_block_mut().unwrap();
            let i = block.add_element();
            let mut e = block.element_mut(i).unwrap();
            e.field_mut("width").unwrap().set(TagFieldData::ShortInteger(4)).unwrap();
            e.field_mut("height").unwrap().set(TagFieldData::ShortInteger(4)).unwrap();
            let interleaved = 1u8 << BitmapMoreFlags::X360Interleaved as u8;
            e.field_mut("more flags").unwrap().set(TagFieldData::ByteFlags { value: interleaved, names: Vec::new() }).unwrap();
            e.field_mut("interleaved interop").unwrap().set(TagFieldData::CharBlockIndex(0)).unwrap();
        }
        let Err(error) = Bitmap::new(&tag) else { panic!("an interleaved image with no pair wrapped") };
        assert!(
            matches!(error, BitmapError::X360ResourceMissing { image: 0, block: "interleaved hardware textures" }),
            "{error:?}"
        );
    }

    /// The image type resolves by option name to the typed [`BitmapType`],
    /// and the shape tests read it.
    #[test]
    fn the_image_type_resolves_by_option_name() {
        let tag = h3_bitmap(&[0; 64], &[(0, 2, 2, 1, 0, 0), (1, 2, 2, 2, 0, 0), (2, 1, 1, 1, 0, 0), (3, 2, 2, 2, 0, 0)]);
        let bitmap = Bitmap::new(&tag).unwrap();
        let kinds: Vec<Option<BitmapType>> = (0..4).map(|i| bitmap.image(i).unwrap().texture_type()).collect();
        assert_eq!(
            kinds,
            [
                Some(BitmapType::TwoDimensional),
                Some(BitmapType::ThreeDimensional),
                Some(BitmapType::CubeMap),
                Some(BitmapType::Array),
            ]
        );
        assert!(bitmap.image(2).unwrap().is_cube() && !bitmap.image(2).unwrap().is_array());
        assert!(bitmap.image(3).unwrap().is_array() && bitmap.image(1).unwrap().is_volume());
    }

    /// The header names each image's own bytes, cut to a level or to its first
    /// face, layer or slice, and an image that reaches past the blob fails
    /// alone.
    #[test]
    fn a_header_names_the_bytes_of_each_images_levels() {
        // a8 images of 4x4 with one mip: flat 20 bytes, volume of two slices
        // 32 + 4, cube 96 + 24, array of three 60.
        let images = [(0, 4, 4, 1, 1, 0), (1, 4, 4, 2, 1, 20), (2, 4, 4, 1, 1, 56), (3, 4, 4, 3, 1, 176), (0, 4, 4, 1, 1, 220)];
        let tag = h3_bitmap(&[0; 236], &images);
        let header = BitmapHeader::read(&tag.root(), PixelId(0)).unwrap();
        let sizes = |image| header.levels(image).iter().map(|level| (level.at.len(), level.layers, level.depth)).collect::<Vec<_>>();
        assert_eq!(sizes(0), [(16, 1, 1), (4, 1, 1)]);
        assert_eq!(sizes(1), [(32, 1, 2), (4, 1, 1)]);
        assert_eq!(sizes(2), [(96, 6, 1), (24, 6, 1)]);
        // The layers lie 20 bytes apart: two whole chains and the last level.
        assert_eq!(sizes(3), [(56, 3, 1), (44, 3, 1)]);
        assert!(matches!(header.images[4].pixels, Err(BitmapFault::TooShort)));
        for image in 0..4 {
            let level = header.level_covering(image, 2).unwrap();
            assert_eq!((level.level, level.width, level.at.len(), level.layers, level.depth), (1, 2, 4, 1, 1));
            assert_eq!(header.level_covering(image, 3).unwrap().at.len(), 16);
        }
    }

    /// A tag whose `bitmaps[]` block is empty is an empty bitmap, so callers
    /// can say it has no images.
    #[test]
    fn a_bitmap_with_no_images_wraps_as_empty() {
        let tag = h3_bitmap(&[], &[]);
        let bitmap = Bitmap::new(&tag).unwrap();
        assert!(bitmap.is_empty());
        assert!(bitmap.image(0).is_none());
    }

    /// A mipped volume holds every slice of a level before the next level,
    /// so level 1 starts after all four base slices and the chain is sized
    /// with every slice of every level.
    #[test]
    fn a_volume_level_starts_after_every_slice_of_the_level_above() {
        // 4x4x4 a8, one mip: level 0 is 4 slices of 16 bytes, level 1 is 2
        // slices of 4 bytes; 72 bytes in all.
        let blob: Vec<u8> = (0..72).collect();
        let tag = h3_bitmap(&blob, &[(1, 4, 4, 4, 1, 0)]);
        let bitmap = Bitmap::new(&tag).unwrap();
        let image = bitmap.image(0).unwrap();
        assert!(image.is_volume());
        assert_eq!(image.pixel_bytes().unwrap().len(), 72);
        assert_eq!(image.volume_slice_bytes(3).unwrap(), &blob[48..64]);
        assert_eq!(image.volume_level_bytes(1, 0).unwrap(), &blob[64..68]);
        assert_eq!(image.volume_level_bytes(1, 1).unwrap(), &blob[68..72]);
        assert!(matches!(image.volume_level_bytes(1, 2), Err(BitmapError::NoSuchSurface { face: 2, level: 1 })));
    }

    /// What the DDS decode fallback writes under an A8R8G8B8 header: the
    /// decoder's RGBA as BGRA, so a pure-red texel stays red in a viewer.
    #[test]
    fn decoded_rgba_is_reordered_to_the_bgra_a8r8g8b8_declares() {
        let mut texels = vec![0xFF, 0x10, 0x00, 0x80, 0x01, 0x02, 0x03, 0x04];
        rgba_to_bgra_in_place(&mut texels);
        assert_eq!(texels, [0x00, 0x10, 0xFF, 0x80, 0x03, 0x02, 0x01, 0x04]);
    }
}

#[cfg(test)]
mod never_panics_on_data {
    /// Product code in this module reports malformed data instead of ending
    /// the process; a site data cannot reach carries a `data-invariant:` note.
    #[test]
    fn nothing_in_this_module_panics_on_data() {
        crate::panic_scan::assert_module_never_panics(env!("CARGO_MANIFEST_DIR"), "bitmap", 8);
    }
}
