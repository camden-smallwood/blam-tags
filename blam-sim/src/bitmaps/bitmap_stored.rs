//! A bitmap image as stored: format, kind, dimensions, mips, subresource
//! order and bytes, for a renderer to upload as is. No decode. Owned by
//! package E-B.
//!
//! The bytes are [`BitmapImage::pixel_bytes`](blam_tags::bitmap::BitmapImage::pixel_bytes):
//! the image's whole chain, every layer and level, sized from its format and
//! dimensions rather than its `pixels size` field (stale on some MCC tags).
//! The lightmaps the preview uploads this way are Halo 3's BC3 arrays (depth
//! 8 and 2, no mips), Reach's DXN + BC3 array pair, Halo 4's arrays, Halo 2's
//! `a8r8g8b8` pages and Halo CE's `r5g6b5` pages (1-h3 §3.9, 1-reach §3.2,
//! 1-h4 §3.6, 1-h2 §3.4, 1-ce §3.1).
//!
//! Beside them, what every decode of a game bitmap registers of where it came
//! from: the levels the bitmap stores past the decode (MIP-RULE), and its
//! blocks as stored ([`StoredBlocks`]), found again by the decode's texels.

use std::sync::Arc;

use blam_tags::TagFile;
use blam_tags::bitmap::{Bitmap, BitmapDefinition, BitmapError, BitmapFormat, BitmapType, SubresourceOrder};

use crate::bitmaps::bitmap_images::{Image, ImageTexels};
use crate::bitmaps::bitmap_texels::TextureImage;
use crate::tag_files::tag_loader::{TagLoader, TagReread};

/// One image of a bitmap tag, its pixels as stored.
#[derive(Debug, Clone)]
pub struct StoredBitmap {
    pub format: BitmapFormat,
    pub kind: BitmapType,
    pub width: u32,
    pub height: u32,
    /// Depth for a 3D texture, faces for a cube map, layers for an array.
    pub depth: u32,
    pub mips: u32,
    pub order: SubresourceOrder,
    pub bytes: Vec<u8>,
    /// The tag's own `pixels size` for the image, when it has one: what the
    /// tag claims beside what the format computes.
    pub declared_size: Option<u32>,
}

impl StoredBitmap {
    /// The bytes the format, dimensions, mips and layers call for.
    pub fn computed_size(&self) -> u64 {
        let layers = match self.kind {
            BitmapType::CubeMap => 6,
            BitmapType::Array => self.depth.max(1),
            _ => 1,
        };
        match self.kind {
            BitmapType::ThreeDimensional => (0..self.mips.max(1))
                .map(|level| {
                    let side = |v: u32| (v >> level).max(1);
                    self.format.level_bytes(side(self.width), side(self.height)) * u64::from(side(self.depth))
                })
                .sum(),
            _ => self.format.surface_bytes(self.width, self.height, self.mips) * u64::from(layers),
        }
    }
}

/// Image `image` of a bitmap tag, its bytes as stored. An index past the
/// tag's images is [`BitmapError::NoSuchSurface`] with the index as `face`.
pub fn stored_bitmap(tag: &TagFile, image: usize) -> Result<StoredBitmap, BitmapError> {
    let bitmap = Bitmap::new(tag)?;
    let img = bitmap.image(image).ok_or(BitmapError::NoSuchSurface { face: image as u32, level: 0 })?;
    let kind = img.texture_type().unwrap_or_default();
    let bytes = img.pixel_bytes()?.to_vec();
    let declared_size = BitmapDefinition::from_tag(tag).images.get(image).and_then(|d| u32::try_from(d.pixels_size).ok());
    Ok(StoredBitmap {
        format: img.format()?,
        kind,
        width: img.width(),
        height: img.height(),
        depth: match kind {
            BitmapType::CubeMap => 6,
            _ => img.depth(),
        },
        mips: img.mipmap_levels(),
        order: img.subresource_order(),
        bytes,
        declared_size,
    })
}

/// MIP-RULE: the levels image `index` of `tag` stores past `image` (its
/// decode), as the game uploads them. No engine generates mips at runtime:
/// every bitmap texture is created at `mipmap count + 1` levels from the
/// bitmap's own pixel data (Ares `allocate_2d/cube/volume_texture`,
/// `rasterizer_textures_cache.cpp`; Reach X360 0x826ACBB0; Halo 4 X360
/// 0x83B00698; Halo 2 MCC 0x90AEE0; Halo CE's classic path
/// `hcex_tex_2d_copytohw` 0x823F0478, `pctCreate(.., mipmap count + 1)`),
/// so a bitmap built without mips is one level, sampled at level 0 at any
/// distance.
///
/// Empty for `mipmap count` 0. A flat decoded below its tag's size
/// (`decode_thumbnail` takes the largest level within `MAX_TEXTURE_EDGE`)
/// continues from the level it is. A level that does not decode at its
/// size ends the levels there: the ones before it are still the game's,
/// and a generated chain never is. Empty where the stored levels cannot
/// continue `image` at all (a cube or volume not at its tag's size, a
/// texture array, whose layers' chains a volume cannot hold).
pub fn bitmap_stored_levels(
    tag: &blam_tags::TagFile,
    index: usize,
    image: &Image,
) -> Arc<[Image]> {
    let levels = || -> Option<Vec<Image>> {
        let bitmap = blam_tags::bitmap::Bitmap::new(tag).ok()?;
        let stored = bitmap.image(index)?;
        let (width, height, levels) = (stored.width(), stored.height(), stored.mipmap_levels().max(1));
        let side = |size: u32, level: u32| (size >> level).max(1) as usize;
        Some(match image {
            Image::Flat(top) if !stored.is_cube() && !stored.is_volume() && !stored.is_array() => {
                let first = (0..levels).find(|&level| side(width, level) == top.width && side(height, level) == top.height)?;
                (first + 1..levels)
                    .map_while(|level| {
                        let data = blam_tags::bitmap::level::decoded_bitmap_level(tag, index, level as usize).ok()?;
                        let (width, height) = (side(width, level), side(height, level));
                        let texels = width * height * 4;
                        let fits = data.width as usize == width && data.height as usize == height && data.rgba.len() >= texels;
                        fits.then(|| {
                            let mut rgba = data.rgba;
                            rgba.truncate(texels);
                            Image::Flat(TextureImage {
                                rgba: Arc::new(rgba.into()),
                                width,
                                height,
                                repeat_x: top.repeat_x,
                                repeat_y: top.repeat_y,
                                scale: top.scale,
                            })
                        })
                    })
                    .collect()
            }
            Image::Cube { size, .. } if stored.is_cube() && *size == width as usize => {
                let format = stored.format().ok()?;
                (1..levels)
                    .map_while(|level| {
                        let edge = side(width, level);
                        let face = |face: u32| {
                            let data = stored.cube_face_level_bytes(level, face).ok()?;
                            blam_tags::bitmap::decode::decode_to_rgba8(format, edge as u32, edge as u32, data, bitmap.p8_palette()).ok()
                        };
                        let faces = [face(0)?, face(1)?, face(2)?, face(3)?, face(4)?, face(5)?];
                        Some(Image::cube_of(edge, faces))
                    })
                    .collect()
            }
            // A volume's levels lie level-major, each its slices one after
            // another (`volume_level_bytes`).
            Image::Volume { width: top_width, height: top_height, depth: top_depth, .. }
                if stored.is_volume()
                    && *top_width == width as usize
                    && *top_height == height as usize
                    && *top_depth == stored.depth() as usize =>
            {
                let format = stored.format().ok()?;
                let depth = stored.depth();
                (1..levels)
                    .map_while(|level| {
                        let (width, height, depth) = (side(width, level), side(height, level), side(depth, level));
                        let mut rgba = Vec::with_capacity(width * height * depth * 4);
                        for slice in 0..depth as u32 {
                            let data = stored.volume_level_bytes(level, slice).ok()?;
                            rgba.extend(blam_tags::bitmap::decode::decode_to_rgba8(format, width as u32, height as u32, data, bitmap.p8_palette()).ok()?);
                        }
                        Some(Image::volume_of(width, height, depth, rgba))
                    })
                    .collect()
            }
            _ => Vec::new(),
        })
    };
    levels().unwrap_or_default().into()
}

/// What [`stored_levels`] keys an image's levels by: a flat's shared texels
/// (which every clone of its `TextureImage` keeps, as the slot maps clone
/// it), or a cube's or volume's own `Arc`. The `Weak` keeps the allocation,
/// so its address names no other image while the entry lives.
enum LevelsHolder {
    Flat(std::sync::Weak<crate::bitmaps::bitmap_texels::Texels>),
    Whole(std::sync::Weak<Image>),
}

impl LevelsHolder {
    fn alive(&self) -> bool {
        match self {
            Self::Flat(weak) => weak.strong_count() > 0,
            Self::Whole(weak) => weak.strong_count() > 0,
        }
    }
}

/// Every decoded game bitmap's stored levels, by [`LevelsHolder`] address,
/// and the size the table had when its dead entries were last dropped.
type LevelsTable = (std::collections::HashMap<usize, (LevelsHolder, Arc<[Image]>)>, usize);

static STORED_LEVELS: std::sync::LazyLock<std::sync::Mutex<LevelsTable>> = std::sync::LazyLock::new(Default::default);

fn register_levels(key: usize, holder: LevelsHolder, levels: Arc<[Image]>) {
    let Ok(mut table) = STORED_LEVELS.lock() else {
        return;
    };
    let (entries, pruned) = &mut *table;
    // Images dropped since (a load replaced) give up their levels, at most
    // once each time the table doubles.
    if entries.len() >= (*pruned * 2).max(256) {
        entries.retain(|_, (holder, _)| holder.alive());
        *pruned = entries.len();
    }
    entries.insert(key, (holder, levels));
}

/// Register `levels` as what a flat decode whose texels are `rgba` stores.
pub fn register_flat_levels(rgba: &Arc<crate::bitmaps::bitmap_texels::Texels>, levels: Arc<[Image]>) {
    register_levels(Arc::as_ptr(rgba) as usize, LevelsHolder::Flat(Arc::downgrade(rgba)), levels);
}

/// Register `levels` as what `image` (a cube or volume decode) stores.
pub fn register_whole_levels(image: &Arc<Image>, levels: Arc<[Image]>) {
    register_levels(Arc::as_ptr(image) as usize, LevelsHolder::Whole(Arc::downgrade(image)), levels);
}

/// MIP-RULE: the levels the game bitmap `image` was decoded from stores past
/// it ([`bitmap_stored_levels`]), wherever the decode has gone since:
/// `None` for an image no bitmap decode registered (the UI's, the grid's,
/// a generated or recolored map), which keeps a generated chain. A flat is
/// found by its texels (any `TextureImage` sharing them); a cube or volume
/// only through the `Arc` [`crate::bitmaps::bitmap_images::decode_game_image`] made (a `&Image` borrowed
/// from it), so a copy of one is not found.
pub fn stored_levels(image: &Image) -> Option<Arc<[Image]>> {
    let (key, flat) = match image {
        Image::Flat(flat) => (Arc::as_ptr(&flat.rgba) as usize, true),
        _ => (std::ptr::from_ref(image) as usize, false),
    };
    let table = STORED_LEVELS.lock().ok()?;
    let (holder, levels) = table.0.get(&key)?;
    let matches = match holder {
        LevelsHolder::Flat(_) => flat,
        LevelsHolder::Whole(_) => !flat,
    };
    (matches && holder.alive()).then(|| Arc::clone(levels))
}


/// A game bitmap's image as the tag stores it, at its own size with every
/// stored level, and how it goes up. Every engine creates its textures from
/// these levels as they are (`c_rasterizer_texture_ref::allocate`; Halo 4
/// MCC `0x1408D93B0`; Halo 2 MCC 0x90AEE0; Halo CE `hcex_tex_2d_copytohw`
/// 0x823F0478), at full size: the decode a preview keeps is cut to
/// `MAX_TEXTURE_EDGE`, half the game's resolution on a 2048 map
/// (H4-WARTHOG: the storm warthog's normal map drawn blurred under its
/// sharp ×20 detail normal). Only where it is found and the shape is read
/// here; the bytes are read again from the tags when the texture is made,
/// so no copy stays in memory.
pub struct StoredBlocks {
    /// What the blocks are read again through when the texture is made.
    pub reread: TagReread,
    pub path: String,
    pub index: usize,
    /// As the bitmap resolves it: the PC's signed `dxn` is `DxnSnorm`.
    pub format: blam_tags::bitmap::BitmapFormat,
    pub cube: bool,
    /// A volume's slices at its top; `None` for a flat or a cube.
    pub depth: Option<u32>,
    /// A texture array's layers; `None` for any other shape.
    pub array: Option<u32>,
    pub width: u32,
    pub height: u32,
    /// Levels including the top.
    pub mips: u32,
    pub order: blam_tags::bitmap::SubresourceOrder,
    pub view: BlocksView,
}

impl std::fmt::Debug for StoredBlocks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoredBlocks")
            .field("path", &self.path)
            .field("index", &self.index)
            .field("format", &self.format)
            .field("size", &[self.width, self.height])
            .field("mips", &self.mips)
            .field("view", &self.view)
            .finish()
    }
}

impl PartialEq for StoredBlocks {
    /// The same image of the same bitmap, read the same way.
    fn eq(&self, other: &Self) -> bool {
        (&self.path, self.index, self.format, self.view) == (&other.path, other.index, other.format, other.view)
    }
}

/// How [`StoredBlocks`] reach the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlocksView {
    /// The blocks as stored (`upload_texture`, which decodes them itself on
    /// a device that cannot sample the format), sRGB through the twin.
    Native { srgb: bool },
    /// A format no GPU reads as the decode means it (palettized with its
    /// game's palette, packed, recolor-free single channels, signed packed
    /// texels): each stored level decoded on the CPU when the texture is
    /// made, to texels as the decode's.
    Decoded(ImageTexels),
}


impl StoredBlocks {
    /// These blocks read as `texels` mean them, as a binding asks: natively
    /// where the GPU reads them so ([`reads_as_stored`]), else decoded to
    /// those texels when made. A decode bound under its own texels meant
    /// the same thing of the same bitmap, at its capped size.
    pub fn viewed_as(&self, texels: ImageTexels) -> Self {
        // `BABOON_STORED_BLOCKS=decoded`: the same levels decoded on the
        // CPU, to tell the hardware's BC rounding (up to 2/255 against
        // `bcdec_rs`) from anything else a gate sees.
        static DECODED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("BABOON_STORED_BLOCKS").is_ok_and(|v| v == "decoded"));
        let view = match reads_as_stored(self.format, texels) {
            Some(srgb) if !*DECODED => BlocksView::Native { srgb },
            _ => BlocksView::Decoded(texels),
        };
        Self {
            reread: self.reread.clone(),
            path: self.path.clone(),
            index: self.index,
            format: self.format,
            cube: self.cube,
            depth: self.depth,
            array: self.array,
            width: self.width,
            height: self.height,
            mips: self.mips,
            order: self.order,
            view,
        }
    }
}

/// Whether the GPU reads `format`'s blocks as the decode's `texels` mean
/// them: the BC formats, the signed `dxn` as BC5 SNORM and the unsigned one
/// as BC5 UNORM, sRGB only through a twin.
fn reads_as_stored(format: blam_tags::bitmap::BitmapFormat, texels: ImageTexels) -> Option<bool> {
    use blam_tags::bitmap::BitmapFormat as F;
    match (format, texels) {
        // `a8r8g8b8` too: its BGRA8 twin reads the decode's texels.
        (F::Dxt1 | F::Dxt3 | F::Dxt5 | F::Bc7 | F::A8r8g8b8, ImageTexels::Srgb) => Some(true),
        (F::Dxt1 | F::Dxt3 | F::Dxt5 | F::Bc7 | F::Dxn | F::A8r8g8b8, ImageTexels::Linear) => Some(false),
        (F::DxnSnorm, ImageTexels::Signed) => Some(false),
        _ => None,
    }
}

/// Image `index` of the bitmap `tag` at `path` of `loader`'s store as
/// [`StoredBlocks`] read as `texels` mean it: a flat or a cube whose stored
/// chain is whole.
pub fn stored_blocks_of(
    loader: &TagLoader,
    path: &str,
    tag: &TagFile,
    index: usize,
    texels: ImageTexels,
) -> Option<StoredBlocks> {
    use blam_tags::bitmap::BitmapType;
    let bitmap = blam_tags::bitmap::Bitmap::new(tag).ok()?;
    let image = bitmap.image(index)?;
    let format = image.format().ok()?;
    let (cube, depth, array) = match image.texture_type().unwrap_or_default() {
        BitmapType::TwoDimensional => (false, None, None),
        BitmapType::CubeMap => (true, None, None),
        BitmapType::ThreeDimensional => (false, Some(image.depth().max(1)), None),
        BitmapType::Array => (false, None, Some(image.depth().max(1))),
    };
    let view = match reads_as_stored(format, texels) {
        Some(srgb) => BlocksView::Native { srgb },
        None => BlocksView::Decoded(texels),
    };
    let (width, height, mips) = (image.width(), image.height(), image.mipmap_levels().max(1));
    let stored = match depth {
        // Level-major, `max(depth >> level, 1)` slices a level.
        Some(depth) => (0..mips).map(|level| format.level_bytes((width >> level).max(1), (height >> level).max(1)) * u64::from((depth >> level).max(1))).sum(),
        None => format.surface_bytes(width, height, mips) * u64::from(if cube { 6 } else { array.unwrap_or(1) }),
    };
    // A tag short of its own chain keeps the decode.
    if (image.pixel_bytes().ok()?.len() as u64) < stored {
        return None;
    }
    Some(StoredBlocks { reread: loader.reread(), path: path.to_owned(), index, format, cube, depth, array, width, height, mips, order: image.subresource_order(), view })
}


/// What a decode's [`StoredBlocks`] are keyed by: its first texels (a
/// flat's, a cube's first face, a volume's), which every clone of the
/// decode shares, with a `Weak` that keeps the address from naming other
/// texels while the entry lives.
struct BlocksHolder(std::sync::Weak<crate::bitmaps::bitmap_texels::Texels>);

impl BlocksHolder {
    fn alive(&self) -> bool {
        self.0.strong_count() > 0
    }
}

thread_local! {
    /// A test's control switch: this thread binds the capped decodes, as
    /// before the stored blocks. Off unless a test turns it on.
    pub static BLOCKS_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

type BlocksTable =(std::collections::HashMap<usize, (BlocksHolder, Arc<StoredBlocks>)>, usize);

static STORED_BLOCKS: std::sync::LazyLock<std::sync::Mutex<BlocksTable>> = std::sync::LazyLock::new(Default::default);

/// Bumped whenever the table changes (an image's blocks registered or
/// forgotten): what a binding made from [`stored_blocks`] was made at.
static STORED_BLOCKS_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// The stored blocks' generation: a binding made from [`stored_blocks`] at
/// another generation may name other blocks, or none, and is made again
/// (`H4Material`'s bound textures). The thread's [`BLOCKS_OFF`] switch is
/// part of it.
pub fn stored_blocks_generation() -> u64 {
    STORED_BLOCKS_GENERATION.load(std::sync::atomic::Ordering::Acquire) * 2 + u64::from(BLOCKS_OFF.with(std::cell::Cell::get))
}

/// An image's first texels, which every clone of it shares: what its
/// blocks are keyed by.
fn first_texels(image: &Image) -> &Arc<crate::bitmaps::bitmap_texels::Texels> {
    match image {
        Image::Flat(flat) => &flat.rgba,
        Image::Cube { faces, .. } => &faces[0],
        Image::Volume { rgba, .. } => rgba,
    }
}

fn blocks_key(image: &Image) -> usize {
    Arc::as_ptr(first_texels(image)) as usize
}

fn register(key: usize, holder: BlocksHolder, blocks: Arc<StoredBlocks>) {
    let Ok(mut table) = STORED_BLOCKS.lock() else { return };
    let (entries, pruned) = &mut *table;
    if entries.len() >= (*pruned * 2).max(256) {
        entries.retain(|_, (holder, _)| holder.alive());
        *pruned = entries.len();
    }
    entries.insert(key, (holder, blocks));
    STORED_BLOCKS_GENERATION.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
}

/// Register `blocks` as what the decode `image` was made from.
pub fn register_stored_blocks(image: &Arc<Image>, blocks: Arc<StoredBlocks>) {
    register_flat_blocks(first_texels(image), blocks);
}

/// Register `blocks` as what the flat decode whose texels are `rgba` was
/// made from (`decode_image`, before it is wrapped).
pub fn register_flat_blocks(rgba: &Arc<crate::bitmaps::bitmap_texels::Texels>, blocks: Arc<StoredBlocks>) {
    register(Arc::as_ptr(rgba) as usize, BlocksHolder(Arc::downgrade(rgba)), blocks);
}

/// Drop what `image` was registered with: its texels no longer read as its
/// blocks (a recolored decode, or texels no upload of them can match).
pub fn forget_stored_blocks(image: &Image) {
    if let Ok(mut table) = STORED_BLOCKS.lock()
        && table.0.remove(&blocks_key(image)).is_some()
    {
        STORED_BLOCKS_GENERATION.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// The stored blocks the game bitmap decode `image` came from; `None` for
/// any other image (the engine's own, a recolored or generated one, a
/// format the GPU cannot read as the decode means it).
pub fn stored_blocks(image: &Image) -> Option<Arc<StoredBlocks>> {
    if BLOCKS_OFF.with(std::cell::Cell::get) {
        return None;
    }
    // `BABOON_STORED_BLOCKS=off`: every binding takes its decode, as before
    // the stored blocks, for a gate to tell the blocks' share of a change.
    static OFF: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("BABOON_STORED_BLOCKS").is_ok_and(|v| v == "off"));
    if *OFF {
        return None;
    }
    let table = STORED_BLOCKS.lock().ok()?;
    let (holder, blocks) = table.0.get(&blocks_key(image))?;
    // Of the decode's own shape.
    let matches = match image {
        Image::Flat(_) => !blocks.cube && blocks.depth.is_none(),
        Image::Cube { .. } => blocks.cube,
        Image::Volume { .. } => blocks.depth.is_some(),
    };
    (matches && holder.alive()).then(|| Arc::clone(blocks))
}

