//! Where a texture's pixels come from: a kit's stored bitmaps, pictures our own
//! code makes, single colors.
//!
//! A [`TextureTable`] answers for a slot of a material with a key that names
//! the picture and a source that can read it, now and again after an eviction.
//! It is where a game's rules about bitmaps meet a slot: which image a number
//! names, what an empty reference shows, what a missing bitmap, and what a
//! picture of another kind than the shader declares.
//!
//! A source holds where the pixels lie ([`BitmapHeader`]), never a tag: the
//! pixels are read on a worker thread, only the bytes that are drawn, and go to
//! the card as stored where it knows the format.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::Range;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError, Weak};

use blam_shade::interface::TextureKind;
use blam_sim::bitmaps::bitmap_images::{ImageShape, ImageTexels, MadeImage};
use blam_sim::bitmaps::bitmap_rules::MissingBitmap;
use blam_sim::render_methods::render_method_forms::{BitmapUse, DefaultImage};
use blam_sim::tag_files::{TagKit, TagLoadError, Tags};
use blam_tags::bitmap::xbox360::{TextureType, XenonTiling, interleaved_level_data, level_data};
use blam_tags::bitmap::{
    BitmapCurve, BitmapFault, BitmapFormat, BitmapHeader, BitmapImageDef, BitmapType, PixelEncoding, StoredLevel,
    decode_level, decode_linear_layer_into,
};
use blam_tags::game::GameId;
use blam_tags::{TagBytes, TagDataAt, TagKey};
use blam_tags_definitions::runtime::TagReference;

use crate::cache::texture_cache::{TextureBytes, TextureFault, TextureKey, TextureLevels, TextureShape, TextureSource, TextureView};
use crate::rasterizer::SamplerState;
use crate::rasterizer::rasterizer_textures::{UploadAs, decode_fault, pack_rgba8, rgba8_format, upload_format};
use crate::render_methods::render_method_submit::MaterialTexture;

const WHITE: [u8; 4] = [255; 4];

/// A slot that has no texture, or one of another kind than the shader declares,
/// reads this.
const ZERO: [u8; 4] = [0; 4];

/// Which face of a stored cube is face `i` of the card's (`+X -X +Y -Y +Z -Z`):
/// tags store `+X +Y -X -Y +Z -Z`.
const CUBE_FACES: [u32; 6] = [0, 2, 1, 3, 4, 5];

/// Entries of [`Known`] below which nobody looks for dead ones.
const SWEEP_FROM: usize = 1024;

/// Hands out textures, one per content, for a whole load; kept by the world, so
/// an edit finds the same. Holds the [`TagKit`], no tag.
///
/// Every question reads the bitmap's header through the job that asks, so a
/// table never answers with an older bitmap than the job sees.
#[derive(Clone)]
pub struct TextureTable(Arc<Table>);

struct Table {
    kit: TagKit,
    known: Mutex<Known>,
}

/// What was handed out and is still held by somebody.
#[derive(Default)]
struct Known {
    bitmaps: HashMap<TextureKey, Weak<StoredBitmap>>,
    /// Keys of made pictures by their address, so that a picture is hashed
    /// once. A `Weak` keeps the address taken: no other picture gets it while
    /// the entry is here.
    made: HashMap<usize, (Weak<MadeImage>, TextureKey, Weak<Picture>)>,
    sweep_at: usize,
}

impl Known {
    fn stored(&mut self, key: &TextureKey, make: impl FnOnce() -> StoredBitmap) -> Arc<StoredBitmap> {
        self.bitmaps.get(key).and_then(Weak::upgrade).unwrap_or_else(|| {
            let source = Arc::new(make());
            self.sweep();
            self.bitmaps.insert(key.clone(), Arc::downgrade(&source));
            source
        })
    }

    /// Drops what nobody holds any more, each time the entries have doubled.
    fn sweep(&mut self) {
        if self.bitmaps.len() + self.made.len() < self.sweep_at.max(SWEEP_FROM) {
            return;
        }
        self.bitmaps.retain(|_, source| source.strong_count() > 0);
        self.made.retain(|_, (image, _, source)| image.strong_count() > 0 || source.strong_count() > 0);
        self.sweep_at = 2 * (self.bitmaps.len() + self.made.len());
    }
}

/// The slot a bitmap is asked for.
#[derive(Clone, Copy)]
struct Slot {
    image: u32,
    kind: TextureKind,
    /// The shader reads signed numbers, whatever the format says.
    signed: bool,
    /// What the slot shows without a bitmap.
    empty: DefaultImage,
    sampler: SamplerState,
}

impl Slot {
    fn color(&self, rgba: [u8; 4]) -> MaterialTexture {
        TextureTable::constant(self.kind, rgba, self.sampler)
    }
}

impl TextureTable {
    pub fn new(kit: TagKit) -> Self {
        Self(Arc::new(Table { kit, known: Mutex::default() }))
    }

    /// What a material's slot of `kind` binds for `bitmap`, `image` being the
    /// number the material stores. Never fails: an empty reference gives the
    /// slot's default picture, a missing bitmap the game's stand-in, a picture
    /// of another kind zeros (halo3.dll 0x18028827C, atlas_tag_test
    /// 0x14090DF20), one that cannot be read white; all but the first with a
    /// note. `None`: [`BitmapUse::Extern`], which the material answers while it
    /// is drawn.
    pub fn get(&self, tags: &Tags, bitmap: &BitmapUse, image: u32, kind: TextureKind, sampler: SamplerState) -> Option<MaterialTexture> {
        let slot = Slot { image, kind, signed: false, empty: empty_picture(tags, kind), sampler };
        match bitmap {
            BitmapUse::Tag(tag) => Some(self.of_tag(tags, tag, false, slot)),
            BitmapUse::Empty(picture) => Some(slot.color(picture_rgba(*picture, tags.game()))),
            BitmapUse::Missing(tag) => Some(self.of_tag(tags, tag, true, slot)),
            BitmapUse::Extern(_) => None,
        }
    }

    /// The stored RGB565 words for the H4/H2A VertexLight shader, one byte
    /// per RG channel. Callers keep the ordinary picture if this returns None.
    pub fn packed_vertex_light(&self, original: &MaterialTexture) -> Option<MaterialTexture> {
        if !matches!(self.0.kit.game(), Some(GameId::Halo4 | GameId::Halo2Amp)) || original.sampler != SamplerState::point_clamp() {
            return None;
        }
        let mut known = self.known();
        let bitmap = known.bitmaps.get(&original.key)?.upgrade()?;
        let source: Arc<dyn TextureSource> = bitmap.clone();
        let whole_array = TextureView { kind: TextureKind::D2Array, signed: false, layer: None };
        if !Arc::ptr_eq(&original.source, &source)
            || bitmap.view != whole_array
            || !is_vertex_light_image(bitmap.header.images.get(bitmap.image as usize)?)
        {
            return None;
        }
        let key = original.key.packed_vertex_light()?;
        let source = known.stored(&key, || StoredBitmap {
            kit: bitmap.kit.clone(), tag: bitmap.tag.clone(), header: Arc::clone(&bitmap.header),
            image: bitmap.image, view: bitmap.view, packed: true, backing: Default::default(),
        });
        Some(MaterialTexture { key, sampler: original.sampler, source })
    }

    /// The first image of a bitmap that no material holds: a light's gel, a
    /// noise map, HUD art. `empty` is what the slot shows without one.
    pub fn bitmap(&self, tags: &Tags, reference: Option<&TagReference>, empty: DefaultImage, kind: TextureKind, sampler: SamplerState) -> MaterialTexture {
        self.of_reference(tags, reference, Slot { image: 0, kind, signed: false, empty, sampler })
    }

    /// A picture our own code made. Equal pictures are one texture.
    pub fn made(&self, image: &Arc<MadeImage>, sampler: SamplerState) -> MaterialTexture {
        let address = Arc::as_ptr(image) as usize;
        let key = {
            let known = self.known();
            let entry = known.made.get(&address);
            if let Some((key, source)) = entry.and_then(|(_, key, source)| source.upgrade().map(|source| (key, source))) {
                return MaterialTexture { key: key.clone(), sampler, source };
            }
            entry.map(|(_, key, _)| key.clone())
        };
        let key = key.unwrap_or_else(|| made_key(image));
        let mut known = self.known();
        known.sweep();
        let (_, _, source) = known.made.entry(address).or_insert_with(|| (Arc::downgrade(image), key.clone(), Weak::new()));
        let source = source.upgrade().unwrap_or_else(|| {
            let picture = Arc::new(Picture::new(Arc::clone(image)));
            *source = Arc::downgrade(&picture);
            picture
        });
        MaterialTexture { key, sampler, source }
    }

    /// One texel of `rgba` in every layer of `kind`.
    pub fn constant(kind: TextureKind, rgba: [u8; 4], sampler: SamplerState) -> MaterialTexture {
        let name = match kind {
            TextureKind::D2 => "one color",
            TextureKind::D2Array => "one color, array",
            TextureKind::Cube => "one color, cube",
            TextureKind::D3 => "one color, volume",
        };
        let key = TextureKey::of_made(name, u64::from(u32::from_le_bytes(rgba)));
        MaterialTexture { key, sampler, source: Arc::new(OneColor { kind, rgba }) }
    }

    /// The cube that normalizes a vector by sampling it, for Halo CE's and Halo
    /// 2's passes.
    pub fn normalization(sampler: SamplerState) -> MaterialTexture {
        static CUBE: LazyLock<Arc<Picture>> = LazyLock::new(|| Arc::new(Picture::new(Arc::new(normalization_cube()))));
        MaterialTexture { key: TextureKey::of_made("vector normalization", 0), sampler, source: CUBE.clone() }
    }

    /// The first image of a flat map that the shader reads as signed numbers,
    /// whatever its format, with exactly its stored levels: Halo 2's ocean
    /// waves, whose `v8u8` and `g8b8` maps are `R8G8_SNORM` to the card
    /// (0xF8E2F0). Without one it reads 0.
    pub fn signed(&self, tags: &Tags, reference: Option<&TagReference>, sampler: SamplerState) -> MaterialTexture {
        self.of_reference(tags, reference, Slot { image: 0, kind: TextureKind::D2, signed: true, empty: DefaultImage::Black, sampler })
    }

    /// Width and height of an image's largest level, from the header. `None`:
    /// there is no such image; no note is made of it.
    pub fn size(&self, tags: &Tags, reference: &TagReference, image: u32) -> Option<[u32; 2]> {
        let header = tags.runtime::<BitmapHeader>(reference, &()).ok()?;
        let (_, image) = header.image(image, tags.rules().bitmaps.past_end)?;
        Some([u32::from(image.width), u32::from(image.height)])
    }

    /// `tag` holds other pixels now: lets go of the sources made for the old
    /// ones. The next [`Self::get`] gives a new key; a material that holds the
    /// old one keeps its picture until it is refreshed.
    pub fn changed(&self, tag: &TagKey) {
        self.known().bitmaps.retain(|key, _| key.tag() != Some(tag));
    }

    /// Nothing panics while it holds this lock.
    fn known(&self) -> MutexGuard<'_, Known> {
        self.0.known.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn of_reference(&self, tags: &Tags, reference: Option<&TagReference>, slot: Slot) -> MaterialTexture {
        match reference.map_or(Err(TagLoadError::NoReference), |reference| tags.key(reference)) {
            Ok(tag) => self.of_tag(tags, &tag, false, slot),
            Err(TagLoadError::NoReference) => slot.color(picture_rgba(slot.empty, tags.game())),
            Err(error) => {
                tags.note(error.to_string());
                slot.color(WHITE)
            }
        }
    }

    /// `missing`: whoever built the material could not load it.
    fn of_tag(&self, tags: &Tags, tag: &TagKey, missing: bool, slot: Slot) -> MaterialTexture {
        match tags.runtime::<BitmapHeader>(tag, &()) {
            Ok(header) => self.shown(tags, tag, &header, slot),
            Err(error) => {
                let gone = missing || matches!(error, TagLoadError::NotFound { .. });
                tags.noted::<()>(Err(error));
                if gone { self.stand_in(tags, slot) } else { slot.color(WHITE) }
            }
        }
    }

    /// What the game shows for a bitmap that is not there.
    fn stand_in(&self, tags: &Tags, slot: Slot) -> MaterialTexture {
        match tags.rules().bitmaps.missing {
            MissingBitmap::White => slot.color(WHITE),
            MissingBitmap::Zero => slot.color(ZERO),
            MissingBitmap::Tag(name) => {
                let found = tags.key((b"bitm", name)).and_then(|tag| Ok((tags.runtime::<BitmapHeader>(&tag, &())?, tag)));
                match tags.noted(found) {
                    Some((header, tag)) => self.shown(tags, &tag, &header, slot),
                    None => slot.color(WHITE),
                }
            }
        }
    }

    /// The image of a bitmap that was read, as the slot binds it.
    fn shown(&self, tags: &Tags, tag: &TagKey, header: &Arc<BitmapHeader>, slot: Slot) -> MaterialTexture {
        let name = &tag.name;
        let Some((index, image)) = header.image(slot.image, tags.rules().bitmaps.past_end) else {
            // Halo 2: an image number past the end is an empty slot (0xA6D8E0).
            if header.images.is_empty() {
                tags.note(format!("{name}.bitmap holds no image"));
            }
            return slot.color(picture_rgba(slot.empty, tags.game()));
        };
        let stored = image.bitmap_type.get();
        let Some(layer) = layer_for(stored, slot.kind, asks_the_type(tags.game())) else {
            if asks_the_type(tags.game()) {
                return slot.color(picture_rgba(slot.empty, tags.game()));
            }
            tags.note(format!("bitmap {name} is a {stored:?} image bound as {:?}; reads zero", slot.kind));
            return slot.color(ZERO);
        };
        if let Err(fault) = image.pixels {
            tags.note(format!("{name}.bitmap, image {index}: {}", fault_text(fault)));
            return slot.color(WHITE);
        }
        // A flat bitmap requested as a one-slice array has the exact same
        // upload. Cache the native picture once; CachedTexture::bound_as
        // supplies the shader's requested dimension. Keep actual arrays
        // and face-only reads distinct, including their payload ranges.
        let kind = if stored == BitmapType::TwoDimensional && slot.kind == TextureKind::D2Array {
            TextureKind::D2
        } else {
            slot.kind
        };
        self.stored(tag, header, index, TextureView { kind, signed: slot.signed, layer }, slot.sampler)
    }

    fn stored(&self, tag: &TagKey, header: &Arc<BitmapHeader>, image: u32, view: TextureView, sampler: SamplerState) -> MaterialTexture {
        let key = TextureKey::of_bitmap(tag, header.pixel_id, image, view);
        let source = self.known().stored(&key, || StoredBitmap {
            kit: self.0.kit.clone(), tag: tag.clone(), header: Arc::clone(header), image, view, packed: false, backing: Default::default(),
        });
        MaterialTexture { key, sampler, source }
    }
}

/// What a slot of `kind` shows without a bitmap, where the material did not say
/// it itself.
fn empty_picture(tags: &Tags, kind: TextureKind) -> DefaultImage {
    let empty = &tags.rules().materials.empty;
    match kind {
        TextureKind::D2Array => empty.array,
        TextureKind::D2 | TextureKind::Cube | TextureKind::D3 => empty.flat,
    }
}

/// The texels of the four images of Halo CE's `rasterizer\default 2d` and Halo
/// 2's `rasterizer\default_2d`, which their volumes and cubes repeat. Black is
/// opaque there.
fn picture_rgba(picture: DefaultImage, game: Option<GameId>) -> [u8; 4] {
    match picture {
        DefaultImage::Black if !asks_the_type(game) => ZERO,
        DefaultImage::Black | DefaultImage::OpaqueBlack => [0, 0, 0, 255],
        DefaultImage::White => WHITE,
        DefaultImage::Gray => [128, 128, 128, 255],
        DefaultImage::FlatNormal => [128, 128, 255, 255],
    }
}

/// Halo CE (0x4C2240) and Halo 2 (0xA6D8E0) ask for a bitmap's type and show
/// the slot's default picture for a wrong one. The later games bind the view
/// the bitmap has, whatever the shader declares.
fn asks_the_type(game: Option<GameId>) -> bool {
    match game {
        Some(GameId::HaloCe | GameId::Halo2) => true,
        Some(
            GameId::Halo2Amp
            | GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::CampaignEvolved
            | GameId::Halo5
            | GameId::HaloCeSpeartest,
        )
        | None => false,
    }
}

/// How an image of a stored type fills a binding of `kind`: whole, or its first
/// layer alone. `None`: not at all.
///
/// A 2D fetch reads the first slice of an array, and of a cube, which is six
/// slices to the card. A flat image is an array of one layer: Halo 4's
/// per-vertex occlusion bitmap is read with `Load(int4(x, y, 0, 0))`.
fn layer_for(stored: BitmapType, kind: TextureKind, own_type_only: bool) -> Option<Option<u16>> {
    match (stored, kind) {
        (BitmapType::TwoDimensional, TextureKind::D2)
        | (BitmapType::Array, TextureKind::D2Array)
        | (BitmapType::CubeMap, TextureKind::Cube)
        | (BitmapType::ThreeDimensional, TextureKind::D3) => Some(None),
        _ if own_type_only => None,
        (BitmapType::TwoDimensional, TextureKind::D2Array) => Some(None),
        (BitmapType::Array | BitmapType::CubeMap, TextureKind::D2) => Some(Some(0)),
        _ => None,
    }
}

/// What an `a8` texel reads as: the games make it `A8_UNORM`, which is black
/// with its alpha (Halo 2 0xF8E2F0, halo3.dll 0x180801D30, haloreach.dll
/// 0x180A32D70). Halo CE writes it out as BGRA8 first (0x978208).
fn alpha_reads_black(game: Option<GameId>) -> bool {
    match game {
        Some(GameId::HaloCe) => false,
        Some(
            GameId::Halo2
            | GameId::Halo2Amp
            | GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::CampaignEvolved
            | GameId::Halo5
            | GameId::HaloCeSpeartest,
        )
        | None => true,
    }
}

fn fault_text(fault: BitmapFault) -> &'static str {
    match fault {
        BitmapFault::NoPixels => "the tag holds no pixels for it",
        BitmapFault::UnknownFormat => "its pixels are in a format nobody knows",
        BitmapFault::TooShort => "the tag holds fewer bytes than its size and format ask for",
    }
}

// ---------------------------------------------------------------------------
// Stored bitmaps

fn is_vertex_light_image(image: &BitmapImageDef) -> bool {
    let Ok(pixels) = &image.pixels else { return false };
    image.bitmap_type.get() == BitmapType::Array
        && image.format == Some(BitmapFormat::R5g6b5)
        && image.curve.get() == BitmapCurve::Linear
        && image.depth == 5
        && image.mipmap_count_excluding_highest == 0
        && image.width > 0
        && image.height > 0
        && matches!(pixels.encoding, PixelEncoding::Plain)
        && pixels.at.len() as u64 == u64::from(image.width) * u64::from(image.height) * 5 * 2
}

/// One image of a kit's bitmap, or one layer of it.
struct StoredBitmap {
    backing: std::sync::OnceLock<u64>,
    kit: TagKit,
    tag: TagKey,
    header: Arc<BitmapHeader>,
    image: u32,
    view: TextureView,
    packed: bool,
}

impl std::fmt::Debug for StoredBitmap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoredBitmap").field("tag", &self.tag.name).field("image", &self.image).field("view", &self.view)
            .field("packed", &self.packed).finish_non_exhaustive()
    }
}

impl StoredBitmap {
    fn estimate(&self) -> u64 {
        let Some(image) = self.header.images.get(self.image as usize) else { return 0 };
        let Ok(pixels) = &image.pixels else { return 0 };
        let levels = self.header.levels(self.image);
        let Some(first) = levels.first() else { return 0 };
        let size = [first.width, first.height, first.depth];
        let count = levels.len() as u32;
        let mips = if self.view.signed { count } else {
            self.kit.rules().bitmaps.chain.levels(first.format, size, count).min(count)
        };
        let (UploadAs::Stored(format) | UploadAs::Decoded(format)) = self.upload(&pixels.encoding, first.format, first.curve);
        let (layers, dimension) = if self.view.kind == TextureKind::D3 {
            (first.depth, wgpu::TextureDimension::D3)
        } else {
            let layers = if self.view.layer.is_some() { 1 } else { first.layers.max(1) };
            (layers, wgpu::TextureDimension::D2)
        };
        super::texture_cache::texture_bytes(format, [first.width, first.height, layers], mips, dimension)
    }
}

impl TextureSource for StoredBitmap {
    fn backing_bytes(&self) -> u64 {
        *self.backing.get_or_init(|| self.estimate())
    }

    fn load(&self) -> Result<TextureLevels, TextureFault> {
        match self.read(&self.header) {
            // The tag was saved or edited since. A sprite or a flag moves the
            // pixels or gives them another version, and they are the same.
            Err(TextureFault::Changed) => {
                let header = self.kit.tags().runtime::<BitmapHeader>(&self.tag, &()).map_err(|_| TextureFault::Changed)?;
                if header.pixel_id != self.header.pixel_id {
                    return Err(TextureFault::Changed);
                }
                self.read(&header)
            }
            read => read,
        }
    }

    fn bytes(&self) -> usize {
        let Some(image) = self.header.images.get(self.image as usize) else { return 0 };
        let (Ok(pixels), Some(format)) = (&image.pixels, image.format) else { return 0 };
        let faces = if image.bitmap_type.get() == BitmapType::CubeMap { 6 } else { usize::from(image.depth).max(1) };
        // RGBA8, and a third for the smaller levels.
        let decoded = usize::from(image.width).saturating_mul(usize::from(image.height)).saturating_mul(faces).saturating_mul(16) / 3;
        let input = match &pixels.encoding {
            PixelEncoding::Tiled(tiling) => pixels.at.len().saturating_add(tiling.secondary.as_ref().map_or(0, TagDataAt::len)),
            PixelEncoding::Plain | PixelEncoding::BigEndian(_) | PixelEncoding::Plate { .. } => pixels.at.len(),
        };
        let written = match (&pixels.encoding, self.upload(&pixels.encoding, format, image.curve.get())) {
            (PixelEncoding::Plain, UploadAs::Stored(_)) => 0,
            (PixelEncoding::Tiled(_), UploadAs::Stored(_)) => input,
            (PixelEncoding::Tiled(_), UploadAs::Decoded(_)) => input.saturating_add(decoded),
            (PixelEncoding::BigEndian(_) | PixelEncoding::Plate { .. }, _) | (_, UploadAs::Decoded(_)) => decoded,
        };
        input.saturating_add(written)
    }

    fn name(&self) -> Option<Arc<str>> {
        Some(format!("{}.bitmap, image {}", self.tag.name, self.image).into())
    }
}

impl StoredBitmap {
    /// What the image goes up as.
    fn upload(&self, encoding: &PixelEncoding, format: BitmapFormat, curve: BitmapCurve) -> UploadAs {
        if self.packed {
            return UploadAs::Stored(wgpu::TextureFormat::Rg8Unorm);
        }
        let rules = self.kit.rules().bitmaps;
        let texels = if self.view.signed { ImageTexels::Signed } else { rules.texels(format, curve) };
        match encoding {
            PixelEncoding::Plain | PixelEncoding::Tiled(_) => upload_format(format, texels, rules),
            // The plate holds other pixels than the format says, and no card
            // reads big-endian texels.
            PixelEncoding::BigEndian(_) | PixelEncoding::Plate { .. } => UploadAs::Decoded(rgba8_format(texels)),
        }
    }

    fn data(&self, at: &TagDataAt) -> Result<TagBytes, TextureFault> {
        self.kit.read_data(at).map_err(read_fault)
    }

    /// The image's pixels where `header` says they are.
    fn read(&self, header: &BitmapHeader) -> Result<TextureLevels, TextureFault> {
        let image = header.images.get(self.image as usize).ok_or_else(|| unreadable("it is not in the tag"))?;
        if self.packed {
            let original = &self.header.images[self.image as usize];
            if !is_vertex_light_image(image) || (image.width, image.height) != (original.width, original.height) {
                return Err(TextureFault::Changed);
            }
        }
        let pixels = image.pixels.as_ref().map_err(|fault| unreadable(fault_text(*fault)))?;
        let mut levels = header.levels(self.image);
        let Some(largest) = levels.first().cloned() else { return Err(unreadable(fault_text(BitmapFault::TooShort))) };
        let size = [largest.width, largest.height, largest.depth];
        if !self.view.signed {
            levels.truncate(self.kit.rules().bitmaps.chain.levels(largest.format, size, levels.len() as u32) as usize);
        }
        let upload = self.upload(&pixels.encoding, largest.format, largest.curve);

        // The stored layer behind each of the texture's.
        let layers: Vec<u32> = match self.view.layer {
            Some(layer) => vec![u32::from(layer)],
            None if image.bitmap_type.get() == BitmapType::CubeMap => CUBE_FACES.to_vec(),
            None => (0..largest.layers.max(1)).collect(),
        };
        if let Some(layer) = layers.iter().find(|layer| **layer >= largest.layers.max(1)) {
            return Err(unreadable(format!("it has no layer {layer}")));
        }

        let (format, bytes, parts) = match &pixels.encoding {
            PixelEncoding::Plain => {
                let places = places(largest.layers.max(1) as usize, levels.iter().map(|level| (layer_bytes(level), level.at.len())));
                let mut wanted = of_layers(&places, &layers);
                let range = rebase_parts(&mut wanted);
                self.converted(self.data(&pixels.at.part(range))?, &levels, wanted, upload)?
            }
            PixelEncoding::Tiled(tiling) => self.untiled(tiling, &levels, &layers, upload)?,
            // Halo CE's 1999 tools make flat pictures only: one layer.
            PixelEncoding::BigEndian(_) => {
                let (UploadAs::Stored(format) | UploadAs::Decoded(format)) = upload;
                let mut out = Packed::new(levels.len(), levels.iter().map(rgba_bytes))?;
                for (index, level) in levels.iter().enumerate() {
                    out.put(index, pack_rgba8(decode_level(level, &self.data(&level.at)?).map_err(decode_fault)?.rgba, format));
                }
                (format, TextureBytes::Owned(out.bytes), out.parts)
            }
            PixelEncoding::Plate { .. } => {
                let sheet = self.data(&pixels.at)?;
                let (UploadAs::Stored(format) | UploadAs::Decoded(format)) = upload;
                let mut out = Packed::new(levels.len(), levels.iter().map(rgba_bytes))?;
                for (index, level) in levels.iter().enumerate() {
                    out.put(index, pack_rgba8(decode_level(level, &sheet).map_err(decode_fault)?.rgba, format));
                }
                (format, TextureBytes::Owned(out.bytes), out.parts)
            }
        };
        let shape = TextureShape::of(self.view.kind);
        let layers = if shape == TextureShape::D3 { largest.depth } else { layers.len() as u32 };
        #[cfg(feature = "test-support")]
        if *super::texture_cache::TRACE_IMAGES {
            println!(
                "image_source tag={:?} image={} level=0 source_format={:?} packed={} source_bytes={} format={format:?} layers={layers}",
                self.tag.name, self.image, largest.format, self.packed, largest.at.len(),
            );
        }
        Ok(TextureLevels {
            format,
            shape,
            width: largest.width,
            height: largest.height,
            layers,
            mips: levels.len() as u32,
            bytes,
            parts,
        })
    }

    /// Read each resource buffer once and untile only the layers being uploaded.
    /// Decoded formats need no intermediate copy of the linear mip chain.
    fn untiled(
        &self,
        tiling: &XenonTiling,
        levels: &[StoredLevel],
        layers: &[u32],
        upload: UploadAs,
    ) -> Result<(wgpu::TextureFormat, TextureBytes, Vec<Range<usize>>), TextureFault> {
        if let Some(layer) = layers.iter().find(|&&layer| layer >= tiling.surface.layer_count()) {
            return Err(unreadable(format!("it has no layer {layer}")));
        }
        let (UploadAs::Stored(format) | UploadAs::Decoded(format)) = upload;
        let decoded = matches!(upload, UploadAs::Decoded(_));
        let lengths = levels.iter().flat_map(|level| {
            let one = if decoded { rgba_bytes(level) } else { layer_bytes(level) };
            std::iter::repeat_n(one, layers.len())
        });
        let mut out = Packed::new(layers.len() * levels.len(), lengths)?;
        let mut buffer: Option<TagBytes> = None;
        let black = alpha_reads_black(self.kit.game());
        for (number, level) in levels.iter().enumerate() {
            // The largest level can lie in a buffer of its own; all others
            // share one.
            if buffer.is_none() || (number == 1 && tiling.secondary.is_some()) {
                buffer = Some(self.data(&level.at)?);
            }
            let buffer = buffer.as_deref().unwrap_or_default();
            for (index, &layer) in layers.iter().enumerate() {
                let linear = untile_layer(tiling, buffer, level.level, layer).map_err(unreadable)?;
                let part = index * levels.len() + number;
                if decoded {
                    out.decode(part, level, &linear, format, black)?;
                } else {
                    out.put(part, linear);
                }
            }
        }
        #[cfg(feature = "test-support")]
        if decoded {
            out.trace_direct_decode(format);
        }
        Ok((format, TextureBytes::Owned(out.bytes), out.parts))
    }

    /// `bytes` as they go up: as they are, or decoded. `wanted` is the place of
    /// each level of each layer of the texture, one layer after the other.
    fn converted(
        &self,
        bytes: TagBytes,
        levels: &[StoredLevel],
        wanted: Vec<Range<usize>>,
        upload: UploadAs,
    ) -> Result<(wgpu::TextureFormat, TextureBytes, Vec<Range<usize>>), TextureFault> {
        let format = match upload {
            UploadAs::Stored(format) => return Ok((format, TextureBytes::Shared(bytes), wanted)),
            UploadAs::Decoded(format) => format,
        };
        let black = alpha_reads_black(self.kit.game());
        let count = wanted.len();
        let mut out = Packed::new(count, levels.iter().cycle().take(count).map(rgba_bytes))?;
        for (index, (place, level)) in wanted.into_iter().zip(levels.iter().cycle()).enumerate() {
            let stored = bytes.get(place).ok_or_else(|| unreadable(fault_text(BitmapFault::TooShort)))?;
            out.decode(index, level, stored, format, black)?;
        }
        #[cfg(feature = "test-support")]
        out.trace_direct_decode(format);
        Ok((format, TextureBytes::Owned(out.bytes), out.parts))
    }
}

fn decoded_layer(level: &StoredLevel, stored: &[u8], format: wgpu::TextureFormat, black: bool) -> Result<Vec<u8>, TextureFault> {
    let one = StoredLevel { encoding: PixelEncoding::Plain, layers: 1, ..level.clone() };
    let mut rgba = decode_level(&one, stored).map_err(decode_fault)?.rgba;
    adjust_alpha_rgb(level, &mut rgba, black);
    Ok(pack_rgba8(rgba, format))
}

fn adjust_alpha_rgb(level: &StoredLevel, rgba: &mut [u8], black: bool) {
    if black && level.format == BitmapFormat::A8 {
        rgba.as_chunks_mut::<4>().0.iter_mut().for_each(|texel| texel[..3].fill(0));
    }
}

/// Like `XenonTiling::linear_level`, but with one PC layer selected.
fn untile_layer(tiling: &XenonTiling, buffer: &[u8], level: u32, layer: u32) -> Result<Vec<u8>, blam_tags::bitmap::BitmapError> {
    // Xbox 360 and PC tags exchange the second and third cube faces.
    let layer = if tiling.surface.texture_type == TextureType::CubeMap { CUBE_FACES[layer as usize] } else { layer };
    let (primary, secondary) = if level == 0 && tiling.surface.high_res_in_secondary { (&[][..], buffer) } else { (buffer, &[][..]) };
    match &tiling.pair {
        Some(([first, second], current)) => interleaved_level_data([first, second], *current, primary, secondary, level, layer),
        None => level_data(&tiling.surface, primary, secondary, level, layer),
    }
}

/// One allocation for a chain, with upload ranges in layer-major order even
/// when the source is read mip first.
struct Packed {
    bytes: Vec<u8>,
    parts: Vec<Range<usize>>,
}

impl Packed {
    fn new(count: usize, lengths: impl Iterator<Item = usize>) -> Result<Self, TextureFault> {
        let mut bytes = Vec::new();
        if count > 1 {
            let length = lengths.fold(0usize, usize::saturating_add);
            bytes.try_reserve_exact(length).map_err(|_| TextureFault::OutOfMemory)?;
        }
        Ok(Self { bytes, parts: vec![0..0; count] })
    }

    fn put(&mut self, index: usize, pixels: Vec<u8>) {
        let start = self.bytes.len();
        if self.parts.len() == 1 {
            self.bytes = pixels;
        } else {
            self.bytes.extend_from_slice(&pixels);
        }
        self.parts[index] = start..self.bytes.len();
    }

    fn decodes_directly(&self, format: wgpu::TextureFormat) -> bool {
        use wgpu::TextureFormat as F;
        self.parts.len() > 1 && matches!(format, F::Rgba8Unorm | F::Rgba8UnormSrgb | F::Rgba8Snorm)
    }

    fn decode(&mut self, index: usize, level: &StoredLevel, stored: &[u8], format: wgpu::TextureFormat, black: bool) -> Result<(), TextureFault> {
        // A single decoder allocation is already the backing. Narrower
        // formats must still go through RGBA8 before channel packing.
        if !self.decodes_directly(format) {
            self.put(index, decoded_layer(level, stored, format, black)?);
            return Ok(());
        }
        let start = self.bytes.len();
        let end = start.checked_add(rgba_bytes(level)).ok_or(TextureFault::OutOfMemory)?;
        self.bytes.resize(end, 0);
        let rgba = &mut self.bytes[start..end];
        decode_linear_layer_into(level.format, [level.width, level.height, level.depth], stored, level.palette, rgba).map_err(decode_fault)?;
        adjust_alpha_rgb(level, rgba, black);
        if format == wgpu::TextureFormat::Rgba8Snorm {
            for byte in rgba {
                *byte = byte.wrapping_sub(128);
            }
        }
        self.parts[index] = start..end;
        Ok(())
    }

    #[cfg(feature = "test-support")]
    fn trace_direct_decode(&self, format: wgpu::TextureFormat) {
        static TRACE: LazyLock<bool> = LazyLock::new(|| std::env::var_os("BLAM_TRACE_WAITING_IMAGES").is_some_and(|value| value == "1"));
        if self.decodes_directly(format) && *TRACE {
            println!("image_direct bytes={}", self.bytes.len());
        }
    }
}

fn unreadable(why: impl std::fmt::Display) -> TextureFault {
    TextureFault::Unreadable(why.to_string())
}

/// The source's name goes in front of the text, so the tag is not named here.
fn read_fault(error: TagLoadError) -> TextureFault {
    match error {
        TagLoadError::Changed { .. } => TextureFault::Changed,
        TagLoadError::Cancelled => TextureFault::Cancelled,
        TagLoadError::NotFound { .. } => unreadable("no such tag"),
        TagLoadError::Unreadable { why, .. } | TagLoadError::NotUsable { why, .. } => unreadable(why),
        TagLoadError::NoReference | TagLoadError::UnknownGroup(_) | TagLoadError::Cyclic { .. } => unreadable(error),
    }
}

/// Bytes of one face or layer of a level; of a volume, of all its slices.
fn layer_bytes(level: &StoredLevel) -> usize {
    (level.format.level_bytes(level.width, level.height) as usize).saturating_mul(level.depth.max(1) as usize)
}

fn rgba_bytes(level: &StoredLevel) -> usize {
    (level.width as usize).saturating_mul(level.height as usize).saturating_mul(level.depth.max(1) as usize).saturating_mul(4)
}

/// Byte ranges for the mip levels of one face or layer.
type LevelRanges = Vec<Range<usize>>;

/// Where each level of each face or layer of an image lies in the image's own
/// bytes, `[layer][level]`. A level is given as the bytes of one layer and the
/// length from the first byte of its first layer to the last byte of its last
/// ([`StoredLevel::at`]).
fn places(layers: usize, levels: impl Iterator<Item = (usize, usize)>) -> Vec<LevelRanges> {
    let mut places = vec![Vec::new(); layers];
    let mut start = 0;
    for (one, whole) in levels {
        let apart = whole.saturating_sub(one).checked_div(layers.saturating_sub(1)).unwrap_or(0);
        for (layer, places) in places.iter_mut().enumerate() {
            let at = start + layer * apart;
            places.push(at..at + one);
        }
        // An array with mips stores each layer's whole chain together, all else
        // level after level.
        start += if apart > one { one } else { whole };
    }
    places
}

/// The places of the stored `layers`, one layer's levels after the other's.
fn of_layers(places: &[LevelRanges], layers: &[u32]) -> Vec<Range<usize>> {
    layers.iter().filter_map(|layer| places.get(*layer as usize)).flatten().cloned().collect()
}

/// Only read the span containing the selected subresources. Cube face order
/// on the GPU differs from storage order, so the first part need not be first.
fn rebase_parts(parts: &mut [Range<usize>]) -> Range<usize> {
    let start = parts.iter().map(|p| p.start).min().unwrap_or(0);
    let end = parts.iter().map(|p| p.end).max().unwrap_or(0);
    if start != 0 {
        for part in parts {
            part.start -= start;
            part.end -= start;
        }
    }
    start..end
}

// ---------------------------------------------------------------------------
// Pictures of ours

/// A picture our own code made. Its layout stays the same after packing.
struct Picture {
    shape: TextureShape,
    size: [u32; 3],
    format: wgpu::TextureFormat,
    mips: u32,
    len: usize,
    parts: Vec<Range<usize>>,
    pixels: Mutex<PicturePixels>,
}

enum PicturePixels {
    Image(Arc<MadeImage>),
    Packed(TagBytes),
}

impl Picture {
    fn new(image: Arc<MadeImage>) -> Self {
        let (shape, layers) = match image.shape {
            ImageShape::Flat => (TextureShape::D2, 1),
            ImageShape::Cube => (TextureShape::Cube, 6),
            ImageShape::Volume { depth } => (TextureShape::D3, depth),
            ImageShape::Array { layers } => (TextureShape::D2Array, layers),
        };
        // A volume's slices go up together.
        let apart = if shape == TextureShape::D3 { 1 } else { layers.max(1) as usize };
        let mut parts = vec![0..0; apart * image.levels.len()];
        let mut start = 0;
        for (mip, level) in image.levels.iter().enumerate() {
            let one = level.len() / apart;
            for layer in 0..apart {
                parts[layer * image.levels.len() + mip] = start + layer * one..start + (layer + 1) * one;
            }
            start += level.len();
        }
        Self {
            shape,
            size: [image.width, image.height, layers],
            format: rgba8_format(image.texels),
            mips: image.levels.len() as u32,
            len: start,
            parts,
            pixels: Mutex::new(PicturePixels::Image(image)),
        }
    }
}

impl std::fmt::Debug for Picture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let [width, height, _] = self.size;
        write!(f, "Picture({:?} {width}x{height}, {:?}, {} levels)", self.shape, self.format, self.mips)
    }
}

impl TextureSource for Picture {
    fn load(&self) -> Result<TextureLevels, TextureFault> {
        let mut pixels = self.pixels.lock().unwrap_or_else(PoisonError::into_inner);
        let bytes = match &*pixels {
            PicturePixels::Packed(bytes) => TextureBytes::Shared(bytes.clone()),
            PicturePixels::Image(image) if self.mips == 1 && image.texels != ImageTexels::Signed => TextureBytes::Picture(Arc::clone(image)),
            PicturePixels::Image(image) => {
                let mut packed = Vec::new();
                packed.try_reserve_exact(self.len).map_err(|_| TextureFault::OutOfMemory)?;
                for level in &image.levels {
                    if image.texels == ImageTexels::Signed {
                        packed.extend(level.iter().map(|byte| byte.wrapping_sub(128)));
                    } else {
                        packed.extend_from_slice(level);
                    }
                }
                // TagBytes has 32-bit offsets. Keep the owned representation
                // for an image larger than it can hold.
                if packed.len() > u32::MAX as usize {
                    return Ok(self.levels(TextureBytes::Owned(packed)));
                }
                // TextureBytes exposes contiguous bytes; pack disjoint mips once
                // and let this source's original image go.
                let packed = TagBytes::of(packed);
                *pixels = PicturePixels::Packed(packed.clone());
                TextureBytes::Shared(packed)
            }
        };
        Ok(self.levels(bytes))
    }

    fn bytes(&self) -> usize {
        self.len
    }
}

impl Picture {
    fn levels(&self, bytes: TextureBytes) -> TextureLevels {
        let [width, height, layers] = self.size;
        TextureLevels { format: self.format, shape: self.shape, width, height, layers, mips: self.mips, bytes, parts: self.parts.clone() }
    }
}

/// Names a made picture by all that is in it.
fn made_key(image: &MadeImage) -> TextureKey {
    let MadeImage { shape, width, height, texels, levels } = image;
    let mut hasher = DefaultHasher::new();
    levels.hash(&mut hasher);
    TextureKey::of_made(&format!("picture, {shape:?} {width}x{height} {texels:?}"), hasher.finish())
}

/// One texel in every layer.
#[derive(Debug)]
struct OneColor {
    kind: TextureKind,
    rgba: [u8; 4],
}

impl TextureSource for OneColor {
    fn load(&self) -> Result<TextureLevels, TextureFault> {
        let shape = TextureShape::of(self.kind);
        let layers = if shape == TextureShape::Cube { 6 } else { 1 };
        Ok(TextureLevels {
            format: wgpu::TextureFormat::Rgba8Unorm,
            shape,
            width: 1,
            height: 1,
            layers,
            mips: 1,
            bytes: TextureBytes::Owned(self.rgba.repeat(layers as usize)),
            parts: (0..layers as usize).map(|layer| layer * 4..(layer + 1) * 4).collect(),
        })
    }

    fn bytes(&self) -> usize {
        4
    }
}

/// Each texel of the cube holds its own direction, packed to 0..1.
fn normalization_cube() -> MadeImage {
    const SIDE: usize = 64;
    let mut rgba = Vec::with_capacity(6 * SIDE * SIDE * 4);
    for face in 0..6 {
        for y in 0..SIDE {
            for x in 0..SIDE {
                let u = (x as f32 + 0.5) / SIDE as f32 * 2.0 - 1.0;
                let v = (y as f32 + 0.5) / SIDE as f32 * 2.0 - 1.0;
                let direction = match face {
                    0 => [1.0, -v, -u],
                    1 => [-1.0, -v, u],
                    2 => [u, 1.0, v],
                    3 => [u, -1.0, -v],
                    4 => [u, -v, 1.0],
                    _ => [-u, -v, -1.0],
                };
                let length = direction.iter().map(|axis: &f32| axis * axis).sum::<f32>().sqrt();
                rgba.extend(direction.map(|axis| ((axis / length * 0.5 + 0.5) * 255.0).round() as u8));
                rgba.push(255);
            }
        }
    }
    MadeImage { shape: ImageShape::Cube, width: SIDE as u32, height: SIDE as u32, texels: ImageTexels::Linear, levels: vec![rgba] }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(levels: &TextureLevels, index: usize) -> &[u8] {
        &levels.bytes[levels.parts[index].clone()]
    }

    fn test_level(format: BitmapFormat, side: u32) -> StoredLevel {
        use blam_tags::bitmap::P8Palette;
        use blam_tags::tag_files::{single_tag_file::TagFile, tag_fields::TagFieldData};
        let mut tag = TagFile::new(blam_tags::test_kits::definitions_root().join("halo3_mcc/bitmap.json")).unwrap();
        tag.root_mut().field_mut("processed pixel data").unwrap().set(TagFieldData::Data(vec![0])).unwrap();
        StoredLevel {
            at: tag.root().field("processed pixel data").unwrap().data_at().unwrap(),
            encoding: PixelEncoding::Plain,
            format,
            curve: BitmapCurve::Linear,
            level: 0,
            width: side,
            height: side,
            depth: 1,
            layers: 1,
            palette: P8Palette::Halo2,
        }
    }

    #[test]
    fn packed_vertex_light_requires_a_complete_linear_565_array() {
        use blam_tags::bitmap::StoredPixels;
        use blam_tags::tag_files::{single_tag_file::TagFile, tag_fields::TagFieldData};

        let mut tag = TagFile::new(blam_tags::test_kits::definitions_root().join("halo4_mcc/bitmap.json")).unwrap();
        tag.root_mut().field_mut("processed pixel data").unwrap().set(TagFieldData::Data(vec![0; 20])).unwrap();
        let at = tag.root().field("processed pixel data").unwrap().data_at().unwrap();
        let mut image = BitmapImageDef {
            width: 2, height: 1, depth: 5, format: Some(BitmapFormat::R5g6b5),
            pixels: Ok(StoredPixels { at, encoding: PixelEncoding::Plain }),
            ..BitmapImageDef::default()
        };
        image.bitmap_type.set(BitmapType::Array);
        image.curve.set(BitmapCurve::Linear);
        assert!(is_vertex_light_image(&image));
        assert!(!is_vertex_light_image(&BitmapImageDef { depth: 4, ..image.clone() }));
        assert!(!is_vertex_light_image(&BitmapImageDef { mipmap_count_excluding_highest: 1, ..image.clone() }));
        assert!(!is_vertex_light_image(&BitmapImageDef { format: Some(BitmapFormat::A8r8g8b8), ..image.clone() }));
        assert!(!is_vertex_light_image(&BitmapImageDef { width: 3, ..image.clone() }));
        image.curve.set(BitmapCurve::Srgb);
        assert!(!is_vertex_light_image(&image));
    }

    /// Where a level of a layer lies, for the three ways tags store them:
    /// `dxt1` cubes level by level, arrays layer by layer, volumes whole.
    #[test]
    fn levels_are_found_as_each_type_stores_them() {
        // A cube of 8 × 8, 4 × 4 and 2 × 2 `dxt1` faces: 32, 8 and 8 bytes.
        let cube = places(6, [(32, 192), (8, 48), (8, 48)].into_iter());
        assert_eq!(cube[0], [0..32, 192..200, 240..248]);
        assert_eq!(cube[5], [160..192, 232..240, 280..288]);
        // An array of three layers, each with its chain of 48 bytes.
        let array = places(3, [(32, 2 * 48 + 32), (8, 2 * 48 + 8), (8, 2 * 48 + 8)].into_iter());
        assert_eq!(array[0], [0..32, 32..40, 40..48]);
        assert_eq!(array[2], [96..128, 128..136, 136..144]);
        // Without mips the layers lie side by side.
        assert_eq!(places(3, [(32, 96)].into_iter()).concat(), [0..32, 32..64, 64..96]);
        // A flat image, or a volume whose slices count as one.
        assert_eq!(places(1, [(256, 256), (32, 32), (4, 4)].into_iter()).concat(), [0..256, 256..288, 288..292]);
        // The card's face 1 is the stored face 2, and one layer can be read
        // alone.
        let faces = of_layers(&cube, &CUBE_FACES);
        assert_eq!((faces.len(), faces[3].clone()), (18, 64..96));
        assert_eq!(of_layers(&array, &[1]), [48..80, 80..88, 88..96]);
        let mut selected = of_layers(&array, &[2, 1]);
        assert_eq!(rebase_parts(&mut selected), 48..144);
        assert_eq!(selected, [48..80, 80..88, 88..96, 0..32, 32..40, 40..48]);
    }

    /// A slot takes an image of its own kind, the first layer of an array or a
    /// cube for a flat one, and a flat one as an array of one; Halo CE and Halo
    /// 2 take their own kind only.
    #[test]
    fn a_slot_takes_what_its_game_binds() {
        use BitmapType::{Array, CubeMap, ThreeDimensional, TwoDimensional};
        use TextureKind::{Cube, D2, D2Array, D3};
        for own_type_only in [false, true] {
            for (stored, kind) in [(TwoDimensional, D2), (Array, D2Array), (CubeMap, Cube), (ThreeDimensional, D3)] {
                assert_eq!(layer_for(stored, kind, own_type_only), Some(None));
            }
            for (stored, kind) in [(TwoDimensional, Cube), (TwoDimensional, D3), (ThreeDimensional, D2), (CubeMap, D2Array), (Array, Cube)] {
                assert_eq!(layer_for(stored, kind, own_type_only), None);
            }
        }
        for (stored, kind, layer) in [(Array, D2, Some(0)), (CubeMap, D2, Some(0)), (TwoDimensional, D2Array, None)] {
            assert_eq!(layer_for(stored, kind, false), Some(layer));
            assert_eq!(layer_for(stored, kind, true), None);
        }
    }

    #[test]
    fn one_color_is_one_texture_a_kind() {
        let wrap = SamplerState::wrap();
        let white = TextureTable::constant(TextureKind::D2, WHITE, wrap);
        assert_eq!(white.key, TextureTable::constant(TextureKind::D2, WHITE, SamplerState::point_clamp()).key);
        for other in [TextureTable::constant(TextureKind::D2, ZERO, wrap), TextureTable::constant(TextureKind::Cube, WHITE, wrap)] {
            assert_ne!(white.key, other.key);
        }
        let cube = TextureTable::constant(TextureKind::Cube, [1, 2, 3, 4], wrap).source.load().unwrap();
        assert_eq!((cube.shape, cube.layers, cube.parts.len()), (TextureShape::Cube, 6, 6));
        assert!((0..6).all(|face| part(&cube, face) == [1, 2, 3, 4]));
    }

    #[test]
    fn empty_arrays_and_classic_black_defaults_have_distinct_coverage() {
        assert_eq!(picture_rgba(DefaultImage::Black, Some(GameId::Halo3)), ZERO);
        assert_eq!(picture_rgba(DefaultImage::OpaqueBlack, Some(GameId::Halo3)), [0, 0, 0, 255]);
        assert_eq!(picture_rgba(DefaultImage::Black, Some(GameId::Halo2)), [0, 0, 0, 255]);
    }

    /// The faces of a made picture's levels go up by face, a volume's slices
    /// together, and signed bytes lose their bias.
    #[test]
    fn a_made_picture_goes_up_whole() {
        let level = |texels: usize, first: u8| (0..6).flat_map(|face| [first + face; 4].repeat(texels)).collect::<Vec<u8>>();
        let cube = MadeImage { shape: ImageShape::Cube, width: 2, height: 2, texels: ImageTexels::Srgb, levels: vec![level(4, 10), level(1, 20)] };
        let source = Picture::new(Arc::new(cube.clone()));
        let up = source.load().unwrap();
        assert_eq!((up.format, up.layers, up.mips, up.parts.len()), (wgpu::TextureFormat::Rgba8UnormSrgb, 6, 2, 12));
        for face in 0..6 {
            assert_eq!(up.parts[face * 2], face * 16..(face + 1) * 16);
            assert_eq!(up.parts[face * 2 + 1], 96 + face * 4..96 + (face + 1) * 4);
            assert_eq!(part(&up, face * 2), &[10 + face as u8; 16]);
            assert_eq!(part(&up, face * 2 + 1), &[20 + face as u8; 4]);
        }
        let packed = up.bytes.as_ptr();
        drop(up);
        assert_eq!(source.load().unwrap().bytes.as_ptr(), packed);

        let volume = MadeImage {
            shape: ImageShape::Volume { depth: 2 },
            width: 1,
            height: 1,
            texels: ImageTexels::Signed,
            levels: vec![vec![128, 0, 255, 128, 129, 127, 1, 2], vec![130, 0, 255, 128]],
        };
        let up = Picture::new(Arc::new(volume)).load().unwrap();
        assert_eq!((up.shape, up.layers, up.mips, up.format), (TextureShape::D3, 2, 2, wgpu::TextureFormat::Rgba8Snorm));
        assert_eq!(up.parts, [0..8, 8..12]);
        assert_eq!(part(&up, 0), [0, 128, 127, 0, 1, 255, 129, 130]);
        assert_eq!(part(&up, 1), [2, 128, 127, 0]);

        let mut other = cube.clone();
        other.levels[1][0] ^= 1;
        assert_eq!(made_key(&cube), made_key(&cube.clone()));
        assert_ne!(made_key(&cube), made_key(&other));
    }

    #[test]
    fn an_unsigned_picture_and_single_decoded_part_keep_the_original_allocation() {
        let image = Arc::new(normalization_cube());
        let ptr = image.levels[0].as_ptr();
        let upload = Picture::new(image).load().unwrap();
        assert_eq!(upload.bytes.as_ptr(), ptr);
        let rgba = vec![1; 4096];
        let mut decoded = Packed::new(1, [rgba.len()].into_iter()).unwrap();
        let ptr = rgba.as_ptr();
        decoded.put(0, rgba);
        assert_eq!(decoded.bytes.as_ptr(), ptr);
    }

    #[test]
    fn packed_decode_preserves_alpha_and_signed_packing() {
        use wgpu::TextureFormat as F;
        let alpha = test_level(BitmapFormat::A8, 1);
        let signed = StoredLevel { format: BitmapFormat::Q8w8v8u8, ..alpha.clone() };
        for (level, format, stored, black, expected) in [
            (&alpha, F::Rgba8Unorm, &[39][..], false, &[255, 255, 255, 39][..]),
            (&alpha, F::Rgba8UnormSrgb, &[39][..], true, &[0, 0, 0, 39][..]),
            (&alpha, F::Rgba8Snorm, &[39][..], true, &[128, 128, 128, 167][..]),
            (&signed, F::Rgba8Snorm, &[128, 255, 0, 127][..], false, &[128, 255, 0, 127][..]),
            (&signed, F::Rg8Unorm, &[128, 255, 0, 127][..], false, &[0, 127][..]),
            (&signed, F::Rg8Snorm, &[128, 255, 0, 127][..], false, &[128, 255][..]),
        ] {
            let mut out = Packed::new(2, [4, 4].into_iter()).unwrap();
            let ptr = out.bytes.as_ptr();
            out.decode(0, level, stored, format, black).unwrap();
            out.decode(1, level, stored, format, black).unwrap();
            assert_eq!(out.bytes.as_ptr(), ptr);
            assert_eq!(out.parts, [0..expected.len(), expected.len()..2 * expected.len()]);
            assert_eq!(&out.bytes[out.parts[0].clone()], expected);
            assert_eq!(&out.bytes[out.parts[1].clone()], expected);
            let mut short = Packed::new(2, [4, 4].into_iter()).unwrap();
            assert!(matches!(short.decode(0, level, &[], format, black), Err(TextureFault::Unreadable(_))));
            assert_eq!(short.parts[0], 0..0);
        }
    }

    #[test]
    fn tiled_selection_preserves_gpu_cube_order_and_reuses_the_chain_allocation() {
        use blam_tags::bitmap::xbox360::{EndianSwap, SurfaceDef};
        let surface = SurfaceDef {
            width: 32, height: 32, depth: 1, texture_type: TextureType::CubeMap, bits_per_pixel: 8,
            block_width: 1, block_height: 1, tiled: false, endian_swap: EndianSwap::None,
            mipmap_count: 1, high_res_in_secondary: true,
        };
        let tiling = XenonTiling { surface, pair: None, secondary: None };
        let base: Vec<u8> = (0..6u8).flat_map(|face| vec![face; 0x2000]).collect();
        let tail = vec![7; 0xc000];
        let mut packed = Packed::new(12, [1024; 6].into_iter().chain([256; 6])).unwrap();
        let ptr = packed.bytes.as_ptr();
        let largest = test_level(BitmapFormat::A8, 32);
        let smaller = StoredLevel { width: 16, height: 16, level: 1, ..largest.clone() };
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let mut decoded = Packed::new(12, [4096; 6].into_iter().chain([1024; 6])).unwrap();
        let decoded_ptr = decoded.bytes.as_ptr();
        for (mip, buffer) in [&base[..], &tail[..]].into_iter().enumerate() {
            let level = [&largest, &smaller][mip];
            let reference = tiling.linear_level(buffer, mip as u32).unwrap();
            let one = reference.len() / 6;
            for (face, layer) in CUBE_FACES.into_iter().enumerate() {
                let layer_bytes = untile_layer(&tiling, buffer, mip as u32, layer).unwrap();
                let start = layer as usize * one;
                assert_eq!(layer_bytes, &reference[start..start + one]);
                decoded.decode(face * 2 + mip, level, &layer_bytes, format, true).unwrap();
                packed.put(face * 2 + mip, layer_bytes);
            }
        }
        assert_eq!(packed.bytes.as_ptr(), ptr);
        assert_eq!(decoded.bytes.as_ptr(), decoded_ptr);
        for face in 0..6 {
            assert_eq!(packed.parts[face * 2], face * 1024..(face + 1) * 1024);
            assert_eq!(packed.parts[face * 2 + 1], 6144 + face * 256..6144 + (face + 1) * 256);
            assert_eq!(packed.bytes[packed.parts[face * 2].start], face as u8);
        }
        for (stored, rgba) in packed.parts.into_iter().zip(decoded.parts) {
            assert_eq!(rgba, stored.start * 4..stored.end * 4);
            for (&alpha, texel) in packed.bytes[stored].iter().zip(decoded.bytes[rgba].as_chunks::<4>().0) {
                assert_eq!(texel, &[0, 0, 0, alpha]);
            }
        }
    }

    /// The middle of each face points along the face's axis.
    #[test]
    fn the_normalization_cube_points_outward() {
        let up = TextureTable::normalization(SamplerState::point_clamp()).source.load().unwrap();
        let axes = [(0, 255), (0, 0), (1, 255), (1, 0), (2, 255), (2, 0)];
        for (face, (axis, value)) in axes.into_iter().enumerate() {
            let middle = (32 * 64 + 32) * 4;
            assert_eq!(part(&up, face)[middle + axis], value, "face {face}");
        }
    }

    /// With the Halo 3 kit: a bitmap goes up with the levels it stores. The
    /// elite's head diffuse, built without mips, is one level (its eyes,
    /// which a made chain blurs far off); the helmet's goes up with all of
    /// its stored chain.
    #[test]
    fn a_decode_registers_its_bitmaps_levels() {
        use blam_sim::tag_files::test_kits::kit;
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let table = TextureTable::new(kit);
        let levels = |path: &str| {
            let key = tags.key((b"bitm", path)).unwrap_or_else(|why| panic!("{path}: {why}"));
            let stored = tags.runtime::<BitmapHeader>(&key, &()).unwrap_or_else(|why| panic!("{path}: {why}")).levels(0).len() as u32;
            let texture = table.get(&tags, &BitmapUse::Tag(key), 0, TextureKind::D2, SamplerState::wrap()).expect("a bitmap's texture");
            (texture.source.load().unwrap_or_else(|why| panic!("{path}: {why:?}")).mips, stored)
        };
        assert_eq!(levels(r"objects\characters\elite\bitmaps\newelitehead_diffuse"), (1, 1));
        let (helmet, stored) = levels(r"objects\characters\elite\bitmaps\elite_helmet_diffuse");
        assert!(stored > 1, "the helmet stores its chain ({stored})");
        assert_eq!(helmet, stored);
    }
}
