//! The `bitmap` tag as views keep it: its header, finished as the game
//! finishes it at load, without a pixel. Pixels are read a level at a time from
//! where the header says they are.

use std::fmt::Display;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

use blam_tags::bitmap::level::{ThumbnailImage, decode_level, downscale_rgba};
use blam_tags::bitmap::{
    BitmapDataFlags, BitmapFault, BitmapFormat, BitmapHeader, BitmapImageDef, BitmapSequence, BitmapSprite, BitmapType, BitmapUsageOverride, PixelEncoding,
    PixelId, StoredLevel, StoredPixels,
};
use blam_tags::game::GameId;
use blam_tags::{TagStruct, TagVersion};

use crate::bitmaps::bitmap_rules::PastEnd;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::{TagLoadError, Tags};

impl RuntimeTag for BitmapHeader {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        let skim = cx.own_skim()?;
        let root = skim.root();
        let mut header = BitmapHeader::read(&root, PixelId(0)).map_err(|error| TagLoadError::NotUsable {
            file: format!("{}.bitmap", cx.key().name),
            why: error.to_string().into(),
        })?;
        bitmap_postprocess(&mut header, cx.game(), &root);
        header.pixel_id = pixel_id(skim.version(), &root, &header);
        Ok(header)
    }

    fn heap_bytes(&self) -> usize {
        let sequences = |list: &Vec<BitmapSequence>| {
            let inside: usize =
                list.iter().map(|sequence| sequence.name.capacity() + sequence.sprites.capacity() * size_of::<BitmapSprite>()).sum();
            list.capacity() * size_of::<BitmapSequence>() + inside
        };
        self.images.capacity() * size_of::<BitmapImageDef>()
            + self.usage_overrides.capacity() * size_of::<BitmapUsageOverride>()
            + sequences(&self.sequences)
            + sequences(&self.manual_sequences)
    }
}

/// Which pixels the tag holds at `version`. A file and a package member are
/// told by their stamp. An open document is told by its pixel bytes and the
/// shape of its images, so an edited sprite or flag keeps the texture.
fn pixel_id(version: &TagVersion, root: &TagStruct<'_>, header: &BitmapHeader) -> PixelId {
    /// For a disk that could not say what the file is: never the same pixels.
    static UNKNOWN: AtomicU64 = AtomicU64::new(0);

    let mut hasher = DefaultHasher::new();
    match version {
        // The stamp keeps its parts to itself; printed it shows them all.
        TagVersion::File(stamp) if version.same(version) => (0u8, format!("{stamp:?}")).hash(&mut hasher),
        TagVersion::File(_) => (1u8, UNKNOWN.fetch_add(1, Ordering::Relaxed)).hash(&mut hasher),
        TagVersion::Packed(mount) => (2u8, mount).hash(&mut hasher),
        TagVersion::Document { id, revision } => {
            3u8.hash(&mut hasher);
            let mut read = false;
            let mut plain = false;
            let mut tiled = false;
            let mut plate = false;
            for image in &header.images {
                let shape = (image.width, image.height, image.depth, image.bitmap_type.get(), image.format, image.curve.get());
                shape.hash(&mut hasher);
                image.mipmap_count_excluding_highest.hash(&mut hasher);
                match &image.pixels {
                    Ok(StoredPixels { encoding: PixelEncoding::Plain, .. }) => {
                        plain = true;
                        (0u8, image.pixels_offset).hash(&mut hasher);
                    }
                    Ok(StoredPixels { encoding: PixelEncoding::Tiled(_), .. }) => {
                        tiled = true;
                        1u8.hash(&mut hasher);
                    }
                    Ok(StoredPixels { encoding: PixelEncoding::Plate { sheet, rect }, .. }) => {
                        plate = true;
                        (2u8, sheet, rect).hash(&mut hasher);
                    }
                    Err(_) => 3u8.hash(&mut hasher),
                }
            }
            for name in [plain.then_some("processed pixel data"), plate.then_some("compressed color plate data")].into_iter().flatten() {
                if let Some(bytes) = root.field_path(name).and_then(|field| field.data_shared()) {
                    bytes[..].hash(&mut hasher);
                    read = true;
                }
            }
            // Xbox 360 pixels lie in resources: any edit counts as new ones.
            if tiled || !read {
                (id, revision).hash(&mut hasher);
            }
        }
        TagVersion::Missing => 4u8.hash(&mut hasher),
    }
    PixelId(hasher.finish())
}

/// A classic bitmap group's `type`, as far as the load step asks for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GroupType {
    Textures,
    Sprites,
    Interface,
}

impl GroupType {
    fn read(root: &TagStruct<'_>) -> Self {
        match root.read_enum_option("type").as_deref() {
            Some("sprites") => Self::Sprites,
            Some("interface bitmaps") => Self::Interface,
            _ => Self::Textures,
        }
    }
}

/// What the game's own step changes in a bitmap at load: Halo CE 0x57C040,
/// Halo 2 0x61C770. From Halo 3 on the step only checks, and works out runtime
/// pointers and sizes.
fn bitmap_postprocess(header: &mut BitmapHeader, game: Option<GameId>, root: &TagStruct<'_>) {
    match game {
        Some(GameId::HaloCe) => {
            let group = GroupType::read(root);
            finish_sequences(&mut header.sequences, group);
            finish_images(&mut header.images, group);
        }
        Some(GameId::Halo2) => {
            let group = GroupType::read(root);
            // 0x61C806: a lone sequence of a bitmap that is no sprite sheet
            // goes. Every one in the kit is "all images from the first".
            if group != GroupType::Sprites && header.sequences.len() == 1 {
                header.sequences.clear();
            }
            finish_sequences(&mut header.sequences, group);
            read_from_color_plate(header, group, root);
            finish_halo2_images(&mut header.images, group);
        }
        Some(
            GameId::Halo2Amp
            | GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::CampaignEvolved
            | GameId::Halo5,
        )
        | None => {}
    }
}

/// The sequences of a sprite sheet name no run of images (Halo 2 0x61CA3F), and
/// a last sequence with neither images nor sprites goes, once (0x61CA83). It
/// counts wherever a sequence number is taken modulo their count.
fn finish_sequences(sequences: &mut Vec<BitmapSequence>, group: GroupType) {
    if group == GroupType::Sprites {
        for sequence in &mut *sequences {
            sequence.first_bitmap_index = 0;
            sequence.bitmap_count = 0;
        }
    }
    if sequences.last().is_some_and(|last| last.bitmap_count == 0 && last.sprites.is_empty()) {
        sequences.pop();
    }
}

/// The Halo CE texture maker gives interface bitmaps their largest level only
/// (0x716C70).
fn finish_images(images: &mut [BitmapImageDef], group: GroupType) {
    if group != GroupType::Interface {
        return;
    }
    for image in images {
        if image.bitmap_type.get() == BitmapType::TwoDimensional {
            image.mipmap_count_excluding_highest = 0;
        }
    }
}

/// MCC marks interface bitmaps linear (0x61C8D8) and caps the stored mip count
/// before creating each texture (0xA79E60 -> 0xA959A0). Halo 2's cubes and
/// volumes store whole levels in order, so this does not move the kept levels.
fn finish_halo2_images(images: &mut [BitmapImageDef], group: GroupType) {
    for image in images {
        if group == GroupType::Interface {
            image.flags.set(BitmapDataFlags::Linear, true);
        }
        let [width, height, depth] = [u32::from(image.width), u32::from(image.height), u32::from(image.depth).max(1)];
        let limit = if image.flags.contains(BitmapDataFlags::Linear)
            || ![width, height, depth].into_iter().all(u32::is_power_of_two)
        {
            0
        } else {
            let divisor = if matches!(image.format, Some(BitmapFormat::Dxt1 | BitmapFormat::Dxt3 | BitmapFormat::Dxt5)) { 4 } else { 1 };
            (width / divisor).max(height / divisor).max(depth).ilog2() as i8
        };
        image.mipmap_count_excluding_highest = image.mipmap_count_excluding_highest.clamp(0, limit);
    }
}

/// Halo 2 throws pictures stored with 16 bits a texel away and makes them again
/// from the artist's picture in the tag, at 32 bits (0x61D620, 0x5F4630), so
/// none of them shows the steps of 4, 5 or 6 bits.
///
/// Taken from the plate here: a single flat picture as large as the plate and
/// of the plain usage, whose pixels are the plate's own but for the storage
/// format. The rest of the kit's 53 such bitmaps are `a8y8`, which loses
/// nothing to its format, and one sheet of sprites that tool packs anew,
/// `effects\bitmaps\energy\spark_c_flak`: those keep their stored pixels.
fn read_from_color_plate(header: &mut BitmapHeader, group: GroupType, root: &TagStruct<'_>) {
    if !header.has_color_plate {
        return;
    }
    let [image] = header.images.as_mut_slice() else { return };
    let side = |name| root.read_int_any(name).and_then(|side| u32::try_from(side).ok());
    let (Some(width), Some(height)) = (side("color plate width"), side("color plate height")) else { return };
    let Some(plate) = root.field("compressed color plate data").and_then(|field| field.data_at()) else { return };

    let made_again = matches!(
        image.format,
        Some(BitmapFormat::Ay8 | BitmapFormat::A8y8 | BitmapFormat::R5g6b5 | BitmapFormat::A1r5g5b5 | BitmapFormat::A4r4g4b4)
    );
    let whole_plate = group != GroupType::Sprites
        && image.bitmap_type.get() == BitmapType::TwoDimensional
        && [u32::from(image.width), u32::from(image.height)] == [width, height];
    // The other usages, a blur, a sharpening and an alpha bias change the
    // picture on its way from the plate.
    let unchanged = root.read_enum_option("usage").as_deref() == Some("default")
        && ["sharpen amount", "blur filter size", "alpha bias"].iter().all(|name| root.read_real(name).unwrap_or(0.0) == 0.0);
    if !(made_again && whole_plate && unchanged) {
        return;
    }

    image.pixels = Ok(StoredPixels { at: plate, encoding: PixelEncoding::Plate { sheet: [width, height], rect: [0, 0, width, height] } });
}

/// One image small enough for a cell of `edge` points: its smallest stored
/// level that covers the edge, decoded and scaled down to fit. An image number
/// past the end shows the last image, whatever the game does with it: a stale
/// number should cost the wrong picture, not the whole one.
pub fn decode_thumbnail(tags: &Tags, header: &BitmapHeader, image: u32, edge: u32) -> Result<ThumbnailImage, TagLoadError> {
    let image = readable_image(header, image, PastEnd::Last)?;
    let level = header.level_covering(image, edge).ok_or_else(|| not_usable("the image has no levels"))?;
    let rgba = read_level(tags, &level)?;
    if level.width.max(level.height) <= edge {
        return Ok(ThumbnailImage { rgba, width: level.width as usize, height: level.height as usize });
    }
    let (rgba, width, height) = downscale_rgba(&rgba, level.width, level.height, edge);
    if width == 0 || height == 0 {
        return Err(not_usable("the image is empty"));
    }
    Ok(ThumbnailImage { rgba, width, height })
}

/// The image `number` names, if its pixels can be read.
pub(super) fn readable_image(header: &BitmapHeader, number: u32, rule: PastEnd) -> Result<u32, TagLoadError> {
    let (number, image) = header.image(number, rule).ok_or_else(|| not_usable(format!("there is no image {number}")))?;
    match &image.pixels {
        Ok(_) => Ok(number),
        Err(fault) => Err(not_usable(format!("image {number}: {}", fault_text(*fault)))),
    }
}

/// The level's bytes, and only those, read and decoded: RGBA8 of `level.width`
/// by `level.height` texels, the first face, layer or slice where there are
/// more.
pub(super) fn read_level(tags: &Tags, level: &StoredLevel) -> Result<Vec<u8>, TagLoadError> {
    let error = |why: String| TagLoadError::NotUsable {
        file: level.at.tag().map_or_else(|| "bitmap".to_owned(), |tag| format!("{}.{}", tag.name, tag.group_name)),
        why: why.into(),
    };
    let bytes = tags.read_data(&level.at)?;
    let mut rgba = decode_level(level, &bytes).map_err(|why| error(why.to_string()))?.rgba;
    let first = level.width as usize * level.height as usize * 4;
    if first == 0 || rgba.len() < first {
        return Err(error(fault_text(BitmapFault::TooShort).to_owned()));
    }
    rgba.truncate(first);
    Ok(rgba)
}

/// The header does not know its tag's name: whoever asked does.
pub(super) fn not_usable(why: impl Display) -> TagLoadError {
    TagLoadError::NotUsable { file: "bitmap".to_owned(), why: why.to_string().into() }
}

fn fault_text(fault: BitmapFault) -> &'static str {
    match fault {
        BitmapFault::NoPixels => "it has no pixels",
        BitmapFault::UnknownFormat => "its format is not one this reader knows",
        BitmapFault::TooShort => "it has fewer bytes than its size needs",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::typed_enums::Enum;
    use blam_tags::{TagFieldData, TagFile};

    /// A sequence by its run of images and its number of sprites.
    fn sequence(first: i16, count: i16, sprites: usize) -> BitmapSequence {
        BitmapSequence { first_bitmap_index: first, bitmap_count: count, sprites: vec![BitmapSprite::default(); sprites], ..Default::default() }
    }

    fn finished(mut sequences: Vec<BitmapSequence>, group: GroupType) -> Vec<(i16, i16, usize)> {
        finish_sequences(&mut sequences, group);
        sequences.iter().map(|sequence| (sequence.first_bitmap_index, sequence.bitmap_count, sequence.sprites.len())).collect()
    }

    /// One empty last sequence goes, not two and none before the last; a sprite
    /// sheet's runs of images are cleared before that is asked, so a last
    /// sequence with a run but no sprites goes there and stays elsewhere.
    #[test]
    fn an_empty_last_sequence_goes_once() {
        let empty = || sequence(-1, 0, 0);
        assert_eq!(finished(vec![sequence(0, 2, 0), empty(), empty()], GroupType::Textures), [(0, 2, 0), (-1, 0, 0)]);
        assert_eq!(finished(vec![empty(), sequence(0, 1, 0)], GroupType::Textures), [(-1, 0, 0), (0, 1, 0)]);
        let sheet = || vec![sequence(3, 1, 4), sequence(4, 1, 0)];
        assert_eq!(finished(sheet(), GroupType::Sprites), [(0, 0, 4)]);
        assert_eq!(finished(sheet(), GroupType::Interface), [(3, 1, 4), (4, 1, 0)]);
        assert!(finished(Vec::new(), GroupType::Sprites).is_empty());
    }

    #[test]
    fn interface_pictures_keep_their_largest_level_only() {
        let mips = |group| {
            let flat = Enum::from_variant(BitmapType::TwoDimensional);
            let mut images = [BitmapImageDef { bitmap_type: flat, mipmap_count_excluding_highest: 5, ..Default::default() }];
            finish_images(&mut images, group);
            images[0].mipmap_count_excluding_highest
        };
        assert_eq!(mips(GroupType::Interface), 0);
        assert_eq!(mips(GroupType::Sprites), 5, "control");
        assert_eq!(mips(GroupType::Textures), 5, "control");
    }

    #[test]
    fn halo2_only_keeps_levels_the_texture_can_upload() {
        let make = |width, height, depth, format, mips, linear| BitmapImageDef {
            width, height, depth, format: Some(format), mipmap_count_excluding_highest: mips,
            flags: if linear { blam_tags::typed_enums::Flags::from_slice(&[BitmapDataFlags::Linear]) } else { Default::default() },
            ..Default::default()
        };
        let mut images = [
            make(128, 32, 1, BitmapFormat::Dxt5, 7, false),
            make(128, 32, 1, BitmapFormat::Dxt5, 3, false),
            make(36, 32, 1, BitmapFormat::Dxt5, 3, false),
            make(128, 32, 1, BitmapFormat::Dxt5, 3, true),
            make(2, 1, 1, BitmapFormat::Dxt5, 3, false),
            make(4, 8, 16, BitmapFormat::Dxt5, 7, false),
            make(4, 8, 3, BitmapFormat::A8r8g8b8, 4, false),
            make(8, 8, 1, BitmapFormat::A8r8g8b8, 4, false),
        ];
        finish_halo2_images(&mut images, GroupType::Textures);
        assert_eq!(images.each_ref().map(|image| image.mipmap_count_excluding_highest), [5, 3, 0, 0, 0, 4, 0, 3]);
        finish_halo2_images(&mut images, GroupType::Interface);
        assert!(images.iter().all(|image| image.flags.contains(BitmapDataFlags::Linear) && image.mipmap_count_excluding_highest == 0));
    }

    #[test]
    fn a_document_revision_only_changes_texture_identity_if_its_pixels_change() {
        let mut tag = TagFile::new(blam_tags::test_kits::definition("halo3_mcc/bitmap.json")).unwrap();
        let processed = "processed pixel data";
        let set_pixels = |tag: &mut TagFile, bytes: Vec<u8>| {
            tag.root_mut().field_path_mut(processed).unwrap().set(TagFieldData::Data(bytes)).unwrap();
        };
        set_pixels(&mut tag, vec![1, 2, 3, 4]);
        let root = tag.root();
        let at = root.field_path(processed).unwrap().data_at().unwrap();
        let mut header = BitmapHeader {
            images: vec![BitmapImageDef {
                width: 2,
                height: 2,
                format: Some(BitmapFormat::Y8),
                pixels: Ok(StoredPixels { at, encoding: PixelEncoding::Plain }),
                ..Default::default()
            }],
            ..Default::default()
        };
        let document = |revision| TagVersion::Document { id: 1, revision };
        let before = pixel_id(&document(1), &root, &header);
        header.sprite_spacing = 8;
        header.sequences.push(sequence(0, 1, 0));
        header.images[0].pixels_size = 4;
        assert_eq!(pixel_id(&document(2), &root, &header), before);
        set_pixels(&mut tag, vec![1, 2, 3, 5]);
        assert_ne!(pixel_id(&document(3), &tag.root(), &header), before);
    }
}
