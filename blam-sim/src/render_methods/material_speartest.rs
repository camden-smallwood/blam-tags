//! The materials of a 1999 Halo CE ("Speartest") model. They stand in the
//! `mode` tag itself: each is a stack of up to eight maps, drawn one over the
//! other, every one with its own bitmap, scale and blend.
//!
//! [`SpeartestMaterial::passes`] is that stack as `blambeta.exe` draws it
//! (0x461AD0, and its Direct3D renderer), [`SpeartestMaterial::slots`] what the
//! picture without game shaders shows of it.

use blam_tags::bitmap::BitmapHeader;
use blam_tags::render_method::{BitmapAddressMode, BitmapFilterMode};
use blam_tags::{TagLoadError, TagStruct};

use crate::bitmaps::bitmap_images::{LodBias, Sampler};
use crate::render_methods::material_resolve::binding::SlotBitmap;
use crate::render_methods::material_resolve::slots::TextureSlot;
use crate::render_methods::material_resolve::textures::{DetailComposition, DetailFunction, MaterialTextures};
use crate::render_methods::render_method_forms::{BitmapUse, MethodBitmap};
use crate::tag_files::Tags;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::tag_fields::scale_or_one;

/// What a map is of (`type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeartestMapType {
    Diffuse,
    Detail,
    Reflection,
    Lightmap,
    /// Refraction and bump, which no kit model has and the game's own renderer
    /// treats as a detail map.
    Other,
}

/// What a color is multiplied by before the two are added.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpeartestBlendFactor {
    Zero,
    One,
    /// The other side's color: the picture's for the map, the map's for the
    /// picture.
    Color,
    InverseColor,
    /// The map's alpha.
    Alpha,
    InverseAlpha,
}

/// How a map goes over what is drawn before it (`mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpeartestBlend {
    /// Of the map.
    pub source: SpeartestBlendFactor,
    /// Of the picture below it.
    pub destination: SpeartestBlendFactor,
}

impl SpeartestBlend {
    pub const OPAQUE: Self = Self { source: SpeartestBlendFactor::One, destination: SpeartestBlendFactor::Zero };

    /// The number of `mode` is `destination * 6 + source`, with the first, a
    /// surface of nothing, taken by a second `opaque`: `blambeta.exe`'s tables
    /// 0x4BF314 and 0x4BF338. Most of the options have no name that says so.
    fn of_mode(mode: i128) -> Self {
        use SpeartestBlendFactor::{Alpha, Color, InverseAlpha, InverseColor, One, Zero};
        const FACTORS: [SpeartestBlendFactor; 6] = [Zero, One, Color, InverseColor, Alpha, InverseAlpha];
        let mode = mode.clamp(1, 35) as usize;
        Self { source: FACTORS[mode % 6], destination: FACTORS[mode / 6] }
    }

    /// Whether the map hides what is below it, but for its alpha.
    fn covers(self) -> bool {
        self == Self::OPAQUE
            || (self.destination == SpeartestBlendFactor::InverseAlpha
                && matches!(self.source, SpeartestBlendFactor::One | SpeartestBlendFactor::Alpha))
    }

    /// As a detail map's: `multiply`, and `double multiply`, which adds the two
    /// products of the colors.
    fn detail(self) -> Option<DetailFunction> {
        match (self.source, self.destination) {
            (SpeartestBlendFactor::Color, SpeartestBlendFactor::Zero) => Some(DetailFunction::Multiply),
            (SpeartestBlendFactor::Color, SpeartestBlendFactor::Color) => Some(DetailFunction::BiasedMultiply),
            _ => None,
        }
    }
}

/// What a texel is made of with the vertex's light (0x459B50).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeartestTexelLight {
    /// The texture alone.
    Alone,
    Multiplied,
    Added,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpeartestMap {
    pub kind: SpeartestMapType,
    pub blend: SpeartestBlend,
    pub light: SpeartestTexelLight,
    /// `None`: the map names no bitmap, or one that does not load.
    pub bitmap: Option<BitmapUse>,
    pub sampler: Sampler,
    /// How often it repeats over the surface's texture coordinates; a stored 0
    /// is 1 (`blambeta.exe` 0x461AD0).
    pub scale: [f32; 2],
    /// Added to the scaled coordinates. A coordinate that an object's function
    /// moves has 0, where the function is at rest.
    pub offset: [f32; 2],
    /// `multitexture`: the next map is not drawn, but goes into this one.
    pub with_next: bool,
    /// Whether the color, and the alpha, of the next map multiply this one's.
    pub multiplied: [bool; 2],
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpeartestMaterial {
    pub name: String,
    /// `double sided`: back faces draw too.
    pub double_sided: bool,
    /// `not lighted`: the self-illumination is all its light.
    pub unlit: bool,
    /// `structure mirror`: drawn among what blends, whatever its maps do.
    pub mirror: bool,
    pub self_illumination: [f32; 3],
    /// Which of its object's change colors its light is of: 0 the primary one,
    /// 1 the secondary. `None`: white.
    pub change_color: Option<u8>,
    /// In the order they are drawn.
    pub maps: Vec<SpeartestMap>,
}

/// The `materials` of a `mode` tag, by the number its parts name, or the one
/// that a `flag` is.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeartestMaterials(pub Vec<SpeartestMaterial>);

impl RuntimeTag for SpeartestMaterials {
    type Params = ();
    const LAYER: u8 = layer::MATERIAL;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own_raw()?;
        if cx.key().group == u32::from_be_bytes(*b"flag") {
            return Ok(Self(vec![read_material(cx, &tag.root())?]));
        }
        Ok(Self(tag.root().elements("materials").iter().map(|material| read_material(cx, material)).collect::<Result<_, _>>()?))
    }

    fn heap_bytes(&self) -> usize {
        self.0.capacity() * size_of::<SpeartestMaterial>()
            + self.0.iter().map(|material| material.name.capacity() + material.maps.capacity() * size_of::<SpeartestMap>()).sum::<usize>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

/// Whether `flags` of `of` has the option `name`.
fn has_flag(of: &TagStruct<'_>, name: &str) -> bool {
    of.read_flag_names("flags").is_some_and(|names| names.iter().any(|(_, set)| set == name))
}

fn read_material(cx: &BuildContext<'_>, material: &TagStruct<'_>) -> Result<SpeartestMaterial, TagLoadError> {
    let mut maps: Vec<_> = material.elements("maps").iter().map(|map| read_map(cx, map)).collect::<Result<_, _>>()?;
    // A lightmap is the light of what is drawn before it.
    if let Some(lightmap) = maps.iter().rposition(|map| map.kind == SpeartestMapType::Lightmap) {
        for map in &mut maps[..lightmap] {
            if map.light == SpeartestTexelLight::Multiplied {
                map.light = SpeartestTexelLight::Alone;
            }
        }
    }
    // With the object's functions at rest, at 0, `1-alpha` and its like are at
    // 1, which is the other color (0x43C8B0).
    let animated = material.read_enum_option("animated self-illumination mode");
    let color = if animated.is_some_and(|mode| mode.starts_with("1-")) { "animated self-illumination color" } else { "self-illumination color" };
    Ok(SpeartestMaterial {
        name: material.read_string("name").unwrap_or_default(),
        double_sided: has_flag(material, "double sided"),
        unlit: has_flag(material, "not lighted"),
        mirror: has_flag(material, "structure mirror"),
        self_illumination: material.rgb(color),
        change_color: (0..).zip(["primary change color", "secondary change color"]).find_map(|(color, flag)| has_flag(material, flag).then_some(color)),
        maps,
    })
}

fn read_map(cx: &BuildContext<'_>, map: &TagStruct<'_>) -> Result<SpeartestMap, TagLoadError> {
    let kind = match map.read_enum_option("type").as_deref() {
        Some("diffuse") => SpeartestMapType::Diffuse,
        Some("detail") => SpeartestMapType::Detail,
        Some("reflection") => SpeartestMapType::Reflection,
        Some("lightmap") => SpeartestMapType::Lightmap,
        _ => SpeartestMapType::Other,
    };
    let light = if kind == SpeartestMapType::Diffuse || has_flag(map, "vertex color") {
        SpeartestTexelLight::Multiplied
    } else if kind == SpeartestMapType::Lightmap || has_flag(map, "vertex color add") {
        SpeartestTexelLight::Added
    } else {
        SpeartestTexelLight::Alone
    };
    let address = if has_flag(map, "clamped") { BitmapAddressMode::Clamp } else { BitmapAddressMode::Wrap };
    // The nearest level of detail, never two (0x459B50).
    let filter = if has_flag(map, "unfiltered") { BitmapFilterMode::Point } else { BitmapFilterMode::Bilinear };
    let offset = |field: &str, moved_by: &str| {
        let still = map.read_enum_option(moved_by).is_none_or(|function| function == "off");
        if still { map.read_real(field).filter(|offset| offset.is_finite()).unwrap_or(0.0) } else { 0.0 }
    };
    Ok(SpeartestMap {
        kind,
        blend: SpeartestBlend::of_mode(map.read_int_any("mode").unwrap_or(0)),
        light,
        bitmap: read_bitmap(cx, map)?,
        sampler: Sampler { address: [address; 2], address_w: address, filter, mips: [None, None] },
        scale: ["u scale", "v scale"].map(|field| scale_or_one(map.read_real(field))),
        offset: [offset("u offset", "u texture animation"), offset("v offset", "v texture animation")],
        with_next: has_flag(map, "multitexture"),
        // The Direct3D renderer cannot add to a lit map (0x45B6E0) and draws it
        // alone; no kit model has another combination.
        multiplied: ["color multitexture mode", "alpha multitexture mode"]
            .map(|field| map.read_enum_option(field).as_deref() == Some("multiply")),
    })
}

fn read_bitmap(cx: &BuildContext<'_>, map: &TagStruct<'_>) -> Result<Option<BitmapUse>, TagLoadError> {
    let Some(reference) = map.reference("texture") else { return Ok(None) };
    let tags: &Tags = cx;
    let key = tags.key(reference)?;
    match cx.runtime::<BitmapHeader>(&key, &()) {
        Ok(_) => Ok(Some(BitmapUse::Tag(key))),
        Err(error @ (TagLoadError::Cancelled | TagLoadError::Changed { .. } | TagLoadError::Cyclic { .. })) => Err(error),
        Err(error) => {
            cx.note(error.to_string());
            Ok(Some(BitmapUse::Missing(key)))
        }
    }
}

impl SpeartestMaterial {
    /// Whether it blends into what is behind it: its first map does, as every
    /// later one lies on the first (0x461AD0).
    pub fn transparent(&self) -> bool {
        self.mirror || self.maps.first().is_some_and(|map| map.blend != SpeartestBlend::OPAQUE)
    }

    /// Whether it blends by its base bitmap's alpha: leaves, windows. Falling
    /// water does by two bitmaps' together ([`Self::second_alpha`]).
    pub fn blends_by_alpha(&self) -> bool {
        self.transparent() && self.maps.first().is_some_and(|map| map.kind == SpeartestMapType::Diffuse && map.blend.covers())
    }

    /// The map whose alpha multiplies the base's, where the surface blends by
    /// both.
    pub fn second_alpha(&self) -> Option<&SpeartestMap> {
        let (_, second) = self.passes().into_iter().next()?;
        second.filter(|_| self.blends_by_alpha() && self.maps[0].multiplied[1])
    }

    /// Its passes in order: the map each is of, and the one that goes into it.
    pub fn passes(&self) -> Vec<(&SpeartestMap, Option<&SpeartestMap>)> {
        let mut passes = Vec::new();
        let mut at = 0;
        while let Some(map) = self.maps.get(at) {
            passes.push((map, self.maps.get(at + 1).filter(|_| map.with_next)));
            while self.maps.get(at).is_some_and(|map| map.with_next) {
                at += 1;
            }
            at += 1;
        }
        passes
    }

    /// Its bitmaps by role, for the picture without game shaders.
    ///
    /// The base is the last diffuse map that hides those below it. Over a
    /// reflection that hides the surface a diffuse map only adds some light, and
    /// the reflection is the base (a visor). A stack of lights, which hides
    /// nothing, shows its first. The detail map goes with
    /// the blend it is drawn by, and one with another blend is left out, as are
    /// the other reflections and the offsets.
    pub fn slots(&self) -> MaterialTextures {
        let mut textures = MaterialTextures::default();
        let of = |kind| self.maps.iter().filter(move |map| map.kind == kind && map.bitmap.is_some());
        let base = of(SpeartestMapType::Diffuse).rfind(|map| map.blend.covers())
            .or_else(|| of(SpeartestMapType::Reflection).find(|map| map.blend == SpeartestBlend::OPAQUE))
            .or_else(|| of(SpeartestMapType::Diffuse).next());
        textures.set(TextureSlot::Base, base.and_then(slot));
        if let Some((map, function)) = of(SpeartestMapType::Detail).find_map(|map| Some((map, map.blend.detail()?))) {
            textures.set(TextureSlot::Detail, slot(map));
            textures.detail = DetailComposition { function, ..Default::default() };
        }
        if textures.slots.iter().all(Option::is_none) {
            textures.error = Some(format!("the material {} names no diffuse or detail map", self.name));
        }
        textures
    }
}

fn slot(map: &SpeartestMap) -> Option<SlotBitmap> {
    let map_bitmap = MethodBitmap { bitmap: map.bitmap.clone()?, image: 0, sampler: map.sampler, lod_bias: LodBias::NONE };
    Some(SlotBitmap { map: map_bitmap, scale: map.scale })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use blam_tags::bitmap::header::PixelEncoding;
    use blam_tags::game::GameId;
    use blam_tags::{TagKey, TagReferenceAt};

    use super::*;
    use crate::bitmaps::bitmap_images::TexelReader;
    use crate::models::render_models::render_model_geometry;
    use crate::tag_files::test_kits::{kit, kit_root};

    fn map(kind: SpeartestMapType, mode: i128, name: &str) -> SpeartestMap {
        let store = blam_tags::StoreId::of(std::path::Path::new("speartest materials"), None, None);
        let key = TagKey { group: u32::from_be_bytes(*b"bitm"), ..TagKey::kit_file(store, name) };
        let address = BitmapAddressMode::Wrap;
        SpeartestMap {
            kind, blend: SpeartestBlend::of_mode(mode), light: SpeartestTexelLight::Alone, bitmap: Some(BitmapUse::Tag(key)),
            sampler: Sampler { address: [address; 2], address_w: address, filter: BitmapFilterMode::Bilinear, mips: [None, None] },
            scale: [1.0; 2], offset: [0.0; 2], with_next: false, multiplied: [false; 2],
        }
    }

    fn material(maps: Vec<SpeartestMap>) -> SpeartestMaterial {
        SpeartestMaterial { name: "test".to_owned(), double_sided: false, unlit: false, mirror: false, self_illumination: [0.0; 3], change_color: None, maps }
    }

    fn shown(slots: &MaterialTextures, slot: TextureSlot) -> Option<&str> {
        match &slots.get(slot)?.map.bitmap {
            BitmapUse::Tag(key) => Some(key.name.as_str()),
            _ => None,
        }
    }

    /// The modes whose names say what they do.
    #[test]
    fn the_named_modes_blend_as_they_are_called() {
        use SpeartestBlendFactor::{Alpha, Color, InverseAlpha, InverseColor, One, Zero};
        let named = [
            (0, One, Zero), (1, One, Zero), (2, Color, Zero), (3, InverseColor, Zero), (7, One, One), (14, Color, Color),
            (20, Color, InverseColor), (31, One, InverseAlpha), (34, Alpha, InverseAlpha),
        ];
        for (mode, source, destination) in named {
            assert_eq!(SpeartestBlend::of_mode(mode), SpeartestBlend { source, destination }, "mode {mode}");
        }
    }

    #[test]
    fn a_multitexture_map_takes_the_next_into_its_pass() {
        let first = SpeartestMap { with_next: true, ..map(SpeartestMapType::Diffuse, 7, "a") };
        let last = first.clone();
        let two = material(vec![first, map(SpeartestMapType::Diffuse, 7, "b"), map(SpeartestMapType::Diffuse, 7, "c")]);
        assert_eq!(two.passes(), [(&two.maps[0], Some(&two.maps[1])), (&two.maps[2], None)]);
        let alone = material(vec![last]);
        assert_eq!(alone.passes(), [(&alone.maps[0], None)]);
    }

    #[test]
    fn the_base_is_the_last_picture_that_hides_those_below() {
        use SpeartestMapType::{Detail, Diffuse, Reflection};

        // A shiny surface: its reflection first, its own picture over it.
        let shiny = material(vec![map(Reflection, 1, "sky"), map(Detail, 14, "grain"), map(Diffuse, 31, "hull")]);
        let slots = shiny.slots();
        assert!(!shiny.transparent());
        assert_eq!(shown(&slots, TextureSlot::Base), Some("hull"));
        assert_eq!(shown(&slots, TextureSlot::Detail), Some("grain"));
        assert_eq!(slots.detail.function, DetailFunction::BiasedMultiply);

        // A visor: its own picture only adds to a reflection that covers it.
        let visor = material(vec![map(Reflection, 1, "amber"), map(Diffuse, 7, "face")]);
        assert_eq!(shown(&visor.slots(), TextureSlot::Base), Some("amber"));

        // Leaves blend by their own alpha; an added light does not.
        assert!(material(vec![map(Diffuse, 34, "leaf")]).blends_by_alpha());
        let water = SpeartestMap { with_next: true, ..map(Diffuse, 34, "water") };
        let second = SpeartestMap { offset: [0.5, 0.0], ..map(Diffuse, 34, "water") };
        assert_eq!(material(vec![water.clone(), second.clone()]).second_alpha(), None, "its alpha is not asked for");
        let both = material(vec![SpeartestMap { multiplied: [false, true], ..water }, second.clone()]);
        assert!(both.blends_by_alpha());
        assert_eq!(both.second_alpha(), Some(&second));
        assert_eq!(material(vec![map(Diffuse, 34, "leaf"), second]).second_alpha(), None, "a pass of its own");
        assert!(!shiny.blends_by_alpha());
        assert!(!material(vec![map(Diffuse, 7, "beam")]).blends_by_alpha());

        // Lights hide nothing: the first stays.
        let lights = material(vec![map(Diffuse, 7, "beam"), map(Diffuse, 7, "dust")]);
        assert!(lights.transparent());
        assert_eq!(shown(&lights.slots(), TextureSlot::Base), Some("beam"));

        assert!(material(Vec::new()).slots().error.is_some());
    }

    /// Every model of the kit that has something to draw gives batches whose
    /// materials are the model's own, and every material shows a picture whose
    /// texels can be read.
    #[test]
    fn every_kit_model_shows_its_own_materials() {
        let Some((root, kit)) = kit_root(GameId::HaloCeSpeartest).zip(kit(GameId::HaloCeSpeartest)) else { return };
        let tags = kit.tags();
        let (mut models, mut empty, mut textures) = (0, 0, BTreeSet::new());
        for file in std::fs::read_dir(root.join("models")).expect("the kit's models") {
            let name = file.expect("a file").file_name().into_string().expect("a name");
            let tag = blam_tags_definitions::runtime::TagReference { group: Some(u32::from_be_bytes(*b"mode")), path: name.clone() };
            let model = match render_model_geometry(&tag, None, &tags) {
                Ok(model) => model,
                Err(error) => {
                    let regions = tags.raw(&tag).expect("a readable tag").root().elements("regions").len();
                    assert_eq!(regions, 0, "{name}: {error}");
                    empty += 1;
                    continue;
                }
            };
            models += 1;
            assert_eq!(model.game, Some(GameId::HaloCeSpeartest), "{name}");
            assert!(model.detail_levels.is_some(), "{name}");
            let materials = tags.runtime::<SpeartestMaterials>(&tag, &()).expect("materials");
            for batch in &model.batches {
                let material = &model.materials[usize::from(batch.material_index)];
                assert_eq!((material.in_model, material.shader_path.as_str()), (Some(batch.material_index), name.as_str()));
                let material = &materials.0[usize::from(batch.material_index)];
                let slots = material.slots();
                let Some(base) = slots.get(TextureSlot::Base) else {
                    // A few materials the artists left out name no bitmap, and
                    // chrome is a reflection alone.
                    let has_picture = |map: &SpeartestMap| matches!(map.kind, SpeartestMapType::Diffuse | SpeartestMapType::Detail) && map.bitmap.is_some();
                    assert!(!material.maps.iter().any(has_picture), "{name}: {material:?} shows nothing");
                    continue;
                };
                if let BitmapUse::Tag(key) = &base.map.bitmap {
                    let header = tags.runtime::<BitmapHeader>(key, &()).expect("a header");
                    let texels = TexelReader::load(&tags, &header, base.map.image, 0).unwrap_or_else(|error| panic!("{}: {error}", key.name));
                    let [width, height] = texels.size();
                    assert!(width > 0 && height > 0);
                    textures.insert(key.name.as_str().to_owned());
                }
            }
        }
        eprintln!("{models} models, {empty} without regions, {} base textures", textures.len());
        assert!(models > 0 && !textures.is_empty());
    }

    /// The best form of a kit bitmap decodes the same by its header as by the
    /// whole tag, at every image and level, and each level looks like the one
    /// above it: the largest has another byte order than the rest.
    #[test]
    fn every_kit_bitmap_reads_alike_both_ways() {
        use blam_tags::bitmap::decode::decode_to_rgba8;
        let Some((root, kit)) = kit_root(GameId::HaloCeSpeartest).zip(kit(GameId::HaloCeSpeartest)) else { return };
        let tags = kit.tags();
        // How far a level is from the one above made half as large, texel by
        // texel: averages alone can agree for the wrong byte order.
        let unlike = |above: &[u8], width: u32, level: &[u8], [across, down]: [u32; 2]| {
            let mut off = 0.0;
            for (at, texel) in level.as_chunks::<4>().0.iter().enumerate() {
                let (x, y) = (at as u32 % across * 2, at as u32 / across * 2);
                for (channel, value) in texel.iter().enumerate() {
                    let four = [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)];
                    let sum: f32 = four.iter().map(|(x, y)| f32::from(above[(y * width + x) as usize * 4 + channel])).sum();
                    off += (sum / 4.0 - f32::from(*value)).abs();
                }
            }
            off / (across * down * 4) as f32
        };
        let (mut images, mut below, mut clear) = (0, 0, 0);
        for file in std::fs::read_dir(root.join("bitmaps")).expect("the kit's bitmaps") {
            let name = file.expect("a file").file_name().into_string().expect("a name");
            let tag = TagReferenceAt { group: u32::from_be_bytes(*b"bitm"), name: &name };
            let header = tags.runtime::<BitmapHeader>(tag, &()).unwrap_or_else(|error| panic!("{name}: {error}"));
            if header.images.is_empty() {
                continue;
            }
            let raw = tags.raw(tag).expect("a readable tag");
            let bitmap = blam_tags::bitmap::Bitmap::new(&raw).unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(bitmap.len(), header.images.len(), "{name}");
            for index in 0..bitmap.len() {
                let whole = bitmap.image(index).expect("an image");
                let format = whole.format().expect("a known format");
                let levels = header.levels(index as u32);
                assert_eq!(levels.len() as u32, whole.mipmap_levels(), "{name}: image {index}");
                let mut pixels = whole.pixel_bytes().expect("its pixels");
                let mut above: Option<(Vec<u8>, u32)> = None;
                let Some(PixelEncoding::BigEndian(swap)) = levels.first().map(|level| &level.encoding) else {
                    panic!("{name}: image {index} is read as another game's");
                };
                for level in &levels {
                    let bytes = tags.read_data(&level.at).expect("its bytes");
                    let read = blam_tags::bitmap::level::decode_level(level, &bytes).expect("its texels").rgba;
                    let (texels, rest) = pixels.split_at(format.level_bytes(level.width, level.height) as usize);
                    pixels = rest;
                    let decoded = decode_to_rgba8(format, level.width, level.height, texels, bitmap.p8_palette()).expect("its texels");
                    assert!(read == decoded, "{name}: image {index}, level {}", level.level);
                    // A smaller level read the other way round is no more like
                    // the one above. The smallest have too few texels to say.
                    let size = [level.width, level.height];
                    if level.width.min(level.height) >= 4
                        && let Some((above, width)) = &above
                    {
                        let mut turned = texels.to_vec();
                        swap.apply(&mut turned);
                        let turned = decode_to_rgba8(format, level.width, level.height, &turned, bitmap.p8_palette()).expect("its texels");
                        let (as_read, turned) = (unlike(above, *width, &read, size), unlike(above, *width, &turned, size));
                        assert!(as_read <= turned, "{name}: image {index}, level {}: {as_read} off, {turned} turned", level.level);
                        below += 1;
                        clear += u32::from(as_read < turned);
                    }
                    above = Some((read, level.width));
                }
                images += 1;
            }
        }
        eprintln!("{images} images; {clear} of {below} smaller levels fit the one above better as read");
        assert!(images > 0 && clear > 0);
    }
}
