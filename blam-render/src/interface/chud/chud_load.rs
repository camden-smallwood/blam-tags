//! What a HUD's widgets draw with, read from the kit: each one's bitmap and
//! shader, as its game reads them.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex, PoisonError};

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::{PassResult, ShaderSession};
use blam_sim::interface::chud::chud_bitmaps::{WidgetBitmap, WidgetImage, meter_rounds, widget_frame, widget_image};
use blam_sim::interface::chud::chud_definitions::{HudDefinition, Render, ScreenMode, Widget, WidgetKind};
use blam_sim::interface::chud::chud_globals_definitions::HudGlobals;
use blam_sim::interface::chud::chud_layout::{ELITE, Values};
use blam_sim::interface::chud::chud_text::HudText;
use blam_sim::interface::chud::hud_interfaces_halo1::{CeLook, Multitexture};
use blam_sim::interface::chud::new_hud_definitions_halo2::{SPLIT_ART, SpecialHudType};
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_sim::tag_files::Tags;
use blam_tags::game::GameId;
use blam_tags::tag_files::TagFileName;
use blam_tags::{StoreId, TagKey, TagVersion};

use super::chud_draw::widget_string;
use super::chud_shader_definitions::{HudPass, engine_request};
use super::chud_shaders_halo1::{ce_hud_pass, ce_passes, ce_request};
use super::chud_shaders_halo2::{DAMAGE_TIMER, H2Shading, H2Source, REMEMBERED_SHIELD, SIDE_CHANNELS, ShaderMap};
use crate::cache::texture_table::TextureTable;
use crate::rasterizer::SamplerState;
use crate::render_methods::material_build::fault_text;
use crate::render_methods::render_method_submit::MaterialTexture;

/// A HUD's bitmaps and shaders, by collection and widget.
#[derive(Clone, Default)]
pub struct HudArt {
    pub(super) images: HashMap<WidgetKey, Arc<BitmapArt>>,
    pub(super) h2_shading: HashMap<WidgetKey, Arc<H2Shading>>,
    pub(super) h2_screen_readers: HashSet<WidgetKey>,
    pub(super) passes: BTreeMap<String, Arc<PassArt>>,
    /// The bitmaps of Halo CE's multitexture overlays.
    pub(super) ce_maps: HashMap<WidgetKey, Arc<[ShaderMap]>>,
    h2: BTreeMap<String, Arc<H2Art>>,
    additional_inputs: BTreeSet<&'static str>,
    animated: bool,
    store: Option<StoreId>,
    textures: Option<TextureTable>,
    texts: Option<Arc<TextArt>>,
}

type WidgetKey = (usize, usize);

#[derive(Clone, PartialEq, Eq, Hash)]
struct ImageRequest {
    path: String,
    sequence: usize,
    manual: Option<[u32; 4]>,
    meter: bool,
    ce: bool,
    halo2: bool,
    split: bool,
}

pub(super) struct ArtImage {
    pub image: WidgetImage,
    pub texture: MaterialTexture,
}

pub(super) struct BitmapArt {
    request: ImageRequest,
    key: TagKey,
    version: TagVersion,
    normal: Option<ArtImage>,
    elite: Option<ArtImage>,
}

impl BitmapArt {
    pub fn image(&self, elite: bool) -> Option<&ArtImage> {
        self.elite.as_ref().filter(|_| elite).or(self.normal.as_ref())
    }
}

pub(super) struct PassArt {
    translated: Option<PassResult>,
    pub draw: Result<Arc<HudPass>, String>,
}

struct H2Art {
    source: H2Source,
    draw: Result<Arc<H2Shading>, String>,
}

struct TextArt {
    widgets: BTreeSet<(usize, String, bool)>,
    message_list: Option<String>,
    versions: BTreeMap<TagKey, TagVersion>,
    split: bool,
    text: HudText,
    images: Mutex<HashMap<WidgetKey, TextImage>>,
}

struct TextImage {
    font: usize,
    string: String,
    art: Option<Arc<ArtImage>>,
}

impl HudArt {
    /// Reads what the widgets draw with on the screen `mode`.
    pub fn load(tags: &Tags, shaders: &ShaderSession, hud: &HudDefinition, globals: &HudGlobals, mode: ScreenMode) -> Self {
        let mut art = Self::default();
        art.refresh(tags, shaders, hud, globals, mode);
        art
    }

    /// Checks art sources independently of placement edits. Equal sources
    /// keep their images, glyphs and fitted stages.
    pub fn refresh(&mut self, tags: &Tags, shaders: &ShaderSession, hud: &HudDefinition, globals: &HudGlobals, mode: ScreenMode) -> bool {
        let store = tags.kit().store().id();
        if self.store != Some(store) {
            *self = Self { store: Some(store), ..Self::default() };
        }
        let mut changed = self.refresh_text(tags, hud, globals, mode);
        let textures = self.textures.get_or_insert_with(|| TextureTable::new(tags.kit().clone()));
        let old_images = std::mem::take(&mut self.images);
        let old_passes = std::mem::take(&mut self.passes);
        let old_h2 = std::mem::take(&mut self.h2);
        let old_ce_maps = std::mem::take(&mut self.ce_maps);
        let mut known: HashMap<ImageRequest, Arc<BitmapArt>> = HashMap::new();
        let old_known: HashMap<_, _> = old_images.values().map(|image| (&image.request, image)).collect();
        let halo2 = tags.game() == Some(GameId::Halo2);
        let no_render = Render::default();
        self.h2_shading.clear();
        self.h2_screen_readers.clear();
        self.additional_inputs.clear();
        self.animated = false;
        for (collection_index, collection) in hud.collections.iter().enumerate() {
            for (widget_index, widget) in collection.widgets.iter().enumerate() {
                let key = (collection_index, widget_index);
                let ce = widget.base.ce.is_some();
                let shader_file = globals.shader_file(widget.base.render.as_ref().unwrap_or(&no_render));
                if let WidgetKind::Bitmap { bitmap: Some(path), sequence, manual, .. } = &widget.kind {
                    let request = ImageRequest {
                        path: path.clone(),
                        sequence: *sequence,
                        manual: manual.map(|extent| extent.map(f32::to_bits)),
                        meter: matches!(shader_file, Some("chud_meter" | "chud_meter_shield")),
                        ce,
                        halo2,
                        split: halo2 && mode.is_split(),
                    };
                    let tag = (b"bitm", path.as_str());
                    if let Ok(tag_key) = tags.key(tag) {
                        let cached = known.entry(request.clone()).or_insert_with(|| {
                            let version = tag_version(tags, &tag_key, path);
                            if let Some(&last) = old_known.get(&request)
                                && last.key == tag_key && last.version.same(&version)
                            {
                                return Arc::clone(last);
                            }
                            changed = true;
                            let as_drawn = |mut image: WidgetImage| {
                                if request.meter {
                                    image.meter_rounds = meter_rounds(tags, &image);
                                }
                                // CE places a sprite by its whole rectangle, padding included.
                                if ce {
                                    image.reach = image.size;
                                }
                                if request.split {
                                    image.size = image.size * SPLIT_ART;
                                    image.reach = image.reach * SPLIT_ART;
                                }
                                image_art(textures, tags, image)
                            };
                            let normal = widget_image(tags, path, *sequence, *manual).and_then(as_drawn);
                            let elite = halo2.then(|| widget_frame(tags, path, *sequence, 1, *manual)).flatten().and_then(as_drawn);
                            Arc::new(BitmapArt { request, key: tag_key, version, normal, elite })
                        });
                        if cached.elite.is_some() {
                            self.additional_inputs.insert(ELITE);
                        }
                        self.images.insert(key, Arc::clone(cached));
                    }
                }
                // CE's elements name no shader: what each is says which.
                let files: Vec<Cow<'_, str>> = match &widget.base.ce {
                    Some(look) => ce_passes(look),
                    None => shader_file.into_iter().map(Cow::Borrowed).collect(),
                };
                if let Some(CeLook::Multitexture(overlay)) = &widget.base.ce {
                    let last = old_ce_maps.get(&key);
                    match overlay_maps(textures, tags, overlay) {
                        Some(maps) => {
                            let kept = last.filter(|last| same_maps(last, &maps));
                            changed |= kept.is_none();
                            self.ce_maps.insert(key, kept.map_or_else(|| maps.into(), Arc::clone));
                        }
                        None => changed |= last.is_some(),
                    }
                }
                for file in &files {
                    let file = &**file;
                    self.passes.entry(file.to_owned()).or_insert_with(|| {
                        let request = if ce { Some(ce_request(file)) } else { engine_request(tags.game(), file) };
                        let translated = request.as_ref().map(|request| shaders.pass(request));
                        if let Some(last) = old_passes.get(file)
                            && same_pass(&last.translated, &translated)
                        {
                            return Arc::clone(last);
                        }
                        changed = true;
                        let draw = match &translated {
                            Some(Ok(pass)) if ce => ce_hud_pass(file, pass),
                            Some(Ok(pass)) => HudPass::of_engine(pass),
                            Some(Err(fault)) => Err(fault_text(fault)),
                            None => Err(format!("{file}: no HUD shader entry")),
                        };
                        Arc::new(PassArt { translated, draw: draw.map(Arc::new) })
                    });
                }
                let Some(path) = &widget.base.h2_shader else { continue };
                let art = self.h2.entry(path.clone()).or_insert_with(|| {
                    let source = H2Source::read(tags, shaders, path);
                    if let Some(last) = old_h2.get(path)
                        && last.source.is_same(&source)
                    {
                        return Arc::clone(last);
                    }
                    changed = true;
                    let draw = source.shading(tags, textures).map(Arc::new);
                    Arc::new(H2Art { source, draw })
                });
                let reads_screen = art.source.reads_screen();
                if reads_screen {
                    self.h2_screen_readers.insert(key);
                }
                if let Ok(shading) = &art.draw {
                    self.animated |= shading.animated && !reads_screen;
                    self.h2_shading.insert(key, Arc::clone(shading));
                    match widget.base.h2_special {
                        SpecialHudType::UnitShieldMeter => self.additional_inputs.extend([REMEMBERED_SHIELD, DAMAGE_TIMER]),
                        SpecialHudType::SbPlayerEmblem | SpecialHudType::SbOtherPlayerEmblem
                        | SpecialHudType::SbPlayerScoreMeter | SpecialHudType::SbOtherPlayerScoreMeter
                        | SpecialHudType::TerritoryMeter => self.additional_inputs.extend(SIDE_CHANNELS.into_iter().flatten()),
                        SpecialHudType::Unspecial | SpecialHudType::MotionSensor => {}
                    }
                }
            }
        }
        changed
    }

    pub fn problems(&self) -> impl Iterator<Item = &str> {
        self.passes.values().filter_map(|pass| pass.draw.as_ref().err().map(String::as_str))
            .chain(self.h2.values().filter(|art| !art.source.reads_screen()).filter_map(|art| art.draw.as_ref().err().map(String::as_str)))
    }

    pub fn is_animated(&self) -> bool {
        self.animated
    }

    /// The shader's extra inputs are resolved with the art, after layout.
    pub fn shader_inputs(&self) -> impl Iterator<Item = &str> {
        self.h2.values().filter_map(|art| art.draw.as_ref().ok())
            .flat_map(|shading| shading.reads.iter().map(|name| name.as_str()))
            .chain(self.additional_inputs.iter().copied())
    }

    pub(super) fn text_image(&self, key: WidgetKey, widget: &Widget, values: &Values) -> Option<Arc<ArtImage>> {
        let text = self.texts.as_ref()?;
        let (font, string) = widget_string(&text.text, widget, values)?;
        let mut images = text.images.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(last) = images.get(&key)
            && last.font == font && last.string == string
        {
            return last.art.clone();
        }
        let art = text.text.image(font, &string).and_then(|image| {
            let WidgetBitmap::Text(pixels) = &image.bitmap else { return None };
            let texture = self.textures.as_ref()?.made(pixels, SamplerState::LINEAR_CLAMP);
            Some(Arc::new(ArtImage { image, texture }))
        });
        images.insert(key, TextImage { font, string, art: art.clone() });
        art
    }

    fn refresh_text(&mut self, tags: &Tags, hud: &HudDefinition, globals: &HudGlobals, mode: ScreenMode) -> bool {
        let widgets: BTreeSet<_> = hud.collections.iter().flat_map(|collection| &collection.widgets).filter_map(|widget| {
            match &widget.kind {
                WidgetKind::Text { font, input, format } => Some((*font, input.clone(), format.number)),
                WidgetKind::Bitmap { .. } => None,
            }
        }).collect();
        if widgets.is_empty() {
            self.texts = None;
            return false;
        }
        let split = tags.game() == Some(GameId::Halo2) && mode.is_split();
        if let Some(last) = &self.texts
            && last.widgets == widgets && last.message_list == globals.text && last.split == split
        {
            let mut same = true;
            // Keep every read in the job's list, including missing files.
            for (key, last) in &last.versions {
                let version = if key.group == TagKey::KIT_FILE {
                    tags.kit_file_version(key.name.as_str())
                } else {
                    tag_version(tags, key, key.name.as_str())
                };
                same &= last.same(&version);
            }
            if same {
                return false;
            }
        }
        let mut text = HudText::read(tags, hud, globals);
        if split {
            text.scale(SPLIT_ART);
        }
        self.texts = Some(Arc::new(TextArt {
            versions: text_versions(tags, &widgets, globals.text.as_deref()),
            widgets,
            message_list: globals.text.clone(),
            split,
            text,
            images: Mutex::default(),
        }));
        true
    }
}

fn tag_version(tags: &Tags, key: &TagKey, spelling: &str) -> TagVersion {
    let extension = tags.group_name(key.group).unwrap_or_default();
    tags.view().version(&TagFileName::new(key.group, extension.as_ref(), spelling.replace('/', "\\")))
}

fn text_versions(
    tags: &Tags,
    widgets: &BTreeSet<(usize, String, bool)>,
    message_list: Option<&str>,
) -> BTreeMap<TagKey, TagVersion> {
    let is_ce = tags.game() == Some(GameId::HaloCe);
    let messages = message_list.and_then(|path| tags.key((b"unic", path)).ok());
    let mut versions: BTreeMap<_, _> = tags.view().read_list().iter().filter(|(key, _)| {
        let group = key.group.to_be_bytes();
        messages.as_ref() == Some(*key) || (is_ce && matches!(&group, b"matg" | b"hud#" | b"bitm"))
    }).map(|(key, version)| (key.clone(), version.clone())).collect();
    let mut file = |path: &str| {
        let key = TagKey::kit_file(tags.kit().store().id(), path);
        versions.insert(key, tags.kit_file_version(path));
    };
    match tags.game() {
        Some(GameId::HaloCe) => {}
        Some(GameId::Halo2) => {
            let path = r"h2_fonts\font_table.txt";
            file(path);
            if let Ok(table) = tags.kit_file(path)
                && let Ok(table) = std::str::from_utf8(&table.bytes)
            {
                for (slot, _, _) in widgets {
                    if let Some(name) = table.lines().nth(*slot).map(str::trim).filter(|name| !name.is_empty()) {
                        file(&format!(r"h2_fonts\{name}"));
                    }
                }
            }
        }
        Some(GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest) | None => {
            file(r"maps\fonts\font_package_x3.bin");
            file(r"maps\fonts\font_package.bin");
        }
    }
    versions
}

fn image_art(textures: &TextureTable, tags: &Tags, image: WidgetImage) -> Option<ArtImage> {
    let WidgetBitmap::Tag { key, index } = &image.bitmap else { return None };
    let texture = textures.get(tags, &BitmapUse::Tag(key.clone()), *index, TextureKind::D2, SamplerState::LINEAR_CLAMP)?;
    Some(ArtImage { image, texture })
}

/// The bitmaps `overlay` blends, on the slots its shader reads them from.
/// `None` where the kit lacks one.
fn overlay_maps(textures: &TextureTable, tags: &Tags, overlay: &Multitexture) -> Option<Vec<ShaderMap>> {
    let maps = (0..).zip(overlay.maps()).filter_map(|(slot, map)| Some((slot, map?)));
    maps.map(|(slot, map)| {
        let key = tags.key((b"bitm", map.bitmap.as_str())).ok()?;
        let texture = textures.get(tags, &BitmapUse::Tag(key), 0, TextureKind::D2, SamplerState::LINEAR_CLAMP)?;
        let address = if map.wraps { wgpu::AddressMode::Repeat } else { wgpu::AddressMode::ClampToEdge };
        Some(ShaderMap { slot, texture, address: Some(address) })
    }).collect()
}

fn same_maps(a: &[ShaderMap], b: &[ShaderMap]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(a, b)| a.slot == b.slot && a.address == b.address && a.texture.key == b.texture.key)
}

fn same_pass(a: &Option<PassResult>, b: &Option<PassResult>) -> bool {
    match (a, b) {
        (Some(Ok(a)), Some(Ok(b))) => Arc::ptr_eq(a, b),
        (Some(Err(a)), Some(Err(b))) => a == b,
        (None, None) => true,
        (Some(_), _) | (None, Some(_)) => false,
    }
}

/// Every game value `hud`'s widgets read, in order: their inputs, their
/// animations' and their shaders'. (A grenade copy's datasource index is its
/// own, fixed.)
pub fn values_read(hud: &HudDefinition) -> Vec<String> {
    let bases = hud.collections.iter().flat_map(|collection| &collection.widgets).map(|widget| &widget.base);
    let reads: BTreeSet<&String> = bases
        .flat_map(|base| base.reads())
        .filter(|input| !matches!(input.as_str(), "zero" | "datasource data index"))
        .collect();
    reads.into_iter().cloned().collect()
}
