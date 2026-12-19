//! What a HUD's widgets draw with, read from the kit: each one's bitmap and
//! shader, as its game reads them.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use blam_sim::bitmaps::bitmap_images::ImageTexels;
use blam_sim::interface::chud::chud_bitmaps::{WidgetImage, meter_rounds, widget_frame, widget_image};
use blam_sim::interface::chud::chud_definitions::{HudDefinition, Render, ScreenMode, WidgetKind};
use blam_sim::interface::chud::chud_globals_definitions::HudGlobals;
use blam_sim::interface::chud::chud_layout::ELITE;
use blam_sim::interface::chud::new_hud_definitions_halo2::SPLIT_ART;
use blam_sim::tag_files::tag_loader::TagLoader;
use blam_tags::game::GameId;

use super::chud_shader_definitions::HudPass;
use super::chud_shaders_halo1::ce_shader_file;
use super::chud_shaders_halo2::{H2Shading, h2_shader_reads_scene, h2_shading};

/// A HUD's bitmaps and shaders, by collection and widget.
#[derive(Default)]
pub struct HudArt {
    /// Each bitmap widget's image.
    pub images: HashMap<(usize, usize), WidgetImage>,
    /// A Halo 2 widget's Elite version (its sequence's second frame), drawn
    /// in its place while `hud_elite` is on.
    pub elite_images: HashMap<(usize, usize), WidgetImage>,
    /// Each shader file's pass, or why it has none.
    pub passes: HashMap<String, Result<Arc<HudPass>, String>>,
    /// Each Halo 2 widget's shading.
    pub h2_shading: HashMap<(usize, usize), Arc<H2Shading>>,
    /// Halo 2 widgets whose shader distorts the world behind the HUD but
    /// can't be drawn here: left out, as a drawn one is.
    pub h2_screen_readers: HashSet<(usize, usize)>,
    /// The Halo 2 shaders that couldn't be made, and why.
    pub errors: Vec<String>,
}

impl HudArt {
    /// Reads what `hud`'s widgets draw with on the screen `mode`. The kit's
    /// `tags` folder holds Halo 2's shader sources; `pass_of` gives another
    /// game's HUD shader by its file's name, which no HUD's edit changes, so
    /// a host can keep each for its session. Adds what each Halo 2 widget's
    /// shader reads to its `shader_reads`.
    pub fn load(
        loader: &TagLoader,
        tags: Option<&Path>,
        hud: &mut HudDefinition,
        globals: &HudGlobals,
        mode: ScreenMode,
        pass_of: &mut dyn FnMut(&str) -> Result<Arc<HudPass>, String>,
    ) -> Self {
        let mut art = Self::default();
        let halo2 = loader.game() == Some(GameId::Halo2);
        // Halo 2's and CE's HUD shaders work on the texels as they are
        // stored, with no sRGB curve: read through one, the last bullet of an
        // empty meter (blue 4 of 255) fell under the shader's cut and lit.
        let stored_texels = halo2 || loader.game() == Some(GameId::HaloCe);
        // Halo 2's shaders, read once each, for their widgets to share.
        let mut shaders: HashMap<String, Option<Arc<H2Shading>>> = HashMap::new();
        let no_render = Render::default();
        for (collection_index, collection) in hud.collections.iter_mut().enumerate() {
            for (widget_index, widget) in collection.widgets.iter_mut().enumerate() {
                let key = (collection_index, widget_index);
                let shader_file = globals.shader_file(widget.base.render.as_ref().unwrap_or(&no_render));
                if let WidgetKind::Bitmap { bitmap: Some(path), sequence, manual, .. } = &widget.kind
                    && let Some(image) = widget_image(loader, path, *sequence, *manual)
                {
                    let is_ce = widget.base.ce.is_some();
                    let as_drawn = |mut image: WidgetImage| {
                        if matches!(shader_file, Some("chud_meter" | "chud_meter_shield")) {
                            image.meter_rounds = meter_rounds(&image);
                        }
                        if stored_texels {
                            image.bitmap.1 = ImageTexels::Linear;
                        }
                        // CE places a sprite by its whole rectangle, the
                        // sheet's padding included, as it does a bitmap by its
                        // whole (power-of-two) size: that is how a meter lands
                        // inside its outline.
                        if is_ce {
                            image.reach = image.size;
                        }
                        if halo2 && mode.is_split() {
                            image.size = image.size.map(|side| side * SPLIT_ART);
                            image.reach = image.reach.map(|side| side * SPLIT_ART);
                        }
                        image
                    };
                    art.images.insert(key, as_drawn(image));
                    if halo2 && let Some(elite) = widget_frame(loader, path, *sequence, 1, *manual) {
                        art.elite_images.insert(key, as_drawn(elite));
                        add_read(&mut widget.base.shader_reads, ELITE);
                    }
                }
                // CE's elements name no shader: what each is says which.
                let shader_file = widget.base.ce.as_ref().map(ce_shader_file).or(shader_file);
                if let Some(file) = shader_file
                    && !art.passes.contains_key(file)
                {
                    art.passes.insert(file.to_owned(), pass_of(file));
                }
                let Some(path) = &widget.base.h2_shader else { continue };
                if !shaders.contains_key(path) {
                    let shading = h2_shading(loader, tags, path).map_err(|error| art.errors.push(error)).ok();
                    shaders.insert(path.clone(), shading.map(Arc::new));
                }
                if let Some(shading) = &shaders[path] {
                    for read in &shading.reads {
                        add_read(&mut widget.base.shader_reads, read);
                    }
                    art.h2_shading.insert(key, Arc::clone(shading));
                } else if h2_shader_reads_scene(loader, path) {
                    art.h2_screen_readers.insert(key);
                }
            }
        }
        art
    }
}

fn add_read(reads: &mut Vec<String>, read: &str) {
    if !reads.iter().any(|known| known == read) {
        reads.push(read.to_owned());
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
