//! The layers of a level that the menu can hide, and a game's list of features
//! that they hide ([`FeatureList`]).
//!
//! A toggle never rebuilds the level. Two things follow it, and nothing else
//! looks at a layer:
//! - **A feature** (shadows, water, fog, transparents) whose layer is hidden
//!   works out no view values and gives no stages, so what it would have written
//!   is not there for the others either.
//! - **An instance** knows its layer ([`Instance::layer`], given by whoever
//!   placed it). [`hide_layers`] takes those of a hidden layer out of what the
//!   view sees, and with them all that follows from being seen: hiding the
//!   objects hides their shadows too.
//!
//! What stands in the end of a picture whether the layer [`Layer::Post`] is
//! shown or not (exposure, the curve to the screen) asks for the layer itself.

use blam_shade::interface::TextureKind;
use blam_tags::game::GameId;

use crate::render::render_game_frame::{FrameContext, FrameFeature, FrameGame, StageList, StepContext, ViewContext};
#[cfg(doc)]
use crate::render::render_instance::Instance;
use crate::render::render_scene_patch::EditReport;
use crate::render::render_stages::TargetDesc;
use crate::render::render_visibility::{VisibleLevel, VisibleSet};
use crate::render::render_world::{SimWorld, WorldRef};
use crate::render_methods::render_method_submit::MaterialTexture;

/// One layer of a level, as the panel toggles it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Layer {
    Sky,
    Structure,
    Instances,
    Imposters,
    Water,
    Transparents,
    Objects,
    Decorators,
    DetailObjects,
    Decals,
    Fog,
    Weather,
    Particles,
    Lights,
    Flares,
    Shadows,
    LightVolumes,
    Mirrors,
    Post,
}

impl Layer {
    pub const ALL: [Layer; 19] = [
        Layer::Sky,
        Layer::Structure,
        Layer::Instances,
        Layer::Imposters,
        Layer::Water,
        Layer::Transparents,
        Layer::Objects,
        Layer::Decorators,
        Layer::DetailObjects,
        Layer::Decals,
        Layer::Fog,
        Layer::Weather,
        Layer::Particles,
        Layer::Lights,
        Layer::Flares,
        Layer::Shadows,
        Layer::LightVolumes,
        Layer::Mirrors,
        Layer::Post,
    ];

    /// The menu's groups, in order.
    pub const GROUPS: [(&'static str, &'static [Layer]); 5] = [
        ("Level", &[Layer::Sky, Layer::Structure, Layer::Instances, Layer::Imposters, Layer::Water, Layer::Transparents]),
        ("Placements", &[Layer::Objects, Layer::Decorators, Layer::DetailObjects, Layer::Decals]),
        ("Atmosphere", &[Layer::Fog, Layer::Weather, Layer::Particles]),
        ("Lighting", &[Layer::Lights, Layer::Flares, Layer::Shadows, Layer::LightVolumes, Layer::Mirrors]),
        ("Camera", &[Layer::Post]),
    ];

    pub const fn bit(self) -> u32 {
        1 << self as u32
    }

    /// The name in lists ([`LevelLayers::parse_off`]).
    pub fn key(self) -> &'static str {
        match self {
            Layer::Sky => "sky",
            Layer::Structure => "structure",
            Layer::Instances => "instances",
            Layer::Imposters => "imposters",
            Layer::Water => "water",
            Layer::Transparents => "transparents",
            Layer::Objects => "objects",
            Layer::Decorators => "decorators",
            Layer::DetailObjects => "detail_objects",
            Layer::Decals => "decals",
            Layer::Fog => "fog",
            Layer::Weather => "weather",
            Layer::Particles => "particles",
            Layer::Lights => "lights",
            Layer::Flares => "flares",
            Layer::Shadows => "shadows",
            Layer::LightVolumes => "light_volumes",
            Layer::Mirrors => "mirrors",
            Layer::Post => "post",
        }
    }

    /// The name the menu shows.
    pub fn label(self) -> &'static str {
        match self {
            Layer::Sky => "Sky",
            Layer::Structure => "Structure (BSP)",
            Layer::Instances => "Instanced geometry",
            Layer::Imposters => "Imposters",
            Layer::Water => "Water",
            Layer::Transparents => "Transparent geometry",
            Layer::Objects => "Objects",
            Layer::Decorators => "Decorators",
            Layer::DetailObjects => "Detail objects",
            Layer::Decals => "Decals",
            Layer::Fog => "Fog and atmosphere",
            Layer::Weather => "Weather",
            Layer::Particles => "Particles and effects",
            Layer::Lights => "Dynamic lights",
            Layer::Flares => "Lens flares",
            Layer::Shadows => "Shadows",
            Layer::LightVolumes => "Light volumes",
            Layer::Mirrors => "Mirrors",
            Layer::Post => "Bloom and camera fx",
        }
    }

    /// The menu's hover text.
    pub fn hint(self) -> &'static str {
        match self {
            Layer::Sky => "The sky objects and the BSP's sky clusters.",
            Layer::Structure => "The BSP's own cluster geometry.",
            Layer::Instances => "The BSP's instanced geometry.",
            Layer::Imposters => "The stand-ins Reach and Halo 4 draw for distant instanced geometry.",
            Layer::Water => "Water surfaces.",
            Layer::Transparents => "Every transparent pass of the structure, instances and objects (Sapien's \"Draw transparent geometry\").",
            Layer::Objects => "Placed scenery, vehicles, machines, crates and the rest, with their shadows (Sapien's \"Don't draw objects\", inverted).",
            Layer::Decorators => "Grass, bushes and other decorator sets.",
            Layer::DetailObjects => "Halo CE's detail object cells.",
            Layer::Decals => "Placed decals.",
            Layer::Fog => "Atmospheric fog and scattering, patchy fog, fog planes and volumes.",
            Layer::Weather => "Rain, snow and the weather's plates.",
            Layer::Particles => "Effect scenery and the other particle systems.",
            Layer::Lights => "Dynamic, screen-space and re-rendered lights (lights baked into the lightmap stay).",
            Layer::Flares => "Lens flares and sun glows.",
            Layer::Shadows => "Object and light shadows (lightmap shadows stay).",
            Layer::LightVolumes => "Halo 4's light cones.",
            Layer::Mirrors => "Halo CE's mirror reflections.",
            Layer::Post => "Bloom, and from Halo 3 on SSAO, blur, color grading and light shafts. Exposure stays.",
        }
    }

    /// The layer named `key` ([`Self::key`]).
    pub fn from_key(key: &str) -> Option<Layer> {
        Layer::ALL.into_iter().find(|layer| layer.key() == key)
    }
}

/// Which layers the view draws: every one by default, and VISR (an overlay
/// the game starts without) off.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct LevelLayers {
    /// Hidden layers, by [`Layer::bit`].
    pub off: u32,
    /// ODST's VISR overlay.
    pub visr: bool,
}

impl LevelLayers {
    /// Every layer drawn, VISR off.
    pub const ALL_ON: LevelLayers = LevelLayers { off: 0, visr: false };

    pub fn shown(self, layer: Layer) -> bool {
        self.off & layer.bit() == 0
    }

    pub fn set(&mut self, layer: Layer, shown: bool) {
        if shown {
            self.off &= !layer.bit();
        } else {
            self.off |= layer.bit();
        }
    }

    /// These layers with `layer` hidden.
    pub fn without(mut self, layer: Layer) -> Self {
        self.set(layer, false);
        self
    }

    /// No layer hidden (VISR aside: it adds, never hides).
    pub fn all_shown(self) -> bool {
        self.off == 0
    }

    /// Every layer shown but those named in `list` (comma-separated
    /// [`Layer::key`]s); `+visr` shows VISR.
    pub fn parse_off(list: &str) -> Result<LevelLayers, String> {
        let mut layers = LevelLayers::ALL_ON;
        for name in list.split(',').map(str::trim).filter(|n| !n.is_empty()) {
            if name == "+visr" {
                layers.visr = true;
                continue;
            }
            let layer = Layer::from_key(name).ok_or_else(|| {
                let known: Vec<&str> = Layer::ALL.iter().map(|l| l.key()).collect();
                format!("unknown layer {name:?}: one of {}, or +visr", known.join(", "))
            })?;
            layers.set(layer, false);
        }
        Ok(layers)
    }
}

/// The layers a level has, for the menu.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AvailableLayers {
    pub mask: u32,
    /// ODST: its VISR can be turned on.
    pub visr: bool,
}

impl AvailableLayers {
    pub fn has(self, layer: Layer) -> bool {
        self.mask & layer.bit() != 0
    }
}

/// A game's features in order: feature order is push order inside a slot of the
/// recipe. The methods of a [`GameFrame`](crate::render::render_game_frame::GameFrame)
/// are one call each into it.
pub struct FeatureList<G: FrameGame>(Vec<FeatureEntry<G>>);

/// `layer`: what hides the feature. `None`: nothing does.
pub struct FeatureEntry<G: FrameGame> {
    pub layer: Option<Layer>,
    pub feature: Box<dyn FrameFeature<G>>,
}

impl<G: FrameGame> FeatureEntry<G> {
    fn is_shown(&self, layers: LevelLayers) -> bool {
        self.layer.is_none_or(|layer| layers.shown(layer))
    }
}

impl<G: FrameGame> Default for FeatureList<G> {
    fn default() -> Self {
        Self::new()
    }
}

impl<G: FrameGame> FeatureList<G> {
    pub fn new() -> Self {
        Self(Vec::new())
    }

    pub fn push(&mut self, layer: Option<Layer>, feature: impl FrameFeature<G> + 'static) {
        self.0.push(FeatureEntry { layer, feature: Box::new(feature) });
    }

    /// Hidden features step too: what a layer hides goes on, and is where it
    /// belongs when it is shown again.
    pub fn step(&mut self, cx: &StepContext<'_>, sim: &mut SimWorld) {
        for entry in &mut self.0 {
            entry.feature.step(cx, sim);
        }
    }

    /// Hidden features do not run: their values stay the default ones.
    pub fn view(&self, cx: &ViewContext<'_>, state: &mut G::ViewState, out: &mut G::View) {
        for entry in self.0.iter().filter(|entry| entry.is_shown(cx.input.layers)) {
            entry.feature.view(cx, state, out);
        }
    }

    /// Of all features. A target that no stage of the frame names costs
    /// nothing, and a warm frame draws the hidden ones. Two features that share
    /// a target both describe it: a description that stands there already is
    /// left out, one that differs stays for the graph to report.
    pub fn targets(&self, cx: &FrameContext<'_>) -> Vec<TargetDesc> {
        let mut out = Vec::new();
        for entry in &self.0 {
            entry.feature.targets(cx, &mut out);
        }
        let mut at = 0;
        while at < out.len() {
            if out[..at].contains(&out[at]) {
                out.remove(at);
            } else {
                at += 1;
            }
        }
        out
    }

    /// Hidden features give nothing. `warm` ignores hiding and asks for
    /// everything the features can ever draw.
    pub fn stages(&self, cx: &FrameContext<'_>, warm: bool, out: &mut StageList<G>) {
        for entry in &self.0 {
            if warm {
                entry.feature.warm_stages(cx, out);
            } else if entry.is_shown(cx.input.layers) {
                entry.feature.stages(cx, out);
            }
        }
    }

    /// Of all features: pictures that no draw of the warm frame binds.
    pub fn images(&self, cx: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        for entry in &self.0 {
            entry.feature.images(cx, visit);
        }
    }

    pub fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        for entry in &mut self.0 {
            entry.feature.edited(cx, edit);
        }
    }

    /// What the menu may list: the layers of the world's instances and of the
    /// features, and those that every world of the game has.
    pub fn layers(&self, world: WorldRef<'_>) -> AvailableLayers {
        let features = self.0.iter().filter_map(|entry| entry.layer);
        available(world.assets.game, world.instances.iter().map(|(_, instance)| instance.layer).chain(features))
    }
}

/// `layers` and what every world of `game` has. The end of the picture is in no
/// list: its feature draws whether bloom is shown or not. Halo CE has no such
/// end.
pub(crate) fn available(game: Option<GameId>, layers: impl IntoIterator<Item = Layer>) -> AvailableLayers {
    let mask = layers.into_iter().fold(0, |mask, layer| mask | layer.bit());
    let (post, visr) = match game {
        Some(GameId::Halo3Odst) => (true, true),
        Some(GameId::Halo2 | GameId::Halo3 | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp) => (true, false),
        Some(GameId::HaloCe | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest) | None => (false, false),
    };
    AvailableLayers { mask: if post { mask | Layer::Post.bit() } else { mask }, visr }
}

/// Takes instances of hidden layers out of a visible level. The only filter by
/// layer in the engine.
pub fn hide_layers(visible: &mut VisibleLevel, world: WorldRef<'_>, layers: LevelLayers) {
    if !layers.all_shown() {
        keep_shown(&mut visible.set, |slot| layers.shown(world.instance(slot).layer));
    }
}

/// Keeps the slots that `shown` accepts, in their order. The set is made anew:
/// what it has worked out for [`VisibleSet::contains`] was of the old one.
fn keep_shown(set: &mut VisibleSet, shown: impl Fn(u32) -> bool) {
    let before = std::mem::take(set);
    set.occluder_filter = before.occluder_filter;
    set.instances = before.instances;
    set.instances.retain(|&(slot, _)| shown(slot));
    set.parts = before.parts;
    set.parts.retain(|(slot, _)| shown(*slot));
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    /// A hidden layer takes its instances with their part choices, and leaves
    /// the walk's order as it was.
    #[test]
    fn a_hidden_layer_takes_exactly_its_instances() {
        let of = [Layer::Structure, Layer::Objects, Layer::Decals, Layer::Objects];
        let mut set = VisibleSet::default();
        set.occluder_filter.layers_off = Layer::Objects.bit();
        set.instances = vec![(3, 0.5), (0, 1.0), (2, 1.0), (1, 1.0)];
        set.parts = vec![(1, Arc::from([0_u16])), (2, Arc::from([1_u16]))];
        assert!(set.contains(1));
        let layers = LevelLayers::ALL_ON.without(Layer::Objects);
        keep_shown(&mut set, |slot| layers.shown(of[slot as usize]));
        assert_eq!(set.instances, [(0, 1.0), (2, 1.0)]);
        assert_eq!(set.parts.len(), 1);
        assert_eq!(set.occluder_filter.layers_off, Layer::Objects.bit());
        assert!(set.contains(2) && !set.contains(1) && !set.contains(3), "the set asked before is out of date");
    }

    struct Game;

    impl FrameGame for Game {
        type Slot = u8;
        type View = ();
        type ViewState = ();
    }

    struct Nothing;

    impl FrameFeature<Game> for Nothing {
        fn stages(&self, _: &FrameContext<'_>, _: &mut StageList<Game>) {}
    }

    #[test]
    fn a_feature_is_hidden_with_its_layer_alone() {
        let mut list = FeatureList::<Game>::new();
        list.push(Some(Layer::Water), Nothing);
        list.push(None, Nothing);
        let shown = |layers| list.0.iter().map(|entry| entry.is_shown(layers)).collect::<Vec<bool>>();
        assert_eq!(shown(LevelLayers::ALL_ON), [true, true]);
        assert_eq!(shown(LevelLayers::ALL_ON.without(Layer::Water)), [false, true]);
        assert_eq!(shown(LevelLayers::ALL_ON.without(Layer::Fog)), [true, true]);
        assert_eq!(shown(LevelLayers { off: u32::MAX, visr: false }), [false, true]);
    }

    #[test]
    fn post_is_offered_by_every_game_that_ends_its_picture_so() {
        for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            assert!(available(Some(game), []).has(Layer::Post), "{game:?}");
        }
        for game in [Some(GameId::HaloCe), Some(GameId::CampaignEvolved), Some(GameId::Halo5), None] {
            assert_eq!(available(game, []), AvailableLayers::default(), "{game:?}");
        }
        let ce = available(Some(GameId::HaloCe), [Layer::Mirrors, Layer::Sky, Layer::Mirrors]);
        assert!(ce.has(Layer::Mirrors) && ce.has(Layer::Sky) && !ce.has(Layer::Fog) && !ce.visr);
        assert!(available(Some(GameId::Halo3Odst), []).visr);
    }

    #[test]
    fn every_layer_has_its_own_bit_and_place_in_the_menu() {
        let grouped: Vec<Layer> = Layer::GROUPS.iter().flat_map(|(_, layers)| layers.iter().copied()).collect();
        assert_eq!(grouped, Layer::ALL);
        assert_eq!(Layer::ALL.iter().fold(0, |mask, layer| mask | layer.bit()), (1 << Layer::ALL.len()) - 1);
    }

    #[test]
    fn layer_lists_parse_and_round_trip() {
        assert_eq!(LevelLayers::parse_off(""), Ok(LevelLayers::ALL_ON));
        let parsed = LevelLayers::parse_off("sky, objects,+visr").expect("known names");
        assert!(!parsed.shown(Layer::Sky) && !parsed.shown(Layer::Objects) && parsed.shown(Layer::Structure) && parsed.visr);
        assert!(LevelLayers::parse_off("skye").is_err(), "a misspelled layer is refused");
        for layer in Layer::ALL {
            assert_eq!(Layer::from_key(layer.key()), Some(layer));
            assert!(Layer::GROUPS.iter().filter(|(_, m)| m.contains(&layer)).count() == 1, "{layer:?} is in one group");
        }
        assert_eq!(LevelLayers::default(), LevelLayers::ALL_ON, "a new tab draws every layer");
        let mut layers = LevelLayers::ALL_ON;
        layers.set(Layer::Fog, false);
        assert!(!layers.all_shown());
        layers.set(Layer::Fog, true);
        assert!(layers.all_shown());
    }
}
