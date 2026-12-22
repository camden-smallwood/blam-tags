//! Which layers of a level draw (no Ares counterpart; not the games' own render layers): the level view's
//! layer toggles (plan §5: "toggles for each layer of the
//! level, and for what Sapien's default leaves out").
//!
//! A toggle never rebuilds the level. Each layer goes the cheapest correct
//! way:
//! - **By drawable tags** ([`classify`]): every instance belongs to at most
//!   one layer by its tags (and, for the few tags games share, its pick
//!   kind). An instance of a hidden layer leaves the visible set
//!   ([`LayerFilter::filter_visible`]) and every per-view stage's own
//!   visible set ([`LayerFilter::filter_frame`]), so the stage still runs
//!   (and still clears its targets) but draws nothing of it. A shadow map,
//!   for example, is still cleared and simply has no casters. The copies a
//!   game makes of an instance (shadow caster mirrors, Halo 4's forward-lit
//!   duplicates) carry the original's pick, so they go with the original too:
//!   hiding the objects also removes their shadows.
//! - **By stage name** ([`neutered_stages`]): a layer that is a stage and
//!   not a tagged instance (Reach and Halo 4's screen fog, Halo CE's fog
//!   pass) has its Draw stages emptied (`select.tags` 0). This is done only
//!   for stages that blend onto the picture, so nothing later reads a target
//!   the stage would have written.
//! - **By pass and tags** (`without_transparent_geometry`): the geometry
//!   toggle narrows transparent selections so fog and particles can still
//!   draw in their original sort.
//! - **By a per-game setter**: Halo 3 and ODST's atmosphere
//!   (`Halo3LevelState::set_fog_disabled`) and bloom and camera fx (the
//!   view's camera fx without bloom, SSAO, grading or lightshafts); Halo
//!   CE's object fog (`CeLevelView::set_object_fog`); ODST's VISR
//!   (`OdstPart::set_visr`); and Halo 2's own frame toggles
//!   (`Halo2Part::frame_toggled`).
//!
//! With every layer on, [`layered_frame`] is `LevelScene::frame` and
//! [`visible_level_layered`] is `visible_level`, unchanged.

use std::collections::HashSet;
use std::sync::Arc;

use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::visibility::visibility_collection::CameraClusterState;

use blam_sim::camera::flying_camera::FlyingCamera;
use crate::render::render_light_cones_halo4::LIGHT_CONE_PICK_KIND;
use crate::render::render_debug_structure::DebugColour;
use crate::render::render_visibility::VisibleLevel;
use crate::render::render_visibility::visible_level;
use crate::render::views::render_player_view::TRANSPARENTS_STAGE;
use crate::render::views::render_player_view_halo2::H2FrameToggles;
use crate::render::views::render_view_present::WarmLevel;
use crate::render::render_structure::{InstanceOrigin, LevelScene};
use crate::render::render_picking::Picked;
use crate::render::render_instance::DrawableTags;
use crate::render::render_instance::PickId;
use crate::render::render_scene::Scene;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::FrameDesc;
#[cfg(test)]
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::{StageDesc, StageKind};

/// The pick kind of Halo 3's patchy fog sheet and Reach's patchy fog quad
/// (`games::halo3::transparents::pick_kind::PATCHY_FOG`, which
/// `games::reach::patchy` reuses).
const PATCHY_FOG_PICK_KIND: u32 = 6;
/// The pick kind of Reach's SSAO quads (`games::reach::shadows`,
/// `SSAO_PICK_KIND`). They carry `LIGHT_VOLUME` but are no light, and their
/// mask feeds every lit pixel, so no toggle touches them.
const REACH_SSAO_PICK_KIND: u32 = 15;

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

    /// The name `BABOON_LEVEL_LAYERS_OFF` and the tests use.
    #[cfg_attr(not(test), allow(dead_code))]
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
            Layer::Post => "Bloom, and Halo 3's SSAO, colour grading and lightshafts.",
        }
    }

    /// The layer named `key` ([`Self::key`]).
    #[cfg_attr(not(test), allow(dead_code))]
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
    #[cfg_attr(not(test), allow(dead_code))]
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
    #[cfg_attr(not(test), allow(dead_code))]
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

/// Which game's frame a level draws (the scene's part).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LevelGame {
    HaloCe,
    Halo2,
    Halo3,
    Odst,
    Reach,
    Halo4,
    /// No game frame (the debug colourings only).
    Plain,
}

impl LevelGame {
    pub fn of(scene: &LevelScene) -> LevelGame {
        if scene.ce.is_some() {
            LevelGame::HaloCe
        } else if scene.halo2.is_some() {
            LevelGame::Halo2
        } else if scene.reach.is_some() {
            LevelGame::Reach
        } else if scene.halo4.is_some() {
            LevelGame::Halo4
        } else if let Some(halo3) = &scene.halo3 {
            if halo3.odst.is_some() { LevelGame::Odst } else { LevelGame::Halo3 }
        } else {
            LevelGame::Plain
        }
    }
}

pub(crate) fn pick_kind(pick: PickId) -> u32 {
    pick.0 >> 28
}

/// The layer an instance with `tags` and `pick` belongs to; `None`: no
/// toggle touches it (full-screen quads, the object view's own tags).
/// `halo4`: the scene is Halo 4's (its light cones are `OBJECT` quads of
/// their own pick kind). The game-specific bits come first: they ride with
/// a shared rig bit (`SHADOW_VOLUME`, `SHADOW_CASTER`) only to keep out of
/// the other stages. Weather particles are told apart by the caller.
pub fn classify(tags: DrawableTags, pick: PickId, halo4: bool) -> Option<Layer> {
    type T = DrawableTags;
    let any = |bits: DrawableTags| tags.intersects(bits);
    if any(T::IMPOSTER) {
        return Some(Layer::Imposters);
    }
    if any(T::H4_FORWARD_LIGHT) {
        return Some(Layer::Lights);
    }
    if any(T::H4_SHADOW_MIRROR.union(T::H4_SHADOW_BOX).union(T::H4_LIGHT_SHADOW_MIRROR)) {
        return Some(Layer::Shadows);
    }
    if any(T::PARTICLES) {
        return Some(Layer::Particles);
    }
    if any(T::CE_DETAIL_OBJECT) {
        return Some(Layer::DetailObjects);
    }
    if any(T::PATCHY_FOG) {
        return Some(Layer::Fog);
    }
    if any(T::SCREEN) {
        return None;
    }
    if any(T::FLARE) {
        return Some(Layer::Flares);
    }
    if any(T::LIGHT_VOLUME) {
        return match pick_kind(pick) {
            PATCHY_FOG_PICK_KIND => Some(Layer::Fog),
            REACH_SSAO_PICK_KIND => None,
            _ => Some(Layer::Lights),
        };
    }
    if any(T::SHADOW_CASTER.union(T::SHADOW_VOLUME)) {
        return Some(Layer::Shadows);
    }
    if any(T::DECAL.union(T::DECAL_LIT).union(T::DECAL_BUMP)) {
        return Some(Layer::Decals);
    }
    if any(T::WATER) {
        return Some(Layer::Water);
    }
    if any(T::DECORATOR) {
        return Some(Layer::Decorators);
    }
    if any(T::SKY) {
        return Some(Layer::Sky);
    }
    if any(T::OBJECT) {
        return Some(if halo4 && pick_kind(pick) == u32::from(LIGHT_CONE_PICK_KIND) { Layer::LightVolumes } else { Layer::Objects });
    }
    if any(T::INSTANCE) {
        return Some(Layer::Instances);
    }
    if any(T::STRUCTURE) {
        return Some(Layer::Structure);
    }
    None
}

/// The tags of a copy of another instance (caster mirrors, Halo 4's
/// forward-lit duplicates): it carries the original's pick.
pub const COPY_TAGS: DrawableTags = DrawableTags::SHADOW_CASTER
    .union(DrawableTags::H4_SHADOW_MIRROR)
    .union(DrawableTags::H4_LIGHT_SHADOW_MIRROR)
    .union(DrawableTags::H4_FORWARD_LIGHT);

/// The layer of the instance a copy was made from, by its pick: an object's
/// pick names the objects; a bare pick (kind 0) is a scene instance index,
/// structure or instanced geometry.
pub fn source_layer(scene: &Scene, pick: PickId) -> Option<Layer> {
    match pick.decode() {
        Picked::Object(_) => Some(Layer::Objects),
        Picked::Nothing if pick_kind(pick) == 0 => {
            let original = scene.instances.get(pick.0 as usize)?;
            match classify(original.tags, original.pick, false) {
                Some(layer @ (Layer::Structure | Layer::Instances)) => Some(layer),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The Draw stages of `game`'s frame that are `layer` and no tagged
/// instance: emptied while it is hidden. Each blends onto the picture, so
/// no later stage reads what it would have written.
pub fn neutered_stages(game: LevelGame, layer: Layer) -> &'static [&'static str] {
    match (game, layer) {
        // The structure's fog pass (pass 9) and the fog screen (22).
        (LevelGame::HaloCe, Layer::Fog) => &["fog", "fog screen"],
        // The mirrored view and its reflection and glass passes.
        (LevelGame::HaloCe, Layer::Mirrors) => &["mirror view", "mirror reflections", "mirror glass"],
        // `screen_atm_fog`, blended onto the accumulation.
        (LevelGame::Reach, Layer::Fog) => &["screen fog"],
        // The re-render lights' additive draws.
        (LevelGame::Reach, Layer::Lights) => &["reach rerender light"],
        (LevelGame::Halo4, Layer::Fog) => &["screen fog", "volume fog apply", "patchy fog sheets", "patchy fog"],
        // The screen lights' quad and the shadowed spots, added into the HDR.
        (LevelGame::Halo4, Layer::Lights) => &["dynamic lights", "halo4 shadowed light"],
        _ => &[],
    }
}

/// The tags to retain in a transparent pass when its geometry is hidden.
fn without_transparent_geometry(game: LevelGame, stage: &StageDesc) -> DrawableTags {
    type T = DrawableTags;
    let tags = stage.select.tags;
    let mut retained = DrawableTags(tags.0 & T::PARTICLES.union(T::PATCHY_FOG).0);
    if matches!(game, LevelGame::Halo3 | LevelGame::Odst)
        && stage.name == TRANSPARENTS_STAGE
        && tags.intersects(T::SKY)
    {
        // These sheets originally enter the shared sort via SKY. Select
        // them by their own tag so ordinary sky geometry stays hidden.
        retained = retained.union(T::PATCHY_FOG);
    }
    retained
}

/// The weather's instances: Halo 3's weather effects, Reach's rain, Halo
/// 2's weather particles and plates, Halo CE's weather layers.
pub fn weather_instances(scene: &LevelScene) -> HashSet<u32> {
    let mut out = HashSet::new();
    if let Some(effects) = scene.halo3.as_ref().and_then(|h| h.frame.effects.as_ref()) {
        out.extend(effects.weather.iter().flat_map(|(_, list)| list.iter().copied()));
    }
    if let Some(reach) = &scene.reach {
        out.extend(reach.rain.iter().map(|&(i, _)| i));
    }
    if let Some(halo2) = &scene.halo2 {
        out.extend(halo2.weather.iter().map(|&(_, i)| i));
        out.extend(halo2.weather_plates.iter().map(|(_, i)| *i));
    }
    if let Some(ce) = &scene.ce {
        out.extend(ce.weather.iter().flat_map(|layer| layer.instances().into_iter().map(|(i, _)| i)));
    }
    out
}

/// What one frame's layers hide.
#[derive(Debug, Clone)]
pub struct LayerFilter {
    layers: LevelLayers,
    game: LevelGame,
    /// The weather's instances (only read while weather or particles are
    /// hidden: otherwise both are drawn and it does not matter which).
    weather: HashSet<u32>,
}

impl LayerFilter {
    pub fn new(scene: &LevelScene, layers: LevelLayers) -> Self {
        let weather = if layers.shown(Layer::Weather) && layers.shown(Layer::Particles) { HashSet::new() } else { weather_instances(scene) };
        Self { layers, game: LevelGame::of(scene), weather }
    }

    /// A filter for `game` with `weather` as its weather instances.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn with(game: LevelGame, layers: LevelLayers, weather: HashSet<u32>) -> Self {
        Self { layers, game, weather }
    }

    /// Whether scene instance `index` is hidden.
    pub fn hides(&self, scene: &Scene, index: u32) -> bool {
        if self.layers.all_shown() {
            return false;
        }
        let Some(instance) = scene.instances.get(index as usize) else { return false };
        if self.weather.contains(&index) {
            return !self.layers.shown(Layer::Weather);
        }
        if classify(instance.tags, instance.pick, self.game == LevelGame::Halo4).is_some_and(|layer| !self.layers.shown(layer)) {
            return true;
        }
        instance.tags.intersects(COPY_TAGS) && source_layer(scene, instance.pick).is_some_and(|layer| !self.layers.shown(layer))
    }

    /// Drop the hidden instances from `visible`.
    pub fn filter_visible(&self, scene: &Scene, visible: &mut VisibleSet) {
        if self.layers.all_shown() {
            return;
        }
        visible.instances.retain(|&(i, _)| !self.hides(scene, i));
    }

    /// Hide the layers in `frame`: each per-view stage's own visible set
    /// loses the hidden instances, named stages are emptied, and transparent
    /// passes skip geometry when hidden. The stage order and clears stay.
    pub fn filter_frame(&self, scene: &Scene, frame: &mut FrameDesc) {
        if self.layers.all_shown() {
            return;
        }
        let named: Vec<&str> = Layer::ALL
            .into_iter()
            .filter(|&layer| !self.layers.shown(layer))
            .flat_map(|layer| neutered_stages(self.game, layer).iter().copied())
            .collect();
        let transparents = !self.layers.shown(Layer::Transparents);
        let paired_imposters = self.layers.shown(Layer::Instances) && self.layers.shown(Layer::Imposters);
        for stage in &mut frame.stages {
            // A soloed representation keeps its previous whole coverage.
            if !paired_imposters && matches!(stage.kind, StageKind::H4InstanceStipple { .. }) {
                stage.kind = StageKind::Draw;
            }
            if stage.kind.is_draw() {
                if named.contains(&stage.name) {
                    neuter(stage);
                    continue;
                }
                if transparents && stage.select.pass.is_transparent() {
                    stage.select.tags = without_transparent_geometry(self.game, stage);
                }
            }
            self.filter_stage_view(scene, stage);
        }
    }

    fn filter_stage_view(&self, scene: &Scene, stage: &mut StageDesc) {
        let Some(view) = &stage.view else { return };
        let Some(visible) = &view.visible else { return };
        if !visible.instances.iter().any(|&(i, _)| self.hides(scene, i)) {
            return;
        }
        let mut own = (**view).clone();
        if let Some(visible) = own.visible.as_mut() {
            visible.instances.retain(|&(i, _)| !self.hides(scene, i));
        }
        stage.view = Some(Arc::new(own));
    }
}

/// A Draw stage that draws nothing: no instance meets an empty selection.
/// Its clears, targets and place in the frame stay.
fn neuter(stage: &mut StageDesc) {
    stage.select.tags = DrawableTags(0);
}

/// Halo 2's frame toggles for `layers`.
pub fn halo2_toggles(layers: LevelLayers) -> H2FrameToggles {
    let fog = layers.shown(Layer::Fog);
    let weather = layers.shown(Layer::Weather);
    H2FrameToggles {
        fog,
        patchy: fog,
        water: layers.shown(Layer::Water),
        decorators: layers.shown(Layer::Decorators),
        bloom: layers.shown(Layer::Post),
        weather,
        weather_plates: weather,
        lens_flares: layers.shown(Layer::Flares),
        lights: layers.shown(Layer::Lights),
        shadows: layers.shown(Layer::Shadows),
        ..H2FrameToggles::default()
    }
}

/// The level's frame in `colour` with `layers`: `LevelScene::frame` when
/// every layer is shown; else Halo 2's toggled frame or the scene's, then
/// filtered ([`LayerFilter::filter_frame`]). After a layer change, call
/// [`visible_level_layered`] first with those layers: Reach chooses each
/// receiver's lighting route using the decals in that walk.
pub fn layered_frame(scene: &LevelScene, colour: DebugColour, layers: LevelLayers) -> FrameDesc {
    if layers.all_shown() {
        return scene.frame(colour);
    }
    let mut frame = match (&scene.halo2, colour) {
        (Some(halo2), DebugColour::Game) => halo2.frame_toggled(halo2_toggles(layers)),
        _ => scene.frame(colour),
    };
    LayerFilter::new(scene, layers).filter_frame(&scene.scene, &mut frame);
    frame
}

/// The per-game switches a layer sets before the walk: Halo 3 and ODST's
/// atmosphere, ODST's VISR (the walk reads it for the camera fx), Halo
/// CE's object fog. Set every walk, so the defaults are restored too.
fn apply_before_walk(scene: &LevelScene, layers: LevelLayers) {
    let fog = layers.shown(Layer::Fog);
    if let Some(halo3) = &scene.halo3 {
        halo3.state.set_fog_disabled(!fog);
        if let Some(odst) = &halo3.odst {
            odst.set_visr(layers.visr);
        }
    }
    if let Some(ce) = &scene.ce {
        ce.view.set_object_fog(fog);
    }
    // Halo 4's transparents and particles fog themselves with the view's
    // atmosphere: hidden with the screen fog.
    if let Some(halo4) = &scene.halo4 {
        halo4.lighting.exposure.set_fog_hidden(!fog);
    }
    // Reach's blended parts fog themselves too (FALLS-3).
    if let Some(reach) = &scene.reach {
        reach.set_fog_hidden(!fog);
    }
}

/// What a layer sets after the walk (which rebuilds the view's values):
/// Halo 3 and ODST's camera fx without bloom, SSAO, grading and
/// lightshafts while post is hidden. The view's visible cache key holds the
/// layers, so showing post again walks again and the camera fx is the
/// level's.
fn apply_after_walk(scene: &LevelScene, layers: LevelLayers) {
    if layers.shown(Layer::Post) {
        return;
    }
    if let Some(halo3) = &scene.halo3 {
        let mut fx = halo3.state.view().camera_fx;
        fx.bloom_intensity = 0.0;
        halo3.state.set_camera_fx(fx.without_halo3_post());
    }
}

/// Candidate draws for the loading card. All Clusters still clips to the
/// frustum. Include a full turn at the original FOV, retaining the actual
/// view's fade and LOD choices. Call [`visible_level_layered`] afterwards to
/// restore camera-dependent state (sky, fog, material inputs and visibility).
pub fn warm_level_visible(
    level: &Level,
    scene: &LevelScene,
    camera: &FlyingCamera,
    size: [u32; 2],
    layers: LevelLayers,
) -> VisibleSet {
    let mut state = CameraClusterState::default();
    let mut all = visible_level_layered(level, scene, camera, size, true, &mut state, layers).visible;
    let half = camera.view(size).projection[0][0].abs().recip().atan();
    let mut listed = vec![false; scene.scene.instances.len()];
    for &(i, _) in &all.instances {
        listed[i as usize] = true;
    }
    let headings = (std::f32::consts::PI / half).ceil().clamp(3.0, 12.0) as usize;
    let mut objects: HashSet<_> = all.objects.iter().copied().collect();
    for i in 1..headings {
        let delta = std::f32::consts::TAU * (i as f32 / headings as f32);
        let adjacent = FlyingCamera { yaw: camera.yaw + delta, ..*camera };
        let extra = visible_level_layered(level, scene, &adjacent, size, true, &mut state, layers);
        all.instances.extend(extra.visible.instances.into_iter().filter(|&(i, _)| !std::mem::replace(&mut listed[i as usize], true)));
        all.objects.extend(extra.visible.objects.into_iter().filter(|&id| objects.insert(id)));
    }
    // CE shares meshes and materials across placements.
    if let Some(ce) = &scene.ce && layers.shown(Layer::Objects) {
        let mesh = |i: u32| scene.scene.instances[i as usize].mesh.0;
        let mut seen: HashSet<_> = all.instances.iter().map(|&(i, _)| mesh(i)).collect();
        all.instances.extend(ce.objects.instances.clone().filter(|&i| seen.insert(mesh(i))).map(|i| (i, 1.0)));
    }
    let filter = LayerFilter::new(scene, layers);
    let shown = |id: u32| !filter.hides(&scene.scene, id);
    // A portal can admit entire cluster meshes outside those headings, and
    // looking straight up can miss every placed mesh even after a full turn.
    // Reach requests the alternative instance passes separately. Its
    // projected decals are submitted by cluster system, even off-screen.
    if scene.halo2.is_some() || scene.halo3.is_some() || scene.halo4.is_some() || scene.reach.is_some() {
        // From Halo 3 on a placement draws with its own cubemap. Reach's are
        // requested apart, from its materials' own lists.
        let own_cubes = scene.halo3.is_some() || scene.halo4.is_some();
        extend_warm_materials(&scene.scene, &scene.origins, &mut all, own_cubes, shown);
    }
    if scene.halo3.as_ref().is_some_and(|h| h.odst.is_some()) {
        crate::rasterizer::rasterizer_stipple_odst::extend_warm_opaque(&scene.scene, &mut all, shown);
    }
    all
}

/// Add to `visible` the first placement `shown` keeps of everything it
/// lacks: each part's material on each vertex layout and drawable kind, and
/// with `own_cubes` on each cubemap a placement picks. The index is into the
/// bitmap of a BSP: the structure's own (`origins`, by instance), which it
/// has with no cluster too, and for anything else its cluster's.
fn extend_warm_materials(scene: &Scene, origins: &[InstanceOrigin], visible: &mut VisibleSet, own_cubes: bool, shown: impl Fn(u32) -> bool) {
    let cube = |index: u32| own_cubes.then(|| {
        let instance = &scene.instances[index as usize];
        let bsp = match origins.get(index as usize) {
            Some(&(InstanceOrigin::Cluster { bsp, .. } | InstanceOrigin::Instance { bsp, .. })) => Some(bsp),
            _ => instance.cluster.map(|(bsp, _)| bsp),
        };
        (bsp, instance.cubemap)
    });
    extend_warm_placements(scene, visible, cube, shown);
}

/// [`extend_warm_materials`] with `own` what a placement picks for itself
/// ([`Scene::one_per_material`]).
pub(crate) fn extend_warm_placements<K: Eq + std::hash::Hash + Clone>(scene: &Scene, visible: &mut VisibleSet, own: impl Fn(u32) -> K, shown: impl Fn(u32) -> bool) {
    let eligible = DrawableTags::STRUCTURE.union(DrawableTags::OBJECT).union(DrawableTags::INSTANCE)
        .union(DrawableTags::DECAL).union(DrawableTags::DECAL_BUMP).union(DrawableTags::DECAL_LIT)
        .union(DrawableTags::DECORATOR).union(DrawableTags::WATER).union(DrawableTags::SKY)
        .union(DrawableTags::PARTICLES).union(DrawableTags::PATCHY_FOG);
    let mut present = vec![false; scene.instances.len()];
    for &(index, _) in &visible.instances {
        present[index as usize] = true;
    }
    let others = (0..present.len() as u32).filter(|&index| !present[index as usize] && shown(index));
    let placed = visible.instances.iter().map(|&(index, _)| index).chain(others).filter(|&index| {
        let tags = scene.instances[index as usize].tags;
        tags.intersects(eligible) && !tags.intersects(DrawableTags::RIG)
    });
    let picked = scene.one_per_material(placed, own);
    visible.instances.extend(picked.into_iter().filter(|&index| !present[index as usize]).map(|index| (index, 1.0)));
}

/// What a level asks for behind its loading card: [`warm_level_visible`]
/// from `camera` and `colour`'s frame, every layer shown whatever the view
/// hides. A layer that starts hidden is requested with the rest, so showing
/// it later holds nothing. The view's own walk must follow, as it must after
/// [`warm_level_visible`].
pub fn warm_level(level: &Level, scene: &LevelScene, colour: DebugColour, camera: &FlyingCamera, size: [u32; 2]) -> WarmLevel {
    let layers = LevelLayers::ALL_ON;
    let visible = warm_level_visible(level, scene, camera, size, layers);
    // The frame follows the last walk, which turned away from the camera.
    visible_level_layered(level, scene, camera, size, false, &mut CameraClusterState::default(), layers);
    WarmLevel { visible, frame: layered_frame(scene, colour, layers) }
}

/// [`visible_level`] with `layers`: the per-game switches set, the walk,
/// then the hidden instances dropped.
pub fn visible_level_layered(
    level: &Level,
    scene: &LevelScene,
    camera: &FlyingCamera,
    size: [u32; 2],
    all_clusters: bool,
    state: &mut CameraClusterState,
    layers: LevelLayers,
) -> VisibleLevel {
    let mut visible = walk_level_layered(level, scene, camera, size, all_clusters, state, layers);
    filter_visible_layers(scene, &scene.scene, &mut visible.visible, layers);
    visible
}

/// The walk of [`visible_level_layered`] alone, nothing dropped yet: an
/// editor corrects and publishes the set for its edits and hidden objects
/// ([`publish_visible`](crate::render::render_visibility_publish::publish_visible))
/// before [`filter_visible_layers`].
pub fn walk_level_layered(
    level: &Level,
    scene: &LevelScene,
    camera: &FlyingCamera,
    size: [u32; 2],
    all_clusters: bool,
    state: &mut CameraClusterState,
    layers: LevelLayers,
) -> VisibleLevel {
    apply_before_walk(scene, layers);
    let visible = visible_level(level, scene, camera, size, all_clusters, state);
    apply_after_walk(scene, layers);
    visible
}

/// Drop the hidden layers' instances of `drawn` (`loaded`'s scene, or a
/// live edit's copy of it) from `visible`.
pub fn filter_visible_layers(loaded: &LevelScene, drawn: &Scene, visible: &mut VisibleSet, layers: LevelLayers) {
    if layers.all_shown() {
        return;
    }
    LayerFilter::new(loaded, layers).filter_visible(drawn, visible);
    // Reach decides which distant meshes need two-pass lighting from
    // the decal drawables still present in the editor's view.
    if !layers.shown(Layer::Decals) && let Some(reach) = &loaded.reach {
        reach.set_frame_visible(visible);
    }
    // ODST's fade stages draw lists of their own, split from this set.
    if let Some(odst) = loaded.halo3.as_ref().and_then(|halo3| halo3.odst.as_ref()) {
        odst.set_frame_visible(visible);
    }
}

/// The layers a level has, for the menu.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AvailableLayers {
    pub mask: u32,
    /// ODST with a vision mode read.
    pub visr: bool,
}

impl AvailableLayers {
    pub fn has(self, layer: Layer) -> bool {
        self.mask & layer.bit() != 0
    }
}

/// The layers `scene` draws: those its instances belong to, those whose
/// stages its game frame has, and its game's setters (Halo 3 and ODST's
/// atmosphere and camera fx; Halo 2's fog and bloom; Halo CE's fog).
pub fn available_layers(scene: &LevelScene) -> AvailableLayers {
    let game = LevelGame::of(scene);
    let weather = weather_instances(scene);
    let mut mask = 0u32;
    for (i, instance) in scene.scene.instances.iter().enumerate() {
        if weather.contains(&(i as u32)) {
            mask |= Layer::Weather.bit();
        } else if let Some(layer) = classify(instance.tags, instance.pick, game == LevelGame::Halo4) {
            mask |= layer.bit();
        }
    }
    let frame = scene.frame(DebugColour::Game);
    for stage in frame.stages.iter().filter(|s| s.kind.is_draw()) {
        if stage.select.pass.is_transparent() && stage.select.tags != without_transparent_geometry(game, stage) {
            mask |= Layer::Transparents.bit();
        }
        for layer in Layer::ALL {
            if neutered_stages(game, layer).contains(&stage.name) {
                mask |= layer.bit();
            }
        }
    }
    match game {
        LevelGame::Halo3 | LevelGame::Odst => mask |= Layer::Fog.bit() | Layer::Post.bit(),
        LevelGame::Halo2 => {
            mask |= Layer::Fog.bit() | Layer::Post.bit();
            if let Some(halo2) = &scene.halo2 {
                if halo2.lights.iter().any(|light| light.is_drawn()) {
                    mask |= Layer::Lights.bit();
                }
                if !halo2.lens_flares.is_empty() || !halo2.light_flares.is_empty() || !halo2.object_flares.is_empty() {
                    mask |= Layer::Flares.bit();
                }
            }
        }
        LevelGame::HaloCe => {
            mask |= Layer::Fog.bit();
            if let Some(ce) = &scene.ce
                && ce.view.assembly.bsps.iter().flat_map(|bsp| bsp.clusters.iter()).any(|c| c.mirrors.iter().any(|m| !m.vertices.is_empty()))
            {
                mask |= Layer::Mirrors.bit();
            }
        }
        LevelGame::Reach => {
            if let Some(reach) = &scene.reach
                && (reach.patchy.is_some() || reach.planar_fogs.is_some())
            {
                mask |= Layer::Fog.bit();
            }
        }
        LevelGame::Halo4 => {
            if let Some(halo4) = &scene.halo4 {
                if halo4.fog.is_some() || halo4.volume_fog.is_some() || halo4.patchy_fog.is_some() {
                    mask |= Layer::Fog.bit();
                }
                if halo4.lights_quad.is_some() || halo4.light_shadows.is_some() || halo4.forward.is_some() {
                    mask |= Layer::Lights.bit();
                }
            }
        }
        LevelGame::Plain => {}
    }
    let visr = scene.halo3.as_ref().and_then(|h| h.odst.as_ref()).is_some_and(|odst| odst.visr.is_some());
    AvailableLayers { mask, visr }
}

/// The tests' scene of one instance of each kind a level draws, and the
/// filter and visible set they run (also Baboon's Layers card test).
#[cfg(any(test, feature = "test-support"))]
pub mod fixtures {
    use super::*;
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
    use blam_sim::visibility::visibility_collection::FadeRange;
    use crate::render::render_instance::Instance;
    use crate::render::render_instance::InstanceLighting;
    use crate::render::render_mesh::MeshId;

    pub fn instance(tags: DrawableTags, pick: PickId) -> Instance {
        Instance {
            mesh: MeshId(0),
            transform: IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags,
            pick,
        }
    }

    /// One instance of each kind a level draws, with the layer it must
    /// belong to (the weather particle is told apart by the weather set).
    pub fn cases() -> Vec<(Instance, Option<Layer>)> {
        type T = DrawableTags;
        vec![
            (instance(T::STRUCTURE, PickId(0)), Some(Layer::Structure)),                         // 0
            (instance(T::INSTANCE, PickId(1)), Some(Layer::Instances)),                          // 1
            (instance(T::STRUCTURE.union(T::SKY), PickId(2)), Some(Layer::Sky)),                 // 2: a sky cluster
            (instance(T::SKY.union(T::OBJECT), PickId::object(9)), Some(Layer::Sky)),            // 3: a Halo 3 sky object
            (instance(T::OBJECT, PickId::object(1)), Some(Layer::Objects)),                      // 4
            (instance(T::DECAL_LIT, PickId::NONE), Some(Layer::Decals)),                         // 5
            (instance(T::DECAL.union(T::DECAL_BUMP), PickId::NONE), Some(Layer::Decals)),        // 6
            (instance(T::WATER, PickId::NONE), Some(Layer::Water)),                              // 7
            (instance(T::DECORATOR, PickId::NONE), Some(Layer::Decorators)),                     // 8
            (instance(T::PATCHY_FOG.union(T::SKY), PickId::new(6, 0)), Some(Layer::Fog)),        // 9: Halo 3's sheet
            (instance(T::LIGHT_VOLUME, PickId::new(6, 0)), Some(Layer::Fog)),                    // 10: Reach's patchy quad
            (instance(T::LIGHT_VOLUME, PickId::new(15, 0)), None),                               // 11: Reach's SSAO
            (instance(T::LIGHT_VOLUME, PickId::new(12, 3)), Some(Layer::Lights)),                // 12
            (instance(T::FLARE, PickId::NONE), Some(Layer::Flares)),                             // 13
            (instance(T::SHADOW_CASTER, PickId::object(1)), Some(Layer::Shadows)),               // 14: object 1's mirror
            (instance(T::SHADOW_CASTER, PickId(1)), Some(Layer::Shadows)),                       // 15: instance 1's mirror
            (instance(T::SHADOW_VOLUME, PickId::new(11, 0)), Some(Layer::Shadows)),              // 16: a shadow box
            (instance(T::IMPOSTER.union(T::SHADOW_VOLUME), PickId::NONE), Some(Layer::Imposters)), // 17
            (instance(T::H4_FORWARD_LIGHT.union(T::SHADOW_VOLUME), PickId(0)), Some(Layer::Lights)), // 18: structure's forward copy
            (instance(T::H4_SHADOW_MIRROR.union(T::SHADOW_CASTER), PickId::object(1)), Some(Layer::Shadows)), // 19
            (instance(T::PARTICLES, PickId::NONE), Some(Layer::Particles)),                      // 20
            (instance(T::PARTICLES, PickId::NONE), Some(Layer::Weather)),                        // 21: weather
            (instance(T::CE_DETAIL_OBJECT, PickId::NONE), Some(Layer::DetailObjects)),           // 22
            (instance(T::SCREEN, PickId::NONE), None),                                           // 23: a fog or bloom quad
            (instance(T::SCREEN.union(T::SKY), PickId::NONE), None),                             // 24: Reach's screen fog
        ]
    }

    pub const WEATHER: u32 = 21;

    pub fn scene() -> Scene {
        Scene { instances: cases().into_iter().map(|(i, _)| i).collect(), ..Scene::default() }
    }

    pub fn filter(layers: LevelLayers) -> LayerFilter {
        LayerFilter::with(LevelGame::Halo3, layers, HashSet::from([WEATHER]))
    }

    pub fn every_instance(scene: &Scene) -> VisibleSet {
        VisibleSet { instances: (0..scene.instances.len() as u32).map(|i| (i, 1.0)).collect(), objects: Vec::new() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::fixtures::*;
    use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
    use crate::render::render_instance::Instance;
    use crate::render::render_mesh::{MeshDesc, MeshEntry, MeshId, MeshPart, PartKind};
    use crate::render::render_visibility::LevelWalk;
    use crate::render_methods::render_method_submit::MaterialId;
    use blam_tags::math::real_math::Aabb;
    use crate::render::render_stages::ClearValues;
    use crate::render::render_stages::Select;
    use crate::render::render_stages::StageView;

    #[test]
    fn each_instance_belongs_to_its_layer() {
        let cases = cases();
        for (k, (instance, expected)) in cases.iter().enumerate() {
            let got = if k as u32 == WEATHER { Some(Layer::Weather) } else { classify(instance.tags, instance.pick, false) };
            assert_eq!(got, *expected, "case {k}: {:?}", instance.tags);
        }
        // Halo 4's light cone is an OBJECT quad of pick kind 13; elsewhere
        // the same instance is an object.
        let cone = instance(DrawableTags::OBJECT, PickId::new(LIGHT_CONE_PICK_KIND, 0));
        assert_eq!(classify(cone.tags, cone.pick, true), Some(Layer::LightVolumes));
        assert_eq!(classify(cone.tags, cone.pick, false), Some(Layer::Objects));
    }

    /// Each layer hidden removes exactly its own instances, plus the copies
    /// made of them (object 1's and instance 1's mirrors, the structure's
    /// forward-lit copy); every other instance stays. All shown removes none.
    #[test]
    fn each_toggle_removes_exactly_its_instances() {
        let scene = scene();
        let cases = cases();
        let mut all = every_instance(&scene);
        filter(LevelLayers::ALL_ON).filter_visible(&scene, &mut all);
        assert_eq!(all.instances.len(), scene.instances.len(), "every layer shown hides nothing");
        let copies: &[(Layer, &[u32])] = &[(Layer::Objects, &[14, 19]), (Layer::Instances, &[15]), (Layer::Structure, &[18])];
        for layer in Layer::ALL {
            let mut visible = every_instance(&scene);
            filter(LevelLayers::ALL_ON.without(layer)).filter_visible(&scene, &mut visible);
            let kept: HashSet<u32> = visible.instances.iter().map(|&(i, _)| i).collect();
            let extra = copies.iter().find(|(l, _)| *l == layer).map_or(&[][..], |(_, list)| *list);
            for (k, (_, expected)) in cases.iter().enumerate() {
                let k = k as u32;
                let should_hide = *expected == Some(layer) || extra.contains(&k);
                assert_eq!(!kept.contains(&k), should_hide, "{layer:?} hidden: case {k}");
            }
        }
        // Control: the SSAO quad and the screen quads are never hidden.
        let mut none = LevelLayers::ALL_ON;
        for layer in Layer::ALL {
            none.set(layer, false);
        }
        let mut visible = every_instance(&scene);
        filter(none).filter_visible(&scene, &mut visible);
        let kept: Vec<u32> = visible.instances.iter().map(|&(i, _)| i).collect();
        assert_eq!(kept, vec![11, 23, 24]);
    }

    /// `scene` with a mesh and a material for each instance, so that no
    /// placement stands in for another.
    fn with_own_materials(mut scene: Scene) -> Scene {
        for (k, instance) in scene.instances.iter_mut().enumerate() {
            instance.mesh = MeshId(k as u32);
        }
        scene.meshes = (0..scene.instances.len() as u32)
            .map(|k| MeshEntry {
                desc: MeshDesc {
                    layout: VertexLayout::plain(),
                    vertices: Arc::from([]),
                    indices: Arc::from([]),
                    parts: vec![MeshPart { index_start: 0, index_count: 3, material: MaterialId(k), kind: PartKind::Opaque, sort: None }],
                    streams: Vec::new(),
                    bounds: Aabb::EMPTY,
                },
            })
            .collect();
        scene
    }

    /// What no heading reached still gets a placement to ask for its
    /// materials, whichever layer is hidden: hiding one leaves out that
    /// layer's own and nothing else's.
    #[test]
    fn the_warm_set_loses_only_a_hidden_layers_own_materials() {
        let scene = with_own_materials(scene());
        let warm = |layers: LevelLayers| {
            let hidden = filter(layers);
            let mut visible = VisibleSet { instances: vec![(0, 0.5)], objects: Vec::new() };
            extend_warm_materials(&scene, &[], &mut visible, true, |id| !hidden.hides(&scene, id));
            assert_eq!(visible.instances[0], (0, 0.5), "what a heading found keeps its fade");
            visible.instances.iter().map(|&(id, _)| id).collect::<HashSet<u32>>()
        };
        let all = warm(LevelLayers::ALL_ON);
        assert_eq!(all, HashSet::from([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 20, WEATHER, 24]), "the rig's own instances have lists of their own");
        for layer in Layer::ALL {
            let layers = LevelLayers::ALL_ON.without(layer);
            let hidden = filter(layers);
            let expected: HashSet<u32> = all.iter().copied().filter(|&id| id == 0 || !hidden.hides(&scene, id)).collect();
            assert_eq!(warm(layers), expected, "{layer:?} hidden");
        }
    }

    /// Placements of one material each bring the cubemap they draw with,
    /// where the game gives a placement its own. Control: where it does
    /// not, one placement asks for the material.
    #[test]
    fn the_warm_set_reaches_each_placements_cubemap() {
        let placed = |cluster, cubemap| Instance { cluster, cubemap, ..instance(DrawableTags::INSTANCE, PickId::NONE) };
        let mut scene = with_own_materials(Scene { instances: vec![instance(DrawableTags::INSTANCE, PickId::NONE)], ..Scene::default() });
        scene.instances = vec![
            placed(Some((0, 1)), Some(0)),
            placed(Some((0, 2)), Some(0)),
            placed(Some((0, 2)), Some(3)),
            placed(Some((1, 0)), Some(3)),
            placed(Some((1, 0)), None),
        ];
        for (own_cubes, expected) in [(true, vec![0, 2, 3, 4]), (false, vec![0])] {
            let mut visible = VisibleSet::default();
            extend_warm_materials(&scene, &[], &mut visible, own_cubes, |_| true);
            assert_eq!(visible.instances.iter().map(|&(id, _)| id).collect::<Vec<_>>(), expected, "own cubemaps {own_cubes}");
        }
    }

    /// Structure in no cluster still draws with its own BSP's cubemaps, so
    /// the same image index of two BSPs is two cubemaps. Control: a layer's
    /// drawable in no cluster has none, and one stands for them all.
    #[test]
    fn the_warm_set_tells_apart_the_cubemaps_of_two_bsps() {
        let placed = || Instance { cluster: None, cubemap: Some(3), ..instance(DrawableTags::INSTANCE, PickId::NONE) };
        let mut scene = with_own_materials(Scene { instances: vec![placed()], ..Scene::default() });
        scene.instances = (0..5).map(|_| placed()).collect();
        let warm = |origins: [InstanceOrigin; 5]| {
            let mut visible = VisibleSet::default();
            extend_warm_materials(&scene, &origins, &mut visible, true, |_| true);
            visible.instances.iter().map(|&(id, _)| id).collect::<Vec<_>>()
        };
        let structure = [
            InstanceOrigin::Instance { bsp: 0, index: 0 },
            InstanceOrigin::Instance { bsp: 0, index: 1 },
            InstanceOrigin::Instance { bsp: 1, index: 0 },
            InstanceOrigin::Cluster { bsp: 1, cluster: 4 },
            InstanceOrigin::Cluster { bsp: 2, cluster: 0 },
        ];
        assert_eq!(warm(structure), [0, 2, 4]);
        assert_eq!(warm([InstanceOrigin::Layer { layer: 0, pick: PickId::NONE }; 5]), [0]);
    }

    fn stage(name: &'static str, kind: StageKind, tags: DrawableTags, pass: PassFilter, own: Option<Vec<u32>>) -> StageDesc {
        StageDesc {
            name,
            kind,
            select: Select { tags, pass },
            clear: Some(ClearValues { color: Some([0.0; 4]), depth: None, stencil: None }),
            view: own.map(|list| {
                Arc::new(StageView {
                    view: Default::default(),
                    visible: Some(VisibleSet { instances: list.into_iter().map(|i| (i, 1.0)).collect(), objects: Vec::new() }),
                    viewport: None,
                })
            }),
            ..StageDesc::default()
        }
    }

    fn frame() -> FrameDesc {
        type T = DrawableTags;
        FrameDesc {
            stages: vec![
                stage("clear", StageKind::Clear, DrawableTags(0), PassFilter::All, None),
                stage("albedo", StageKind::Draw, T::STRUCTURE.union(T::OBJECT), PassFilter::Opaque, None),
                stage("shadow generate", StageKind::Draw, T::SHADOW_CASTER, PassFilter::Opaque, Some(vec![14, 15, 19])),
                stage("transparents", StageKind::Draw, T::STRUCTURE.union(T::OBJECT), PassFilter::Transparent, None),
                stage("screen fog", StageKind::Draw, T::SCREEN, PassFilter::All, Some(vec![24])),
                stage("fog", StageKind::Draw, T::STRUCTURE, PassFilter::Opaque, None),
                stage("particles", StageKind::Draw, T::PARTICLES, PassFilter::Transparent, Some(vec![20, 21])),
            ],
            ..FrameDesc::default()
        }
    }

    /// What a stage draws, for comparing frames.
    fn shape(frame: &FrameDesc) -> Vec<(&'static str, u32, Option<Vec<u32>>, bool)> {
        frame
            .stages
            .iter()
            .map(|s| {
                let own = s.view.as_ref().and_then(|v| v.visible.as_ref()).map(|v| v.instances.iter().map(|&(i, _)| i).collect());
                (s.name, s.select.tags.0, own, s.clear.is_some())
            })
            .collect()
    }

    /// Every layer shown leaves the frame as it was; a hidden layer empties
    /// its instances from the per-view stages' own sets, and only its own
    /// game's named stages; transparent geometry hidden empties pure
    /// geometry stages and leaves dedicated particle stages. Clears always stay.
    #[test]
    fn each_toggle_changes_only_its_stages() {
        let scene = scene();
        let original = shape(&frame());
        let mut same = frame();
        filter(LevelLayers::ALL_ON).filter_frame(&scene, &mut same);
        assert_eq!(shape(&same), original);

        let changed = |game: LevelGame, layer: Layer| -> Vec<(&'static str, u32, Option<Vec<u32>>, bool)> {
            let mut f = frame();
            LayerFilter::with(game, LevelLayers::ALL_ON.without(layer), HashSet::from([WEATHER])).filter_frame(&scene, &mut f);
            shape(&f).into_iter().zip(&original).filter(|(a, b)| a != *b).map(|(a, _)| a).collect()
        };
        assert_eq!(changed(LevelGame::Halo3, Layer::Objects), vec![("shadow generate", DrawableTags::SHADOW_CASTER.0, Some(vec![15]), true)]);
        assert_eq!(changed(LevelGame::Halo3, Layer::Shadows), vec![("shadow generate", DrawableTags::SHADOW_CASTER.0, Some(vec![]), true)]);
        assert_eq!(changed(LevelGame::Halo3, Layer::Weather), vec![("particles", DrawableTags::PARTICLES.0, Some(vec![20]), true)]);
        assert_eq!(changed(LevelGame::Halo3, Layer::Particles), vec![("particles", DrawableTags::PARTICLES.0, Some(vec![21]), true)]);
        assert_eq!(changed(LevelGame::Halo3, Layer::Transparents), vec![("transparents", 0, None, true)]);
        // Reach's screen fog is a stage; Halo 3's fog is a setter and its
        // sheets, so its frame keeps a stage called "screen fog".
        assert_eq!(changed(LevelGame::Reach, Layer::Fog), vec![("screen fog", 0, Some(vec![24]), true)]);
        assert!(changed(LevelGame::Halo3, Layer::Fog).is_empty());
        assert_eq!(changed(LevelGame::HaloCe, Layer::Fog), vec![("fog", 0, None, true)]);
        assert_eq!(changed(LevelGame::Halo4, Layer::Fog), vec![("screen fog", 0, Some(vec![24]), true)]);
        // A layer with nothing in this frame changes nothing.
        assert!(changed(LevelGame::Halo3, Layer::Decorators).is_empty());
        // A clear stage is never emptied, even by name.
        let mut f = FrameDesc { stages: vec![stage("screen fog", StageKind::Clear, DrawableTags::SCREEN, PassFilter::All, None)], ..FrameDesc::default() };
        LayerFilter::with(LevelGame::Reach, LevelLayers::ALL_ON.without(Layer::Fog), HashSet::new()).filter_frame(&scene, &mut f);
        assert_eq!(f.stages[0].select.tags, DrawableTags::SCREEN);
    }

    #[test]
    fn halo4_stipple_requires_both_visible_layers() {
        let bytes = Arc::new(std::collections::HashMap::from([(1, 128), (2, 128)]));
        let frame = FrameDesc {
            stages: [false, true].into_iter().map(|inverted| StageDesc {
                kind: StageKind::H4InstanceStipple { bytes: bytes.clone(), inverted },
                ..Default::default()
            }).collect(),
            ..Default::default()
        };
        for (layer, paired) in [(Layer::Instances, false), (Layer::Imposters, false), (Layer::Lights, true)] {
            let mut filtered = frame.clone();
            LayerFilter::with(LevelGame::Halo4, LevelLayers::ALL_ON.without(layer), HashSet::new())
                .filter_frame(&Scene::default(), &mut filtered);
            assert!(filtered.stages.iter().all(|s| matches!(s.kind, StageKind::H4InstanceStipple { .. }) == paired));
        }
    }

    #[test]
    fn transparent_geometry_keeps_effects_in_each_titles_stage_order() {
        use blam_sim::render::camera_fx_settings::CameraFxValues;
        use crate::rasterizer::rasterizer_states::ShaderId;
        use crate::render::render_structure_halo1::{ce_level_frame, ce_mirror_glass_stage};
        use crate::render::screen_postprocess::PostChainOf as _;
        use crate::render::views::{
            render_player_view as h3, render_player_view_halo2 as h2, render_player_view_halo4 as h4,
            render_player_view_odst as odst, render_player_view_reach as reach,
        };
        use blam_tags::game::GameId;
        type T = DrawableTags;

        let scene = scene();
        let post = CameraFxValues::default().post_chain();
        let mut ce = ce_level_frame([0.0; 3]);
        ce.stages.push(ce_mirror_glass_stage());
        let h2 = h2::h2_level_frame(
            &Default::default(), 23, [0.0; 3],
            h2::H2LevelOptions { particles: true, holograms: true, ..Default::default() },
            h2::z_target_stage(0.05, 100.0, 0.05),
        );
        let h4 = |game| h4::with_engine_clears(h4::h4_level_frame(23, [0.0; 4], Vec::new()), game);
        let cases = [
            ("CE", LevelGame::HaloCe, ce, "transparents", DrawableTags(0)),
            ("Halo 2", LevelGame::Halo2, h2, "h2 transparent", T::PARTICLES),
            ("Halo 3", LevelGame::Halo3, h3::halo3_frame(&post, &[], &[]), TRANSPARENTS_STAGE, T::PARTICLES.union(T::PATCHY_FOG)),
            ("ODST", LevelGame::Odst, odst::odst_frame(&post, &[], &[], &Default::default()).0, TRANSPARENTS_STAGE, T::PARTICLES.union(T::PATCHY_FOG)),
            ("Reach", LevelGame::Reach, reach::reach_level_frame(ShaderId(1), Vec::new()), "transparents", T::PARTICLES.union(T::PATCHY_FOG)),
            ("Halo 4", LevelGame::Halo4, h4(GameId::Halo4), "transparents", T::PARTICLES.union(T::PATCHY_FOG)),
            ("H2A", LevelGame::Halo4, h4(GameId::Halo2Amp), "transparents", T::PARTICLES.union(T::PATCHY_FOG)),
        ];
        for (title, game, original, sorted, retained) in cases {
            let mut filtered = original.clone();
            LayerFilter::with(game, LevelLayers::ALL_ON.without(Layer::Transparents), HashSet::new())
                .filter_frame(&scene, &mut filtered);
            assert!(original.stages.iter().any(|s| s.name == sorted), "{title}");
            assert_eq!(original.stages.len(), filtered.stages.len(), "{title}");
            for (before, after) in original.stages.iter().zip(&filtered.stages) {
                let expected = if before.name == sorted {
                    retained
                } else if before.kind.is_draw() && before.select.pass.is_transparent() {
                    DrawableTags(0)
                } else {
                    before.select.tags
                };
                assert_eq!(after.select.tags, expected, "{title}: {}", before.name);
                assert_eq!(after.name, before.name, "{title}");
                assert_eq!(after.select.pass, before.select.pass, "{title}: {}", before.name);
                assert_eq!(after.entry, before.entry, "{title}: {}", before.name);
                assert_eq!(after.order, before.order, "{title}: {}", before.name);
                assert_eq!(after.clear, before.clear, "{title}: {}", before.name);
                assert_eq!(after.targets, before.targets, "{title}: {}", before.name);
                assert_eq!(after.depth_read_only, before.depth_read_only, "{title}: {}", before.name);
            }
        }
    }

    #[test]
    fn fog_particles_and_weather_can_be_hidden_independently_in_the_shared_sort() {
        use crate::render::views::{render_player_view as h3, render_player_view_reach as reach};
        type T = DrawableTags;
        let mut scene = scene();
        // Reach fog uses both LIGHT_VOLUME and PATCHY_FOG.
        scene.instances[10].tags = scene.instances[10].tags.union(T::PATCHY_FOG);
        for (game, name, tags, fog) in [
            (LevelGame::Halo3, TRANSPARENTS_STAGE, h3::TRANSPARENTS_SELECT, 9),
            (LevelGame::Reach, "transparents", reach::SORTED_TRANSPARENTS_SELECT, 10),
        ] {
            for (hidden, expected) in [
                (None, vec![20, fog, WEATHER]),
                (Some(Layer::Fog), vec![20, WEATHER]),
                (Some(Layer::Particles), vec![fog, WEATHER]),
                (Some(Layer::Weather), vec![20, fog]),
            ] {
                let mut layers = LevelLayers::ALL_ON.without(Layer::Transparents);
                if let Some(layer) = hidden {
                    layers.set(layer, false);
                }
                // Geometry and effects share this visible set; stage admission
                // still checks the tags after filtering its own view.
                let mut frame = FrameDesc {
                    stages: vec![stage(name, StageKind::Draw, tags, PassFilter::Transparent, Some(vec![0, 20, 3, fog, WEATHER, 4]))],
                    ..FrameDesc::default()
                };
                LayerFilter::with(game, layers, HashSet::from([WEATHER])).filter_frame(&scene, &mut frame);
                let stage = &frame.stages[0];
                let visible = stage.view.as_ref().unwrap().visible.as_ref().unwrap();
                let drawn: Vec<u32> = visible.instances.iter().map(|&(i, _)| i)
                    .filter(|&i| scene.instances[i as usize].tags.intersects(stage.select.tags))
                    .collect();
                assert_eq!(drawn, expected, "{game:?}: {hidden:?}");
            }
        }
    }

    /// A level with no game frame: every layer shown is today's frame, and
    /// the debug frame keeps its stages with a layer hidden.
    #[test]
    fn every_layer_shown_is_todays_frame() {
        let level = LevelScene {
            scene: scene(),
            meshes: Vec::new(),
            origins: Vec::new(),
            material_base: Vec::new(),
            cluster_counts: Vec::new(),
            bucket_instances: Default::default(),
            halo3: None,
            reach: None,
            halo4: None,
            halo2: None,
            ce: None,
            walk: LevelWalk::default(),
            cloth: Default::default(),
        };
        for colour in DebugColour::ALL {
            assert_eq!(shape(&layered_frame(&level, colour, LevelLayers::ALL_ON)), shape(&level.frame(colour)), "{colour:?}");
            let hidden = layered_frame(&level, colour, LevelLayers::ALL_ON.without(Layer::Sky));
            assert_eq!(hidden.stages.len(), level.frame(colour).stages.len());
        }
        assert_eq!(LevelGame::of(&level), LevelGame::Plain);
        let available = available_layers(&level);
        // Its instances' layers; no weather (no game part names any), no
        // game setter, no VISR.
        assert!(available.has(Layer::Structure) && available.has(Layer::Particles) && !available.has(Layer::Weather));
        assert!(!available.has(Layer::Post) && !available.has(Layer::Mirrors) && !available.visr);
    }

    #[test]
    fn layer_lists_parse_and_round_trip() {
        assert_eq!(LevelLayers::parse_off(""), Ok(LevelLayers::ALL_ON));
        let parsed = LevelLayers::parse_off("sky, objects,+visr").expect("known names");
        assert!(!parsed.shown(Layer::Sky) && !parsed.shown(Layer::Objects) && parsed.shown(Layer::Structure) && parsed.visr);
        assert!(LevelLayers::parse_off("skye").is_err(), "a misspelt layer is refused");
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
        // Halo 2's toggles: all shown is its default frame.
        assert_eq!(halo2_toggles(LevelLayers::ALL_ON), H2FrameToggles::default());
        let h2 = halo2_toggles(LevelLayers::ALL_ON.without(Layer::Weather));
        assert!(!h2.weather && !h2.weather_plates && h2.fog && h2.lights);
    }

}
