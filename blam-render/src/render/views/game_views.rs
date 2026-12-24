//! What one view of each game works out before it lists its stages, and what it
//! keeps from frame to frame.
//!
//! A view has one field per feature. Only that feature writes it, in the order
//! of the frame's features; after that everyone may read it: later features,
//! every material's `View` block, the stages. Nothing of a view is in the
//! world, so two panes on one level never see each other's values.
//!
//! ODST has the views of Halo 3, Halo 2 Anniversary those of Halo 4.

use std::sync::Arc;

use blam_sim::geometry::geometry_definitions_halo2::H2PrtLighting;
use blam_sim::render::camera_fx_settings::{CameraFxValues, ExposureStops, SelfIllum};
use blam_sim::render::lighting_interface::ProbeLighting;
use blam_sim::render::render_fog_halo1::Halo1ViewFog;
use blam_sim::render::render_view::View;
use blam_sim::scenario::level_wind::WindClock;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::sky_atm::atmosphere::AtmosphereConstants;
use blam_tags::game::GameId;

use crate::effects::effect_feed::{EffectViewTerms, ParticleFog, ReachParticleFog};
use crate::effects::particle_emitter::studio_particle_lighting;
use crate::render::render_studio::studio_light_direction;
use crate::render::lighting_interface_reach::gel::ReachGel;
use crate::render::render_frame_slots::{Halo1Slot, Halo2Slot, Halo3Slot, Halo4Slot, ReachSlot};
use crate::render::render_game_frame::{FrameContext, FrameGame};
use crate::render::render_object_layer::ObjectView;
use crate::render::render_structure_halo1::surfaces::SurfaceRuns;
use crate::render::render_view_features::{
    CeFlaresView, CeLightViewState, CeLightsView, CeShadowsView, CeWeatherView, FeatureGame, FlaresView, Gen3WeatherView, GradingView, H2Bloom,
    H2FlaresView, H2FogView, H2LightViewState, H2LightsView, H2Outside, H2PatchyView, H2ShadowsView, H2WeatherView, H4FogView, H4LightViewState,
    H4LightsView, H4ShadowsView, H4VolumeFogView, Halo3LightViewState, Halo3LightsView, Halo3ShadowsView, LightShaftView, PatchyFogView,
    PlanarFogSplit, ReachFogView, ReachLightViewState, ReachLightsView, ReachShadowsView, ReachWeatherView, ScreenEffectView, UnderwaterView, VisrView,
};
use crate::render::render_visibility::VisibleLevel;
use crate::render::render_visibility_reach::ReachInstanceOrder;
use crate::render::views::render_view_frame::GameView;
use crate::render_methods::engine_rows::Wetness;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::structures::structure_instance_imposters::ImposterView;

// ---------------------------------------------------------------------------
// Halo CE

#[derive(Default)]
pub struct Halo1View {
    pub objects: ObjectView,
    pub surfaces: Option<Arc<SurfaceRuns>>,
    pub mirror: Option<Arc<MirrorView>>,
    pub sky: Option<u16>,
    pub fog: Halo1ViewFog,
    pub weather: CeWeatherView,
    pub lights: CeLightsView,
    pub shadows: CeShadowsView,
    pub flares: CeFlaresView,
    pub screen: ScreenEffectView,
    /// The scenario's flag `color correction (ntsc->srgb)`: the finished
    /// picture gets one stage more.
    pub color_correction: bool,
}

/// The one mirror of a view, made while the view collects what it sees, when
/// the camera sees one of the mirror's receivers.
///
/// It walks the level again from the mirror's cluster, with the real camera's
/// far distance and sky. It draws at most 512 objects, and decals by drawn
/// cluster without a test of their spheres.
pub struct MirrorView {
    /// The reflected camera: its near plane is the mirror's plane, its far
    /// plane [`Self::far`].
    pub view: View,
    /// 1024, or the opaque distance of the real camera's fog when that is
    /// nearer.
    pub far: f32,
    pub visible: VisibleLevel,
    /// Reflected portal volumes, including the mirror's own near plane.
    pub lighting_visibility: Option<Arc<blam_sim::visibility::visibility_portal_traversal_halo1::CeVisibility>>,
    pub surfaces: Arc<SurfaceRuns>,
    pub objects: ObjectView,
    pub fog: Halo1ViewFog,
}

#[derive(Default)]
pub struct Halo1ViewState {
    pub objects: ObjectView,
    pub surfaces: Option<Arc<SurfaceRuns>>,
    pub light: CeLightViewState,
    pub(crate) reflected_visibility: Option<Arc<blam_sim::visibility::visibility_portal_traversal_halo1::CeVisibility>>,
}

// ---------------------------------------------------------------------------
// Halo 2

#[derive(Default)]
pub struct Halo2View {
    pub objects: ObjectView,
    pub sky: Option<u16>,
    pub outside: Option<H2Outside>,
    pub fog: Arc<H2FogView>,
    pub planar: PlanarFogSplit,
    pub patchy: H2PatchyView,
    /// Bump environment registers left by the ocean grid for later draws.
    pub carried_bumpenv: Option<[[f32; 4]; 3]>,
    /// c21 to c25 from the active BSP's first water definition, which a
    /// section of a `water` shader reads (MCC Sapien `0x812340`).
    pub water_vertex_rows: Option<[[f32; 4]; 5]>,
    /// Pixel c0 to c2 from the same definition, which every section draw of
    /// a `water` shader writes over its pass's own (MCC Sapien `0x812340`,
    /// called at `0xAA8234`), whether or not the grid is drawn.
    pub water_pixel_rows: Option<[[f32; 4]; 3]>,
    pub weather: H2WeatherView,
    pub lights: H2LightsView,
    pub shadows: H2ShadowsView,
    pub flares: H2FlaresView,
    pub bloom: H2Bloom,
    pub screen: ScreenEffectView,
    /// Light of the objects in view that carry their own radiance transfer, by
    /// instance slot, ascending.
    pub prt: Arc<[H2PrtRow]>,
}

/// Light of one object with radiance transfer.
///
/// In a level it comes from the lightmap's probes at the object's place, and
/// both lights are the same `Arc`. A lone object is lit by the studio's light,
/// and the pass that lies in its own shadow gets the key light alone.
///
/// Kept in the view state. A row is made again when its object moved, when the
/// studio light turned, and in every frame of a lightmap whose probes cycle
/// with the clock; there the bump direction is (0, 0, 0).
#[derive(Debug, Clone)]
pub struct H2PrtRow {
    pub slot: u32,
    pub lit: Arc<H2PrtLighting>,
    pub shadowed: Arc<H2PrtLighting>,
}

#[derive(Default)]
pub struct Halo2ViewState {
    pub objects: ObjectView,
    pub prt: Arc<[H2PrtRow]>,
    pub light: H2LightViewState,
}

// ---------------------------------------------------------------------------
// Halo 3, ODST

#[derive(Default)]
pub struct Halo3View {
    pub objects: ObjectView,
    pub sky: Option<u16>,
    pub default_light: DefaultLight,
    pub sun: SunLight,
    pub camera_effects: CameraFxValues,
    /// The fog at the camera.
    pub fog: AtmosphereConstants,
    /// The fog of each setting of the level's atmosphere, for materials that
    /// name one of their own.
    pub custom_fog: Arc<[AtmosphereConstants]>,
    pub patchy: PatchyFogView,
    pub lights: Halo3LightsView,
    pub shadows: Halo3ShadowsView,
    pub flares: FlaresView,
    pub weather: Gen3WeatherView,
    pub water: crate::render::render_water::WaterView,
    pub screen: ScreenEffectView,
    pub wind: WindView,
    pub visr: Option<VisrView>,
    pub(crate) scope_screen: Option<ScopePicture>,
    /// The camera cluster's stored PVS row, which decides the effect parts that
    /// stand in a cluster instead of the portals
    /// (`effect_feed::effect_pvs_row`).
    /// Empty outside the map; `None` without a level or a stored PVS, and the
    /// walk then decides.
    pub effect_pvs: Option<Arc<[ClusterReference]>>,
}

#[derive(Default)]
pub struct Halo3ViewState {
    pub objects: ObjectView,
    pub wind: WindClock,
    pub light: Halo3LightViewState,
    pub(crate) visr_ping: crate::render::vision_mode_odst::Ping,
    pub(super) game_time: f64,
    pub(super) scope_request: ScopeRequest,
}

/// Whether a scope target needs initialization before the opaque passes.
pub(crate) struct ScopePicture {
    pub(super) opaque_reader: bool,
}

/// ODST's current request and the one collected for the following picture.
#[derive(Default)]
pub(super) struct ScopeRequest {
    frame: Option<u64>,
    active: bool,
    pending: bool,
}

impl ScopeRequest {
    pub(super) fn collect(&mut self, frame: u64, requested: bool) -> bool {
        if self.frame != Some(frame) {
            self.active = self.pending;
            self.frame = Some(frame);
        }
        self.pending = requested;
        self.active
    }
}

// ---------------------------------------------------------------------------
// Reach

#[derive(Default)]
pub struct ReachView {
    pub objects: ObjectView,
    pub imposters: ImposterView,
    pub instance_order: Option<Arc<ReachInstanceOrder>>,
    pub sky: Option<u16>,
    pub camera_effects: CameraFxValues,
    pub fog: ReachFogView,
    pub gel: Option<Arc<ReachGel>>,
    pub patchy: PatchyFogView,
    pub lights: ReachLightsView,
    pub shadows: ReachShadowsView,
    pub flares: FlaresView,
    pub weather: ReachWeatherView,
    pub water: crate::render::render_water::WaterView,
    pub wetness: Wetness,
    pub screen: ScreenEffectView,
    pub wind: WindView,
    /// The camera cluster's stored PVS row, which decides the effect parts that
    /// stand in a cluster instead of the portals
    /// (`effect_feed::effect_pvs_row`).
    /// Empty outside the map; `None` without a level or a stored PVS, and the
    /// walk then decides.
    pub effect_pvs: Option<Arc<[ClusterReference]>>,
}

#[derive(Default)]
pub struct ReachViewState {
    pub objects: ObjectView,
    /// What `GameFrame::visible` chose, for `GameFrame::view`.
    pub imposters: ImposterView,
    pub wind: WindClock,
    pub light: ReachLightViewState,
}

// ---------------------------------------------------------------------------
// Halo 4, Halo 2 Anniversary

#[derive(Default)]
pub struct Halo4View {
    pub objects: ObjectView,
    pub imposters: ImposterView,
    pub sky: Option<u16>,
    pub camera_effects: CameraFxValues,
    pub fog: H4FogView,
    pub patchy: PatchyFogView,
    pub volume_fog: H4VolumeFogView,
    pub lights: H4LightsView,
    pub shadows: H4ShadowsView,
    pub flares: FlaresView,
    pub grading: GradingView,
    pub shafts: Option<LightShaftView>,
    pub underwater: Option<UnderwaterView>,
    pub screen: ScreenEffectView,
    pub wind: WindView,
    /// The camera cluster's stored PVS row, which decides the effect parts that
    /// stand in a cluster instead of the portals
    /// (`effect_feed::effect_pvs_row`).
    /// Empty outside the map; `None` without a level or a stored PVS, and the
    /// walk then decides.
    pub effect_pvs: Option<Arc<[ClusterReference]>>,
}

#[derive(Default)]
pub struct Halo4ViewState {
    pub objects: ObjectView,
    /// Game time of the last view, for camera and grading transitions.
    pub game_time: f64,
    /// What `GameFrame::visible` chose, for `GameFrame::view`.
    pub imposters: ImposterView,
    pub wind: WindClock,
    pub light: H4LightViewState,
}

// ---------------------------------------------------------------------------
// More than one game

/// What lights parts without a lightmap: the probe of the visible sky.
#[derive(Debug, Clone)]
pub struct DefaultLight(pub ProbeLighting);

impl Default for DefaultLight {
    /// The engine's own, for a level without a sky.
    fn default() -> Self {
        Self(ProbeLighting::engine_default())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SunLight {
    pub intensity: [f32; 3],
    pub toward: [f32; 3],
}

/// Wind of the camera's BSP: decorators, trees, antennas, cloth.
#[derive(Debug, Clone, Default)]
pub struct WindView {
    pub constants: [[f32; 4]; 2],
    pub texture: Option<MaterialTexture>,
}

// ---------------------------------------------------------------------------
// The five games

pub struct Halo1Game;
pub struct Halo2Game;
/// ODST too.
pub struct Halo3Game;
pub struct ReachGame;
/// Halo 2 Anniversary too.
pub struct Halo4Game;

impl FrameGame for Halo1Game {
    type Slot = Halo1Slot;
    type View = Halo1View;
    type ViewState = Halo1ViewState;
}

impl FrameGame for Halo2Game {
    type Slot = Halo2Slot;
    type View = Halo2View;
    type ViewState = Halo2ViewState;
}

impl FrameGame for Halo3Game {
    type Slot = Halo3Slot;
    type View = Halo3View;
    type ViewState = Halo3ViewState;
}

impl FrameGame for ReachGame {
    type Slot = ReachSlot;
    type View = ReachView;
    type ViewState = ReachViewState;
}

impl FrameGame for Halo4Game {
    type Slot = Halo4Slot;
    type View = Halo4View;
    type ViewState = Halo4ViewState;
}

impl FeatureGame for Halo1Game {
    const TRANSPARENTS: Halo1Slot = Halo1Slot::Transparents;

    fn view_of(view: &GameView) -> Option<&Halo1View> {
        view.halo1()
    }
    fn flares(view: &Halo1View) -> &FlaresView {
        &view.flares.flares
    }
    fn flares_mut(view: &mut Halo1View) -> &mut FlaresView {
        &mut view.flares.flares
    }
    fn screen(view: &Halo1View) -> &ScreenEffectView {
        &view.screen
    }
    fn screen_mut(view: &mut Halo1View) -> &mut ScreenEffectView {
        &mut view.screen
    }
    fn patchy(_: &Halo1View) -> Option<&PatchyFogView> {
        None
    }
    fn camera_effects(_: &Halo1View) -> Option<&CameraFxValues> {
        None
    }
    fn effect_terms(cx: &FrameContext<'_>) -> EffectViewTerms {
        terms::<Self>(cx, |_, _| ParticleFog::None)
    }
}

impl FeatureGame for Halo2Game {
    const TRANSPARENTS: Halo2Slot = Halo2Slot::Transparents;

    fn view_of(view: &GameView) -> Option<&Halo2View> {
        view.halo2()
    }
    fn flares(view: &Halo2View) -> &FlaresView {
        &view.flares.flares
    }
    fn flares_mut(view: &mut Halo2View) -> &mut FlaresView {
        &mut view.flares.flares
    }
    fn screen(view: &Halo2View) -> &ScreenEffectView {
        &view.screen
    }
    fn screen_mut(view: &mut Halo2View) -> &mut ScreenEffectView {
        &mut view.screen
    }
    fn patchy(_: &Halo2View) -> Option<&PatchyFogView> {
        None
    }
    fn camera_effects(_: &Halo2View) -> Option<&CameraFxValues> {
        None
    }
    fn effect_terms(cx: &FrameContext<'_>) -> EffectViewTerms {
        terms::<Self>(cx, |view, _| ParticleFog::Halo2(view.fog.atmosphere))
    }
}

impl FeatureGame for Halo3Game {
    const TRANSPARENTS: Halo3Slot = Halo3Slot::Transparents;

    fn view_of(view: &GameView) -> Option<&Halo3View> {
        view.halo3()
    }
    fn flares(view: &Halo3View) -> &FlaresView {
        &view.flares
    }
    fn flares_mut(view: &mut Halo3View) -> &mut FlaresView {
        &mut view.flares
    }
    fn screen(view: &Halo3View) -> &ScreenEffectView {
        &view.screen
    }
    fn screen_mut(view: &mut Halo3View) -> &mut ScreenEffectView {
        &mut view.screen
    }
    fn patchy(view: &Halo3View) -> Option<&PatchyFogView> {
        Some(&view.patchy)
    }
    fn camera_effects(view: &Halo3View) -> Option<&CameraFxValues> {
        Some(&view.camera_effects)
    }
    fn effect_terms(cx: &FrameContext<'_>) -> EffectViewTerms {
        terms::<Self>(cx, |view, _| ParticleFog::Halo3(view.fog))
    }
}

impl FeatureGame for ReachGame {
    const TRANSPARENTS: ReachSlot = ReachSlot::Transparents;

    fn view_of(view: &GameView) -> Option<&ReachView> {
        view.reach()
    }
    fn flares(view: &ReachView) -> &FlaresView {
        &view.flares
    }
    fn flares_mut(view: &mut ReachView) -> &mut FlaresView {
        &mut view.flares
    }
    fn screen(view: &ReachView) -> &ScreenEffectView {
        &view.screen
    }
    fn screen_mut(view: &mut ReachView) -> &mut ScreenEffectView {
        &mut view.screen
    }
    fn patchy(view: &ReachView) -> Option<&PatchyFogView> {
        Some(&view.patchy)
    }
    fn camera_effects(view: &ReachView) -> Option<&CameraFxValues> {
        Some(&view.camera_effects)
    }
    fn effect_terms(cx: &FrameContext<'_>) -> EffectViewTerms {
        terms::<Self>(cx, reach_particle_fog)
    }
}

impl FeatureGame for Halo4Game {
    const TRANSPARENTS: Halo4Slot = Halo4Slot::Transparents;

    fn view_of(view: &GameView) -> Option<&Halo4View> {
        view.halo4()
    }
    fn flares(view: &Halo4View) -> &FlaresView {
        &view.flares
    }
    fn flares_mut(view: &mut Halo4View) -> &mut FlaresView {
        &mut view.flares
    }
    fn screen(view: &Halo4View) -> &ScreenEffectView {
        &view.screen
    }
    fn screen_mut(view: &mut Halo4View) -> &mut ScreenEffectView {
        &mut view.screen
    }
    fn patchy(view: &Halo4View) -> Option<&PatchyFogView> {
        Some(&view.patchy)
    }
    fn camera_effects(view: &Halo4View) -> Option<&CameraFxValues> {
        Some(&view.camera_effects)
    }
    fn effect_terms(cx: &FrameContext<'_>) -> EffectViewTerms {
        terms::<Self>(cx, |view, _| view.fog.functions.clone().map_or(ParticleFog::None, ParticleFog::Halo4))
    }
}

/// `fog` is given the exposure too: Reach's particles read their fog under it.
fn terms<G: FeatureGame>(cx: &FrameContext<'_>, fog: impl FnOnce(&G::View, ExposureStops) -> ParticleFog) -> EffectViewTerms {
    let scale = cx.input.view.observer_scale;
    let Some(view) = G::view_of(cx.game) else {
        return EffectViewTerms { scale, ..EffectViewTerms::default() };
    };
    // Halo CE and Halo 2 have no camera effects, and no exposure with them:
    // the stops stay 0 whatever a screen effect asks.
    let exposure = G::camera_effects(view).map_or_else(ExposureStops::default, |fx| ExposureStops {
        stops: cx.exposure.stops + G::screen(view).sample.settings.stops(),
        illum: SelfIllum { preferred: fx.self_illum_preferred, scale: fx.self_illum_scale },
    });
    // Halo 3, ODST and Reach turn their default probe with the studio light;
    // the default lighting of the others stands still (`studio_light`).
    let turns = matches!(cx.world.assets.game, Some(GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach));
    let toward = cx.input.studio.as_deref().filter(|_| turns).and_then(|studio| studio_light_direction(studio, &cx.input.view));
    EffectViewTerms { exposure, fog: fog(view, exposure), scale, studio_lighting: studio_particle_lighting(toward) }
}

/// The table and the fog light a particle's vertex shader reads, under
/// `v_exposure.x`, an eighth of the exposure.
fn reach_particle_fog(view: &ReachView, exposure: ExposureStops) -> ParticleFog {
    let fog = &view.fog.fog;
    if !fog.screen.as_ref().is_some_and(|table| table.fog_type != 0) {
        return ParticleFog::None;
    }
    let [scale, offset, height, blend, direction, color, falloff] = fog.constants;
    ParticleFog::Reach(ReachParticleFog {
        lut: [scale, offset, height, blend],
        light: [direction, color, falloff],
        exposure: exposure.stops.exp2() / 8.0,
    })
}
