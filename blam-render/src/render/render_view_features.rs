//! What a game's lights, shadows, flares, fog, weather and picture end keep in
//! the values of one view (`GameView`) and in its state (`GameViewState`).
//!
//! Data only. One feature fills a field, in feature order, while the view is
//! made; from then on everyone may read it and nobody changes it. What has to
//! last from frame to frame stands in the `*LightViewState` types: they belong
//! to one view, so two views of a level never disturb each other.

use std::sync::Arc;

use blam_sim::effects::effect_world::PartKey;
use blam_sim::effects::screen_effect::ScreenSample;
use blam_sim::objects::lights::LightSource;
use blam_sim::render::camera_fx_settings::{CameraFxEase, CameraFxValues, ExposureStops, SelfIllum};
use blam_sim::render::rasterizer_performance_throttles::BudgetState;
use blam_sim::render::render_fog_halo1::FogEase;
use blam_sim::render::render_fog_screen_halo1::{FogScreenFrame, FogScreenState};
use blam_sim::render::render_light_suppression_halo2::Halo2SuppressionTracker;
use blam_sim::render::render_lightmap_shadows_halo4::SunCascades;
use blam_sim::render::render_lights::{LightFades, SimpleLightRows};
use blam_sim::render::render_patchy_fog_halo2::PatchyFogLayers;
use blam_sim::scenario::scenario_fog_halo2::Halo2RenderFog;
use blam_sim::scenario::scenario_level_assembly::LevelAssembly;
use blam_sim::scenario::scenario_level_assembly_odst::VisrConstants;
use blam_sim::sky_atm::atmosphere::FogView;
use blam_sim::sky_atm::atmosphere_fog_halo4::FogTables;
use blam_sim::sky_atm::patchy_fog::{PatchyConstants, PatchyFogState};
use blam_sim::structures::structure_bsp_constants::ClusterReference;

use crate::effects::effect_feed::EffectViewTerms;
use crate::effects::weather::{ShelterMap, WeatherDraw, WeatherState};
use crate::rasterizer::rasterizer_occlusion_queries::FlareWatch;
use crate::render::render_flares::FlareDraw;
use crate::render::render_game_frame::{FrameContext, FrameGame};
use crate::render::render_light_patterns::RerenderLight;
use crate::render::render_lights_screen::{ClassicLights, InlineLights, ScreenLight};
use crate::render::render_mesh::MeshId;
use crate::render::render_quad_batches::QuadList;
use crate::render::render_shadow_pass::{ShadowDraw, ShadowKeys};
use crate::render::render_sort::SortKey;
use crate::render::render_sun_glow::SunGlowView;
use crate::render::screen_motion_blur::MotionBlur;
use crate::render::screen_picture_end::GradingTable;
use crate::render::views::game_views::{Halo3Game, Halo4Game, ReachGame};
use crate::render::views::render_view_frame::{GameView, ViewFrame};
use crate::render_methods::engine_rows::ViewExposures;

// ---------------------------------------------------------------------------
// Halo CE

/// The lights that reach each cluster, object and first-person model.
#[derive(Default)]
pub struct CeLightsView {
    pub lights: Arc<ClassicLights>,
}

#[derive(Default)]
pub struct CeShadowsView {
    pub draws: Vec<ShadowDraw>,
}

#[derive(Default)]
pub struct CeFlaresView {
    pub flares: FlaresView,
    pub sun: Option<SunGlowView>,
}

#[derive(Default)]
pub struct CeWeatherView {
    pub feeds: Vec<WeatherDraw>,
    pub fog_screen: Option<FogScreenFrame>,
}

#[derive(Default)]
pub struct CeLightViewState {
    pub fog: FogEase,
    pub fog_screen: FogScreenState,
    pub weather: WeatherState,
    pub shadows: ShadowKeys,
}

// ---------------------------------------------------------------------------
// Halo 2

#[derive(Default)]
pub struct H2LightsView {
    pub rerender: Arc<[RerenderLight]>,
    /// By light: 0..=1, what the suppression leaves of it.
    pub levels: Arc<[f32]>,
}

#[derive(Default)]
pub struct H2ShadowsView {
    pub draws: Vec<ShadowDraw>,
}

#[derive(Default)]
pub struct H2FlaresView {
    pub flares: FlaresView,
    pub sun: Option<SunGlowView>,
}

#[derive(Default)]
pub struct H2WeatherView {
    pub halo2: crate::render::render_weather_halo2::Halo2WeatherFrame,
    pub feeds: Vec<WeatherDraw>,
    pub wind: [f32; 3],
}

/// The fog pass over the whole picture. It runs while the view's fog is
/// atmospheric, or a planar fog folded into it (`Halo2RenderFog::screen_fog`);
/// its near and far planes are the view's (0.06, 1,024).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct H2ScreenFog {
    pub color: [f32; 3],
    pub density: f32,
    pub distance: [f32; 2],
    pub secondary_color: [f32; 3],
    pub secondary_density: f32,
    pub secondary_distance: [f32; 2],
    /// Premultiplied.
    pub sky_color: [f32; 3],
    pub sky_alpha: f32,
}

/// The fog of the camera's cluster after the clear distances, as rows for
/// materials and particles.
#[derive(Default)]
pub struct H2FogView {
    pub atmosphere: [[f32; 4]; 4],
    pub layer: [[f32; 4]; 4],
    pub z_far: f32,
    pub sky_alpha: f32,
    /// Fog modes 4 and 5.
    pub screen: Option<H2ScreenFog>,
    /// The whole record: the 21 `FOG` externs of the game's passes are worked
    /// out from it.
    pub render: Option<Arc<Halo2RenderFog>>,
    /// Which clusters lie in which planar fog.
    pub assembly: Option<Arc<LevelAssembly>>,
}

impl H2FogView {
    /// Whether `cluster` owns the sky that the camera's cluster sees (Sapien
    /// `0x81D870`).
    pub fn owns_visible_sky(&self, cluster: Option<ClusterReference>, camera: Option<ClusterReference>) -> bool {
        let level = self.assembly.as_ref().and_then(|assembly| assembly.halo2());
        level.zip(cluster).is_some_and(|(level, cluster)| level.fog.owns_visible_sky(cluster, camera))
    }

    /// Whether `cluster` lies in the planar fog of the view (Sapien
    /// `0x5D5420`). What stands in no cluster does not.
    pub fn in_planar_fog(&self, cluster: Option<ClusterReference>) -> bool {
        let planar = self.render.as_ref().and_then(|fog| fog.planar.planar);
        let level = self.assembly.as_ref().and_then(|assembly| assembly.halo2());
        level.zip(planar).zip(cluster).is_some_and(|((level, planar), at)| level.fog.in_planar_fog(at.bsp, at.cluster, planar))
    }
}

/// Whether transparents and planar fog of a view are drawn apart, and which
/// side of the plane the camera is on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PlanarFogSplit {
    #[default]
    Together,
    CameraAbove,
    CameraBelow,
}

#[derive(Default)]
pub struct H2PatchyView {
    pub layers: Option<Arc<PatchyFogLayers>>,
    /// Drawn early, before the planar fog: the camera is below its plane.
    pub below_plane: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct H2Bloom {
    pub threshold: f32,
    pub intensity: [f32; 2],
    pub tint: [f32; 3],
    pub passes: u8,
    /// The gamma of the frame's gamma pass: the fog's `gamma power`, by its
    /// override's amount.
    pub gamma: f32,
}

#[derive(Default)]
pub struct H2LightViewState {
    pub suppression: Halo2SuppressionTracker,
    pub shadows: ShadowKeys,
    pub shadow_fades: Vec<f32>,
    pub weather: WeatherState,
    /// Halo 2's own four layers, not the eight sheets of the later games that
    /// `PatchyFogState` names in this file.
    pub patchy: blam_sim::render::render_patchy_fog_halo2::PatchyFogState,
}

// ---------------------------------------------------------------------------
// Halo 3, ODST

/// A light by what it is, whatever list it stands in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollectedLight {
    Level(LightSource),
    Running(PartKey),
}

/// The lights a view of Halo 3 or ODST collected. Both the lights it draws and
/// the flares it submits come from this one list (Halo 3 Sapien `0x140840B70`).
/// The game stops at 50 (`MAXIMUM_RENDERED_LIGHTS`, `0x1407748A0`), which is the
/// size of an array and no rule of a tag; this list takes them all.
#[derive(Debug, Clone)]
pub struct CollectedLights(Arc<[CollectedLight]>);

impl CollectedLights {
    pub fn new(lights: impl IntoIterator<Item = CollectedLight>) -> Self {
        Self(lights.into_iter().collect())
    }

    pub fn has(&self, light: CollectedLight) -> bool {
        self.0.contains(&light)
    }
}

#[derive(Default)]
pub struct Halo3LightsView {
    /// `None`: no layer collected any, so none is left out.
    pub collected: Option<CollectedLights>,
    pub rerender: Arc<[RerenderLight]>,
    /// The view's `simple_lights`, for its row of constants.
    pub simple: SimpleLightRows,
    pub inline: Arc<InlineLights>,
}

#[derive(Default)]
pub struct Halo3ShadowsView {
    pub draws: Vec<ShadowDraw>,
    /// Occlusion spheres of casters whose shadow mode is `blur`: the ground
    /// under them darkens softly, without a map (S 0x140828760).
    pub capsules: Vec<[[f32; 4]; 2]>,
}

#[derive(Default)]
pub struct Gen3WeatherView {
    pub feeds: Vec<WeatherDraw>,
}

#[derive(Default)]
pub struct Halo3LightViewState {
    pub fades: LightFades,
    pub shadow_budget: BudgetState,
    pub shadows: ShadowKeys,
    pub camera_fx: CameraFxEase,
    pub patchy: PatchyFogState,
    pub weather: WeatherState,
}

// ---------------------------------------------------------------------------
// Reach

#[derive(Default)]
pub struct ReachLightsView {
    pub simple: SimpleLightRows,
    pub screen: Vec<ScreenLight>,
    pub rerender: Arc<[RerenderLight]>,
    pub inline: Arc<InlineLights>,
}

#[derive(Default)]
pub struct ReachShadowsView {
    pub draws: Vec<ShadowDraw>,
}

/// The fog at the camera, and which entry of the strip pass runs.
#[derive(Default)]
pub struct ReachFogView {
    pub fog: FogView,
    pub with_lights: bool,
    pub planar: Option<u16>,
}

#[derive(Default)]
pub struct ReachWeatherView {
    pub rain: Option<WeatherDraw>,
    pub shelter: Option<ShelterMap>,
}

#[derive(Default)]
pub struct ReachLightViewState {
    pub shadow_budget: BudgetState,
    pub shadows: ShadowKeys,
    pub camera_fx: CameraFxEase,
    pub patchy: PatchyFogState,
    pub rain: WeatherState,
}

// ---------------------------------------------------------------------------
// Halo 4, H2A

#[derive(Default)]
pub struct H4LightsView {
    pub screen: Vec<ScreenLight>,
    /// Light, fade, and whether it subtracts.
    pub forward: Vec<(u32, f32, bool)>,
    pub shadows: Vec<ShadowDraw>,
    /// Cone, fade.
    pub cones: Vec<(u32, f32)>,
}

#[derive(Default)]
pub struct H4ShadowsView {
    pub objects: Vec<ShadowDraw>,
    pub sun: Option<SunCascades>,
    /// Shadows of objects on themselves.
    pub own: Vec<ShadowDraw>,
}

#[derive(Default)]
pub struct H4FogView {
    pub fog: FogView,
    pub functions: Option<Arc<FogTables>>,
    /// Patchy fog, volume fog and shafts from the same atmosphere weights.
    pub extras: blam_sim::sky_atm::patchy_fog_halo4::Halo4FogExtrasBlend,
}

#[derive(Default)]
pub struct H4VolumeFogView {
    /// Volume, scissor.
    pub parts: Vec<(u32, [u32; 4])>,
    pub camera_inside: bool,
}

#[derive(Default)]
pub struct GradingView {
    /// Table, weight.
    pub tables: Vec<(Arc<GradingTable>, f32)>,
    pub filmic: [f32; 5],
    /// A warm frame's only: every volume the level can grade with, so that the
    /// passes another cluster's camera grades with are ready.
    pub warm: Vec<Arc<GradingTable>>,
}

pub struct LightShaftView {
    pub sun: [f32; 2],
    pub constants: [[f32; 4]; 6],
}

/// Halo 3 and later: the water volume the camera is in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnderwaterView {
    pub volume: u32,
    pub murkiness: f32,
    pub color: [f32; 3],
    pub depth: f32,
}

#[derive(Default)]
pub struct H4LightViewState {
    pub shadow_budget: BudgetState,
    pub light_budget: BudgetState,
    pub forward_budget: BudgetState,
    pub shadows: ShadowKeys,
    pub camera_fx: CameraFxEase,
    pub patchy: PatchyFogState,
}

// ---------------------------------------------------------------------------
// More than one game

#[derive(Default)]
pub struct FlaresView {
    pub draws: Vec<FlareDraw>,
    pub quads: Arc<QuadList>,
    /// Halo 2: the patches whose shares the CPU asks back, its suns'.
    pub(crate) watches: Vec<FlareWatch>,
}

/// Halo 3 and later. `sort`: its place among the transparents, `None` while no
/// fog is drawn.
#[derive(Default)]
pub struct PatchyFogView {
    pub constants: Option<PatchyConstants>,
    pub sort: Option<SortKey>,
    /// Halo 3, ODST: the fog's mesh and its vertices in this view.
    pub quad: Option<(MeshId, Arc<[u8]>)>,
}

#[derive(Default)]
pub struct ScreenEffectView {
    pub sample: ScreenSample,
    pub fxaa: bool,
    pub motion_blur: Option<MotionBlur>,
    pub noise: Option<NoiseFrame>,
}

/// Film grain of Reach, Halo 4 and H2A.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoiseFrame {
    /// Counts drawn frames.
    pub number: u32,
    pub params: [f32; 4],
    pub offset: [f32; 2],
}

/// ODST's vision mode.
#[derive(Clone, PartialEq)]
pub struct VisrView {
    pub constants: VisrConstants,
    pub previous_phase: f32,
}

/// Lets a feature that serves several games reach the parts it needs without
/// knowing the game.
pub trait FeatureGame: FrameGame {
    /// Place of the transparents, where features that sort with them add
    /// their stages.
    const TRANSPARENTS: Self::Slot;

    /// `None`: a frame of another game. The feature then adds no stage.
    fn view_of(view: &GameView) -> Option<&Self::View>;
    fn flares(view: &Self::View) -> &FlaresView;
    fn flares_mut(view: &mut Self::View) -> &mut FlaresView;
    fn screen(view: &Self::View) -> &ScreenEffectView;
    fn screen_mut(view: &mut Self::View) -> &mut ScreenEffectView;
    /// `None`: the game has no patchy fog of this kind (Halo CE, Halo 2).
    fn patchy(view: &Self::View) -> Option<&PatchyFogView>;
    /// `None`: the game has no camera effects (Halo CE, Halo 2).
    fn camera_effects(view: &Self::View) -> Option<&CameraFxValues>;
    /// Exposure, fog and scale of particles and trails.
    fn effect_terms(cx: &FrameContext<'_>) -> EffectViewTerms;
}

// ---------------------------------------------------------------------------
// Exposure

/// How a game lays exposure out in its constants.
#[derive(Clone, Copy)]
enum ExposureForm {
    /// `g_exposure` = exposure with white point, 128, 1, 1 and `g_alt_exposure` = self
    /// illumination, itself under the exposure, 0, 0. The boost of the screen
    /// effects does not move the self illumination.
    Halo3,
    /// `g_exposure` = exposure / 8, 8, exposure, 1 and `g_alt_exposure` = self
    /// illumination, itself under the exposure / 8, exposure, 0 (X 0x82666F08).
    Reach,
    /// `ps_view_exposure` as Reach; `ps_view_self_illum_exposure` = self
    /// illumination, itself under the exposure / 8 and whole, 1
    /// (T 0x140858AD0, H2A S 0x140BFE430).
    Halo4,
}

/// `tone_curve_white_point / 1.4938016` with the white point at 1. Halo 3,
/// ODST, Halo 4 and H2A carry it in every exposure, Reach does not.
const WHITE_POINT: f32 = 1.0 / 1.493_801_6;

/// `2^7` (MCC `halo3.dll` 0x1808AC5C0) and `2^3` (Reach, Halo 4 X 0x86E3C54C):
/// how far down the target of dark light holds its values
/// (`g_HDR_target_stops`).
const HALO3_DARK: f32 = 128.0;

/// Exposure and self illumination of a view as shaders read them. Every layer
/// takes this one value, water and decals too: the game steps the exposure
/// first, adds the stops of the screen effects (boost less deboost), and all
/// draws of the frame read the result (Halo 3 S 0x1407EDE80, Reach
/// S 0x140B31C50 and 0x140B75DA0).
///
/// Halo CE and Halo 2 have no exposure: ones, which change nothing.
pub fn view_exposures(frame: &ViewFrame) -> ViewExposures {
    let stops = frame.exposure.stops;
    match &frame.game {
        GameView::Halo1(_) | GameView::Halo2(_) => ViewExposures { exposure: [1.0; 4], alt_exposure: [1.0; 4] },
        GameView::Halo3(view) => exposures_of::<Halo3Game>(stops, view, ExposureForm::Halo3),
        GameView::Reach(view) => exposures_of::<ReachGame>(stops, view, ExposureForm::Reach),
        GameView::Halo4(view) => exposures_of::<Halo4Game>(stops, view, ExposureForm::Halo4),
    }
}

fn exposures_of<G: FeatureGame>(stops: f32, view: &G::View, form: ExposureForm) -> ViewExposures {
    let illum = G::camera_effects(view)
        .map_or_else(SelfIllum::default, |fx| SelfIllum { preferred: fx.self_illum_preferred, scale: fx.self_illum_scale });
    exposure_rows(stops, G::screen(view).sample.settings.stops(), illum, form)
}

/// `stops`: the meter's or the tag's; `boost`: the screen effects'.
fn exposure_rows(stops: f32, boost: f32, illum: SelfIllum, form: ExposureForm) -> ViewExposures {
    let boosted = ExposureStops { stops: stops + boost, illum };
    match form {
        ExposureForm::Halo3 => {
            let exposure = boosted.stops.exp2() * WHITE_POINT;
            let [illum, ..] = ExposureStops { stops, illum }.alt_exposure();
            ViewExposures { exposure: [exposure, HALO3_DARK, 1.0, 1.0], alt_exposure: [illum, illum * exposure, 0.0, 0.0] }
        }
        ExposureForm::Reach => ViewExposures { exposure: boosted.exposure(), alt_exposure: boosted.alt_exposure() },
        ExposureForm::Halo4 => {
            let [dark_exposure, dark_range, exposure, _] = boosted.exposure();
            let [illum, ..] = boosted.alt_exposure();
            let exposure = exposure * WHITE_POINT;
            let dark_exposure = dark_exposure * WHITE_POINT;
            ViewExposures {
                exposure: [dark_exposure, dark_range, exposure, 1.0],
                alt_exposure: [illum, illum * dark_exposure, illum * exposure, 1.0],
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: [f32; 4], b: [f32; 4]) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5)
    }

    /// The three layouts, at one stop from the meter and one from a screen
    /// effect. Halo 3's self illumination leaves the screen effect out.
    #[test]
    fn each_game_lays_its_exposure_out_its_own_way() {
        let illum = SelfIllum { preferred: 0.0, scale: 0.0 };
        let white = 1.0 / 1.493_801_6;
        let halo3 = exposure_rows(1.0, 1.0, illum, ExposureForm::Halo3);
        assert!(near(halo3.exposure, [4.0 * white, 128.0, 1.0, 1.0]));
        assert!(near(halo3.alt_exposure, [0.5, 2.0 * white, 0.0, 0.0]));
        let reach = exposure_rows(1.0, 1.0, illum, ExposureForm::Reach);
        assert!(near(reach.exposure, [0.5, 8.0, 4.0, 1.0]));
        assert!(near(reach.alt_exposure, [0.25, 0.125, 4.0, 0.0]));
        let halo4 = exposure_rows(1.0, 1.0, illum, ExposureForm::Halo4);
        assert!(near(halo4.exposure, [0.5 * white, 8.0, 4.0 * white, 1.0]));
        assert!(near(halo4.alt_exposure, [0.25, 0.125 * white, white, 1.0]));
    }

    #[test]
    fn reach_uses_the_views_self_illumination_and_net_screen_boost() {
        let mut view = crate::render::views::game_views::ReachView::default();
        view.camera_effects.self_illum_preferred = 1.0;
        view.camera_effects.self_illum_scale = 0.5;
        view.screen.sample.settings.exposure_boost = 2.0;
        view.screen.sample.settings.exposure_deboost = 1.0;

        let rows = exposures_of::<ReachGame>(2.0, &view, ExposureForm::Reach);
        assert!(near(rows.exposure, [1.0, 8.0, 8.0, 1.0]));
        assert!(near(rows.alt_exposure, [0.5, 0.5, 8.0, 0.0]));
    }

    /// Where the runs of `effect` stand in a stepped world, and the screen
    /// settings a camera there samples; the strongest boost first.
    fn screens_at_runs(shot: &crate::harness::world_shot::WorldShot, effect: &str, view_at: &dyn Fn([f32; 3]) -> blam_sim::render::render_view::View) -> Vec<([f32; 3], blam_sim::effects::screen_effect::Gen3ScreenSettings)> {
        use blam_sim::effects::effects::started::EffectHost;
        let world = &shot.preview.world;
        let mut places: Vec<_> = world.sim.effects.started.iter()
            .filter(|run| run.definition.tag.path.eq_ignore_ascii_case(effect))
            .filter_map(|run| match &run.host {
                EffectHost::World { frame, .. } => Some([frame[9], frame[10], frame[11]]),
                EffectHost::Object(at) => {
                    let t = &world.objects.row(at.object).transform;
                    Some([t[9], t[10], t[11]])
                }
                EffectHost::Flight { .. } => None,
            })
            .map(|at| (at, world.sim.effects.screens.sample(&view_at(at)).settings))
            .collect();
        places.sort_by(|a, b| b.1.exposure_boost.total_cmp(&a.1.exposure_boost));
        places
    }

    /// Descent's gravity lifts (`levels\dlc\descent\fx\gravlift\gravlift`: 3
    /// stops of boost, 0.35 desaturation, 0.75 off the gamma, a blue filter,
    /// within 2 units) boost and tint a view inside one, over the scenario's
    /// global effect (`levels\dlc\descent\sky\descent`: 0.15 stops, 0.28
    /// desaturation) that holds everywhere else; the stronger of each wins.
    /// The exposure takes the boost, Halo 3's self illumination does not.
    #[test]
    fn descent_gravity_lift_boosts_and_tints_the_view_inside_it() {
        use crate::harness::world_shot::WorldShot;
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::game::game_rules::GameRules;
        use blam_sim::structures::cluster_partitions::engine_point;
        use blam_tags::game::GameId;

        let game = GameId::Halo3;
        let Some(mut shot) = WorldShot::level(game, r"levels\dlc\descent\descent", None) else { return };
        shot.advance_to(0.5);
        let rules = GameRules::of(Some(game)).camera;
        let view_at = |at: [f32; 3]| FlyingCamera { position: engine_point(at), ..FlyingCamera::default() }.view(rules, [64, 64]);
        let runs = screens_at_runs(&shot, r"levels\dlc\descent\fx\gravlift\gravlift", &view_at);
        let &(at, inside) = runs.first().expect("descent's gravity lifts run");
        assert!((inside.exposure_boost - 3.0).abs() < 1e-3, "the full boost at the lift's center: {inside:?}");
        assert!((inside.desaturate - 0.35).abs() < 1e-3 && (inside.gamma_reduce - 0.75).abs() < 1e-3, "{inside:?}");
        assert!(inside.color_filter[2] > inside.color_filter[0], "the blue filter: {inside:?}");
        let above = [at[0], at[1], at[2] + 500.0];
        let level = shot.preview.world.sim.effects.screens.sample(&view_at(above)).settings;
        assert!((level.exposure_boost - 0.15).abs() < 1e-4 && (level.desaturate - 0.28).abs() < 1e-4, "the global effect everywhere: {level:?}");

        let frame_of = |shot: &mut WorldShot, at: [f32; 3]| {
            let input = shot.input(view_at(at));
            shot.frame(&input)
        };
        let (lifted, plain) = (frame_of(&mut shot, at), frame_of(&mut shot, above));
        let stops = |frame: &ViewFrame| frame.game.halo3().expect("a Halo 3 frame").screen.sample.settings.stops();
        let (lifted_rows, plain_rows) = (view_exposures(&lifted), view_exposures(&plain));
        let boost = (stops(&lifted) - stops(&plain)).exp2();
        assert!((lifted_rows.exposure[0] / plain_rows.exposure[0] - boost).abs() < 1e-3 * boost, "the exposure takes the boost");
        assert!((lifted_rows.alt_exposure[0] - plain_rows.alt_exposure[0]).abs() <= 1e-6 * plain_rows.alt_exposure[0].abs(), "the self illumination takes no boost");
    }

    /// z05_cliffside's grav lift (`levels\multi\z05_cliffside\fx\energy\
    /// gravlift`, at a `structure_meta` flag) has `gravlift_glow`, whose
    /// `blowout` boosts 3 stops within 3 units, in its event `beam`. The kit
    /// ships that event `disabled for debugging`, which the load drops, so as
    /// shipped the lift boosts nothing. With the event enabled in an unsaved
    /// document over the kit, a view at the lift takes the boost; 10 units
    /// above it nothing shows.
    #[test]
    fn cliffside_grav_lift_boosts_the_view_inside_it() {
        use crate::harness::world_shot::WorldShot;
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::game::game_rules::GameRules;
        use blam_sim::structures::cluster_partitions::engine_point;
        use blam_tags::TagFile;
        use blam_tags::game::GameId;

        const LEVEL: &str = r"levels\multi\z05_cliffside\z05_cliffside";
        const LIFT: &str = r"levels\multi\z05_cliffside\fx\energy\gravlift";
        let game = GameId::Halo4;
        let rules = GameRules::of(Some(game)).camera;
        let view_at = |at: [f32; 3]| FlyingCamera { position: engine_point(at), ..FlyingCamera::default() }.view(rules, [64, 64]);

        // The control: the kit as it is.
        let Some(mut shipped) = WorldShot::level(game, LEVEL, None) else { return };
        shipped.advance_to(0.5);
        let runs = screens_at_runs(&shipped, LIFT, &view_at);
        assert!(!runs.is_empty(), "cliffside's grav lift runs");
        assert!(runs.iter().all(|(_, settings)| settings.exposure_boost == 0.0), "the disabled event boosts nothing: {runs:?}");
        drop(shipped);

        let enabled = |tags: &blam_sim::tag_files::Tags| {
            let mut lift = TagFile::clone(&tags.raw((b"effe", LIFT)).unwrap_or_else(|why| panic!("{LIFT}: {why}")));
            {
                let mut root = lift.root_mut();
                let mut flags = root.field_path_mut("events[0]/flags").expect("the beam event's flags");
                flags.flag_mut("disabled for debugging").expect("the flag").set(false).expect("a flag");
            }
            vec![(tags.key((b"effe", LIFT)).unwrap_or_else(|why| panic!("{LIFT}: {why}")), lift)]
        };
        let Some(mut shot) = WorldShot::level_with(game, LEVEL, None, enabled) else { return };
        shot.advance_to(0.5);
        let runs = screens_at_runs(&shot, LIFT, &view_at);
        let &(at, inside) = runs.first().expect("cliffside's grav lift runs");
        assert!((inside.stops() - 3.0).abs() < 1e-3, "the full boost at the lift: {inside:?}");
        let above = [at[0], at[1], at[2] + 10.0];
        let away = shot.preview.world.sim.effects.screens.sample(&view_at(above)).settings;
        assert!(away.stops().abs() < 1e-6, "10 units above, no boost: {away:?}");

        let frame_of = |shot: &mut WorldShot, at: [f32; 3]| {
            let input = shot.input(view_at(at));
            shot.frame(&input)
        };
        let (lifted, plain) = (frame_of(&mut shot, at), frame_of(&mut shot, above));
        let stops = |frame: &ViewFrame| frame.game.halo4().expect("a Halo 4 frame").screen.sample.settings.stops();
        assert!((stops(&lifted) - 3.0).abs() < 1e-3, "the frame samples the lift");
        let boost = (stops(&lifted) - stops(&plain)).exp2();
        let (lifted_rows, plain_rows) = (view_exposures(&lifted), view_exposures(&plain));
        assert!((lifted_rows.exposure[2] / plain_rows.exposure[2] - boost).abs() < 1e-3 * boost, "the exposure takes the boost");
    }
}
