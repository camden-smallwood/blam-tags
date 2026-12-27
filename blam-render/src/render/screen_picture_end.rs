//! The lit picture's display passes, shared by levels and the object studio.
//!
//! The composite is each game's `final_composite`, explicit shader 18 (Halo 3
//! Sapien `0x1408433D0`, ODST `0x1408CB3C0`, Reach `0x140B51420`; Halo 4's is
//! in `screen_postprocess_halo4`). Its variant with depth of field, 33, needs a
//! switch that no camera of the editor sets (Halo 3 `0x140816900`), and no game
//! asks for `final_composite_zoom`, so neither is drawn here.

use std::sync::{Arc, Mutex, PoisonError};

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::engine_shaders::{
    EngineShaderId, HALO3_BLUR_11_HORIZONTAL, HALO3_BLUR_11_VERTICAL, HALO3_COPY_SURFACE, HALO3_DOWNSAMPLE_4X4_BLOCK, HALO3_FINAL_COMPOSITE,
    HALO4_COPY_SURFACE, HALO4_DOWNSAMPLE_4X4_BLOCK, HALO4_KERNEL_5, REACH_COPY_SURFACE, REACH_DOWNSAMPLE_4X4_BLOCK, REACH_FINAL_COMPOSITE,
    REACH_KERNEL_5_PLAIN,
};
use blam_sim::bitmaps::bitmap_images::{ImageShape, ImageTexels, MadeImage};
use blam_sim::effects::screen_effect::ScreenSample;
use blam_sim::math::random_math::hashed_real;
use blam_sim::render::camera_fx_settings::{CameraFxValues, LightshaftConstants};
use blam_sim::render::color_grading::{ColorGrading, grading_lut};
use blam_sim::render::render_view::View;
use blam_sim::render::screen_postprocess_reach::{reach_composite_gamma, reach_noise_offset, reach_noise_params};
use blam_tags::game::GameId;

use crate::cache::texture_table::TextureTable;
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_render_targets::LDR_FORMAT;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, PassState};
use crate::render::color_grading_halo4::{bindable_tables, fits_device};
use crate::render::render_debug_structure::DebugColor;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::{Halo3Slot, Halo4Slot, ReachSlot};
use crate::render::render_game_frame::{FrameContext, FrameFeature, FrameGame, StageList, ViewContext};
use crate::render::render_layer_filter::Layer;
use crate::render::render_rules::RenderRules;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{
    ClearValues, Content, DrawOverrides, OverrideValue, StageDesc, StageKind, TargetDesc, TargetRef, TargetSet, TargetSize, TextureSlot,
};
use crate::render::render_studio::Backdrop;
use crate::render::studio_camouflage;
use crate::render::render_view_features::{FeatureGame, GradingView, NoiseFrame, ScreenEffectView};
use crate::render::screen_bloom::{BloomChain, BloomCurve, BloomRules, BloomSettings, BloomSource, BloomView};
use crate::render::screen_fxaa::FxaaPass;
use crate::render::screen_motion_blur::{Halo4Suck, MotionBlurPass};
use crate::render::screen_postprocess::{
    COMPOSITE_LIGHT, SRGB_WGSL, ScreenPass, ScreenQuad, ScreenShafts, corner_mesh, frame_input, kit_pass, screen_state, shafts_in, stored_corner_mesh,
};
pub use crate::render::screen_postprocess::ScreenShaders;
use crate::render::screen_postprocess_halo4::H4Composite;
use crate::render::screen_postprocess_reach::noise as reach_noise;
use crate::render::views::game_views::{Halo1Game, Halo2Game, Halo3Game, Halo3View, Halo3ViewState, Halo4Game, Halo4View, Halo4ViewState, ReachGame, ReachView, ReachViewState};
use crate::render::views::render_view_frame::{GameView, ViewInput};
use crate::render_methods::render_method_submit::{EntryName, MaterialTexture};

#[derive(Clone, Default)]
pub enum Grading {
    #[default]
    None,
    Table { table: Arc<GradingTable>, weight: f32 },
}

impl Grading {
    pub(crate) fn table(&self) -> Option<(&Arc<GradingTable>, f32)> {
        match self {
            Self::None => None,
            Self::Table { table, weight } => Some((table, *weight)),
        }
    }
}

#[derive(Debug)]
pub struct GradingTable {
    pub size: [u32; 3],
    pub texture: MaterialTexture,
    pub scale: [f32; 3],
    pub offset: [f32; 3],
}

const BLOOM: TargetRef = TargetRef::Frame(TargetId::BloomSmall);
const BLOOM_SCRATCH: TargetRef = TargetRef::Frame(TargetId::BloomSmallScratch);
/// The lit picture as a screen effect's wider or narrower lens shows it.
const SCALED: TargetRef = TargetRef::Frame(TargetId::ScaledPicture);
const STUDIO_COPY: TargetRef = TargetRef::Frame(TargetId::Composited);
const BLUR: TargetRef = TargetRef::Frame(TargetId::Spare0);
const BLUR_SCRATCH: TargetRef = TargetRef::Frame(TargetId::Spare1);
const LATER_DARK: f32 = 8.0;
pub(crate) const HALF_LENS: f32 = std::f32::consts::PI / 6.0;

/// The same display chain is present even while the Post layer is hidden.
pub struct PictureEnd {
    game: GameId,
    resolve: ScreenPass,
    composite: Option<Composite>,
    h4: Option<LaterPicture>,
    /// Ours: the games change the camera itself for a screen effect's field of
    /// view, and this preview's camera stays its own.
    zoom: Option<ScreenPass>,
    bloom: Option<BloomChain>,
    shafts: Option<ScreenShafts>,
    shaders: Option<ScreenShaders>,
    fxaa: Option<FxaaPass>,
    motion: Option<MotionBlurPass>,
    blur: Option<ScreenBlur>,
    textures: TextureTable,
    /// A content cache shared by the views. A changing camera never rewrites an
    /// existing texture; the texture cache can keep a prior table in flight.
    grading: Mutex<Vec<(ColorGrading, Arc<GradingTable>)>>,
}

/// The kit's composite of Halo 3 and ODST, or Reach.
struct Composite {
    quad: ScreenQuad,
    kind: CompositeKind,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum CompositeKind {
    /// Light, into [`COMPOSITE_LIGHT`].
    Halo3,
    /// The picture as it is shown. `noise`: the size of the noise in texels.
    Reach { noise: Option<[f32; 2]> },
}

struct LaterPicture {
    composite: H4Composite,
    suck: Option<Halo4Suck>,
}

impl LaterPicture {
    fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Self, LoadError> {
        Ok(Self { composite: H4Composite::load(cx, sink)?, suck: Halo4Suck::load(cx, sink)? })
    }
}

/// The screen effects of a view. The picture's end puts them into the view last
/// of all features, so one that needs their stops before asks here.
pub(crate) fn screen_sample(cx: &ViewContext<'_>) -> ScreenSample {
    if !cx.input.layers.shown(Layer::Post) {
        return ScreenSample::default();
    }
    // What a hidden type carries goes with it, its screen effects too.
    let objects = cx.world.objects.objects();
    let shows = |object| crate::render::render_lights_reach::carrier_shown(cx.input, objects, object);
    cx.sim.effects.screens.sample_shown(&cx.input.view, &shows)
}

impl PictureEnd {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Self, LoadError> {
        let game = cx.known_game()?;
        crate::render::render_screen_stages::request_screen_stages(cx.sink, cx.level.is_some());
        let rules = RenderRules::of(Some(game)).picture;
        let textures = cx.materials()?.textures.clone();
        let bloom = BloomRules::of(game).map(|rules| BloomChain::load(cx, sink, rules, BloomSource::Picture)).transpose()?.flatten();
        let fxaa = rules.fxaa.map(|source| FxaaPass::load(cx, sink, source)).transpose()?.flatten();
        // Halo 3 Sapien 0x140843E40 and ODST 0x1408CBF30 consult the
        // selected throttle row before choosing the motion-blur shader.
        let motion = rules.motion_blur
            .filter(|_| !cx.level.is_some_and(|level| level.throttles.set.flags.disable_motion_blur))
            .map(|source| MotionBlurPass::load(cx, sink, source)).transpose()?.flatten();
        let shafts = (game == GameId::Halo3 && !cx.level.is_some_and(|level| level.throttles.set.flags.disable_light_shafts))
            .then(|| ScreenShafts::load(cx, sink)).transpose()?.flatten();
        let shaders = ScreenShaders::load(cx, sink)?;
        let blur = BlurShaders::of(game).map(|shaders| ScreenBlur::load(cx, sink, shaders)).transpose()?.flatten();
        let composite = match game {
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => Composite::load(cx, sink, game)?,
            GameId::HaloCe | GameId::Halo2 | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        };
        let h4 = matches!(game, GameId::Halo4 | GameId::Halo2Amp).then(|| LaterPicture::load(cx, sink)).transpose()?;
        let zoom = BloomRules::of(game).map(|_| ScreenPass::new("picture scale", 1, 1, ZOOM_TEXT));
        if let Some(zoom) = &zoom {
            cx.sink.stage(zoom.stage());
        }
        let resolve = ScreenPass::new("picture resolve", 1, 1, &format!("{SRGB_WGSL}{RESOLVE_TEXT}"));
        cx.sink.stage(resolve.stage());
        if cx.level.is_none() {
            studio_camouflage::passes().into_iter().for_each(|pass| cx.sink.stage(pass.stage()));
        }
        if let Some(shaders) = &shaders {
            shaders.shaders().for_each(|shader| cx.sink.stage(shader));
        }
        Ok(Self { game, resolve, composite, h4, zoom, bloom, shafts, shaders, fxaa, motion, blur, textures, grading: Mutex::default() })
    }

    fn grade(&self, settings: &ColorGrading) -> Grading {
        if self.game == GameId::Halo3Odst {
            return Grading::None;
        }
        // The composite reads a table always, so grading that is off has one too.
        let settings = if settings.enabled { settings } else { &ColorGrading::OFF };
        let mut kept = self.grading.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, table)) = kept.iter().find(|(key, _)| key == settings) {
            return Grading::Table { table: table.clone(), weight: 1.0 };
        }
        // Sapien's samples are at i/16, so multiplying by 15/16 and adding
        // half a texel addresses the centers of the 16-entry lattice.
        let image = Arc::new(MadeImage {
            shape: ImageShape::Volume { depth: 16 },
            width: 16,
            height: 16,
            texels: ImageTexels::Linear,
            levels: vec![grading_lut(settings).into_iter().flat_map(|[r, g, b]| [r, g, b, 255]).collect()],
        });
        let table = Arc::new(GradingTable {
            size: [16; 3],
            texture: self.textures.made(&image, SamplerState::bilinear_clamp()),
            scale: [15.0 / 16.0; 3],
            offset: [0.5 / 16.0; 3],
        });
        if kept.len() == 32 {
            kept.remove(0);
        }
        kept.push((*settings, table.clone()));
        Grading::Table { table, weight: 1.0 }
    }

    /// Whether something tells how bright the picture is. An automatic exposure
    /// waits for its answer.
    fn can_meter(&self, input: &ViewInput) -> bool {
        shows_post(input) && self.bloom.as_ref().is_some_and(BloomChain::meters)
    }

    fn targets_for(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        if cx.input.studio.is_some() && !matches!(self.game, GameId::HaloCe | GameId::Halo2) {
            out.push(TargetDesc::full(TargetId::Composited, LDR_FORMAT));
        }
        if !cx.input.layers.shown(Layer::Post) {
            return;
        }
        if let Some(chain) = &self.bloom {
            chain.targets(cx.caps.size, out);
            if meters(cx) || warms_post(cx) {
                chain.exposure_targets(cx.caps.size, out);
            }
        }
        if let Some(shafts) = &self.shafts {
            shafts.targets(out);
        }
        if let Some(shaders) = &self.shaders {
            shaders.targets(out);
        }
        if let Some(fxaa) = &self.fxaa {
            fxaa.targets(out);
        }
        if let Some(motion) = &self.motion {
            motion.targets(cx.caps.hdr, out);
        }
        if let Some(suck) = self.h4.as_ref().and_then(|picture| picture.suck.as_ref()) {
            suck.targets(cx.caps.hdr, out);
        }
        if self.zoom.is_some() {
            out.push(TargetDesc::full(TargetId::ScaledPicture, cx.caps.hdr));
        }
        if self.composite.as_ref().is_some_and(|composite| composite.kind == CompositeKind::Halo3) {
            out.push(TargetDesc::full(TargetId::BloomFullScratch, wgpu::TextureFormat::Rgba8UnormSrgb));
        }
        if self.blur.is_some() {
            out.extend([TargetId::Spare0, TargetId::Spare1].map(|id| TargetDesc::divided(id, wgpu::TextureFormat::Rgba16Float, 4)));
        }
    }

    fn prepare<G: FeatureGame>(&self, cx: &ViewContext<'_>, view: &mut G::View) {
        if !cx.input.layers.shown(Layer::Post) {
            return;
        }
        let screen = G::screen_mut(view);
        screen.sample = screen_sample(cx);
        screen.fxaa = self.fxaa.is_some();
        screen.motion_blur = self.motion.as_ref().map(MotionBlurPass::blur);
        let noise_map = self.composite.as_ref().is_some_and(|composite| matches!(composite.kind, CompositeKind::Reach { noise: Some(_) }));
        screen.noise = (noise_map || matches!(self.game, GameId::Halo4 | GameId::Halo2Amp)).then(|| {
            let number = cx.grain_frame;
            let [bright, dark] = screen.sample.settings.noise();
            let random = [0, 1].map(|salt| hashed_real(number as f32, salt));
            NoiseFrame { number, params: reach_noise_params(bright, dark), offset: reach_noise_offset(number, random) }
        });
    }

    fn plain<G: FrameGame>(&self, scale: f32, slot: G::Slot, out: &mut StageList<G>) {
        // The scene's shaders have already applied this frame's exposure.
        out.push(slot, self.resolve.draw(StageId::Resolve, &[TargetRef::Hdr], TargetRef::Ldr, &[[scale, 0.0, 0.0, 0.0]]));
    }

    /// Lays the picture of an object alone, made over black, over the backdrop:
    /// solid where it has depth, and by the coverage in the light's alpha
    /// elsewhere. Glows and bloom add to the backdrop. Halo CE and Halo 2 draw
    /// over the backdrop itself.
    fn finish<G: FrameGame>(&self, cx: &FrameContext<'_>, scale: f32, slot: G::Slot, out: &mut StageList<G>) {
        let Some(studio) = cx.input.studio.as_deref() else { return };
        let backdrop = match studio.backdrop {
            Backdrop::Theme(color) => color,
            Backdrop::Clear => [0.0; 3],
        };
        out.push(slot, StageDesc::copy(StageId::FrameCopy, TargetRef::Ldr, STUDIO_COPY));
        out.push(slot, studio_camouflage::backdrop_stage(STUDIO_COPY, backdrop, scale));
    }

    fn bloom<G: FeatureGame>(
        &self, cx: &FrameContext<'_>, view: BloomView<'_>, values: &CameraFxValues, grade: &Grading,
        slot: G::Slot, out: &mut StageList<G>,
    ) -> bool {
        let Some(chain) = &self.bloom else { return false };
        let Some(rules) = BloomRules::of(self.game) else { return false };
        let boost = G::view_of(cx.game).map_or(0.0, |view| G::screen(view).sample.settings.stops());
        let settings = match (cx.input.studio.is_some(), rules.curve) {
            (true, BloomCurve::Reach) => BloomSettings::REACH_OBJECT,
            (true, BloomCurve::Halo4) => BloomSettings::OBJECT_PREVIEW,
            (_, BloomCurve::Halo3) | (false, BloomCurve::Reach | BloomCurve::Halo4) => {
                BloomSettings::of(values, rules.curve, cx.exposure.stops, boost)
            }
        };
        let show = cx.input.studio.as_ref().is_none_or(|studio| studio.switches.bloom);
        let exposure = meters(cx).then_some(values.exposure_sensitivity);
        if show || exposure.is_some() {
            chain.stages_with_exposure(view, &settings, Some(grade), exposure, slot, out);
        }
        show
    }

    /// What the composite reads as the lit picture. A lens of another width than
    /// the view's scales it, and the bloom with it.
    fn scaled<G: FrameGame>(&self, size: [u32; 2], bloomed: bool, scale: f32, slot: G::Slot, out: &mut StageList<G>) -> TargetRef {
        let Some(zoom) = self.zoom.as_ref().filter(|_| scale != 1.0 && scale.is_finite() && scale > 0.0) else { return TargetRef::Hdr };
        let [width, height] = size.map(|side| side as f32);
        out.push(slot, zoom.draw(StageId::Composite, &[TargetRef::Hdr], SCALED, &[[width, height, scale, 0.0]]));
        if let Some(chain) = self.bloom.as_ref().filter(|_| bloomed) {
            let [width, height] = chain.small_size(size).map(|side| side as f32);
            out.push(slot, StageDesc::copy(StageId::FrameCopy, BLOOM, BLOOM_SCRATCH));
            out.push(slot, zoom.draw(StageId::Composite, &[BLOOM_SCRATCH], BLOOM, &[[width, height, scale, 1.0]]));
        }
        SCALED
    }

    fn effects<G: FrameGame>(&self, cx: &FrameContext<'_>, screen: &ScreenEffectView, slot: G::Slot, out: &mut StageList<G>) {
        if let Some(shaders) = &self.shaders {
            let quads = shaders.chosen(&screen.sample.shaders);
            shaders.stages(&cx.input.view, &quads, slot, out);
        }
    }

    fn smooth<G: FrameGame>(&self, cx: &FrameContext<'_>, screen: &ScreenEffectView, slot: G::Slot, out: &mut StageList<G>) {
        if let Some(fxaa) = self.fxaa.as_ref().filter(|_| screen.fxaa) {
            fxaa.stages(&cx.input.view, slot, out);
        }
    }

    fn blur<G: FrameGame>(&self, cx: &FrameContext<'_>, screen: &ScreenEffectView, slot: G::Slot, out: &mut StageList<G>) {
        if let Some((blur, share)) = self.blur.as_ref().zip(screen.sample.settings.blur()) {
            blur.stages(&cx.input.view, cx.caps.size, screen.sample.settings.blur_widths(), share, slot, out);
        }
    }

    /// A warm frame's exposure meter. Auto exposure is the choice of a cluster's
    /// camera fx entry, and the opening camera's may leave it off.
    fn warm_meter<G: FeatureGame>(&self, cx: &FrameContext<'_>, values: &CameraFxValues, grade: &Grading, slot: G::Slot, out: &mut StageList<G>) {
        let (Some(chain), Some(rules)) = (&self.bloom, BloomRules::of(self.game)) else { return };
        if out.has_stage(StageId::Exposure) {
            return;
        }
        let settings = BloomSettings::of(values, rules.curve, cx.exposure.stops, 0.0);
        let view = BloomView { camera: &cx.input.view, size: cx.caps.size, shafts: false, blend: None };
        chain.stages_with_exposure(view, &settings, Some(grade), Some(values.exposure_sensitivity), slot, out);
    }

    /// Halo 4 and Halo 2 Anniversary: the bloom's curve and the composite
    /// follow how many grading volumes the camera blends, none, one or two,
    /// and the curve the size of each too. [`GradingView::warm`] holds every
    /// volume the level can grade with.
    ///
    /// [`GradingView::warm`]: crate::render::render_view_features::GradingView::warm
    fn warm_gradings(&self, cx: &FrameContext<'_>, view: &Halo4View, out: &mut StageList<Halo4Game>) {
        let Some(h4) = &self.h4 else { return };
        let mut sizes = Vec::new();
        let mut blends = vec![Vec::new()];
        for table in view.grading.warm.iter().filter(|table| fits_device(table, cx.caps.max_volume)) {
            if sizes.contains(&table.size) {
                continue;
            }
            sizes.push(table.size);
            blends.push(vec![(Arc::clone(table), 1.0)]);
            blends.push(vec![(Arc::clone(table), 0.5), (Arc::clone(table), 0.5)]);
        }
        for tables in blends {
            let [first, second] = [0, 1].map(|at| tables.get(at).map(|(table, weight)| Grading::Table { table: Arc::clone(table), weight: *weight }));
            if let (Some(chain), Some(rules)) = (&self.bloom, BloomRules::of(self.game)) {
                let settings = BloomSettings::of(&view.camera_effects, rules.curve, cx.exposure.stops, 0.0);
                let bloom_view = BloomView { camera: &cx.input.view, size: cx.caps.size, shafts: false, blend: second.as_ref() };
                chain.stages(bloom_view, &settings, Some(first.as_ref().unwrap_or(&Grading::None)), Halo4Slot::Bloom, out);
            }
            let graded = Halo4View {
                grading: GradingView { tables, filmic: view.grading.filmic, warm: Vec::new() },
                ..Halo4View::default()
            };
            out.push(Halo4Slot::Composite, h4.composite.stage(&cx.input.view, &graded, cx.exposure, TargetRef::Hdr, TargetRef::Ldr, true));
        }
    }
}

fn shows_post(input: &ViewInput) -> bool {
    input.layers.shown(Layer::Post) && input.color.is_none_or(|color| color == DebugColor::Game)
}

/// A level's warm frame, which asks for the post passes of every cluster and
/// not only those of the opening camera's.
fn warms_post(cx: &FrameContext<'_>) -> bool {
    cx.input.all_clusters && cx.input.studio.is_none() && shows_post(cx.input)
}

fn meters(cx: &FrameContext<'_>) -> bool {
    if cx.input.studio.is_some() {
        return false;
    }
    match cx.game {
        GameView::Halo1(_) | GameView::Halo2(_) => false,
        GameView::Halo3(view) => view.camera_effects.exposure.auto,
        GameView::Reach(view) => view.camera_effects.exposure.auto,
        GameView::Halo4(view) => view.camera_effects.exposure.auto,
    }
}

impl LayerOutput for PictureEnd {
    fn rebase(&mut self, at: SceneBase) {
        if let Some(composite) = &mut self.composite {
            composite.quad.rebase(at);
        }
        if let Some(shafts) = &mut self.shafts {
            shafts.rebase(at);
        }
        if let Some(blur) = &mut self.blur {
            blur.rebase(at);
        }
        if let Some(shaders) = &mut self.shaders {
            shaders.rebase(at);
        }
        if let Some(bloom) = &mut self.bloom {
            bloom.rebase(at);
        }
        if let Some(fxaa) = &mut self.fxaa {
            fxaa.rebase(at);
        }
        if let Some(motion) = &mut self.motion {
            motion.rebase(at);
        }
        // Halo 4 installs its composite and its suck after the layer merge.
    }
}

impl FrameFeature<Halo1Game> for PictureEnd {
    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        self.targets_for(cx, out);
    }

    fn stages(&self, _: &FrameContext<'_>, _: &mut StageList<Halo1Game>) {}
}

impl FrameFeature<Halo2Game> for PictureEnd {
    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        self.targets_for(cx, out);
    }

    fn stages(&self, _: &FrameContext<'_>, _: &mut StageList<Halo2Game>) {}
}

impl FrameFeature<Halo3Game> for PictureEnd {
    fn view(&self, cx: &ViewContext<'_>, _: &mut Halo3ViewState, out: &mut Halo3View) {
        self.prepare::<Halo3Game>(cx, out);
        if !self.can_meter(cx.input) {
            // Plain resolves and debug colors have no meter.
            out.camera_effects.exposure.auto = false;
        }
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        self.targets_for(cx, out);
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        if !cx.input.layers.shown(Layer::Post) {
            self.plain(1.0, Halo3Slot::Composite, out);
            self.finish(cx, 1.0, Halo3Slot::Visr, out);
            return;
        }
        let Some(view) = cx.game.halo3() else { return };
        let screen = &view.screen;
        if let Some((motion, blur)) = self.motion.as_ref().zip(screen.motion_blur.as_ref()) {
            let camera = cx.input.studio.is_none();
            let suck = screen.sample.settings.suck();
            if camera || suck.is_some() {
                motion.stages(&cx.input.view, blur, suck, camera, Halo3Slot::MotionBlur, out);
            }
        }
        let grading = self.grade(&view.camera_effects.grading);
        let weight = view.camera_effects.grading_weight.clamp(0.0, 1.0);
        let from = if weight < 1.0 { self.grade(&view.camera_effects.grading_from) } else { Grading::None };
        let bloom_view = BloomView { camera: &cx.input.view, size: cx.caps.size, shafts: false, blend: None };
        let bloom = self.bloom(cx, bloom_view, &view.camera_effects, &grading, Halo3Slot::Bloom, out);
        if let Some(composite) = &self.composite {
            let source = self.scaled(cx.caps.size, bloom, screen.sample.settings.view_scale(HALF_LENS), Halo3Slot::Composite, out);
            out.push(Halo3Slot::Composite, composite.stage(&cx.input.view, cx.caps.size, screen, [&from, &grading], weight, source, bloom));
            if let Some((shafts, constants)) = self.shafts.as_ref().zip(shafts_in(&view.camera_effects)) {
                shafts.stages(&cx.input.view, cx.caps.size, constants, Halo3Slot::LightShafts, out);
            }
            // First of its slot, so after every light shaft of a warm frame.
            let luma = if screen.fxaa { 1.0 } else { 0.0 };
            out.push(Halo3Slot::ScreenEffects, self.resolve.draw(StageId::Resolve, &[COMPOSITE_LIGHT], TargetRef::Ldr, &[[1.0, luma, 0.0, 0.0]]));
        } else {
            self.plain(1.0, Halo3Slot::Composite, out);
        }
        self.effects(cx, screen, Halo3Slot::ScreenEffects, out);
        self.smooth(cx, screen, Halo3Slot::AntiAliasing, out);
        self.blur(cx, screen, Halo3Slot::Visr, out);
        self.finish(cx, screen.sample.settings.view_scale(HALF_LENS), Halo3Slot::Visr, out);
    }

    /// The opening camera's stages, and those that another cluster's camera fx
    /// entry can switch on: the meter and Halo 3's light shafts.
    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        self.stages(cx, out);
        let Some(view) = cx.game.halo3().filter(|_| warms_post(cx)) else { return };
        self.warm_meter(cx, &view.camera_effects, &Grading::None, Halo3Slot::Bloom, out);
        let shafts = self.shafts.as_ref().filter(|_| self.composite.is_some() && !out.has_stage(StageId::LightShaftsMarch));
        if let Some(shafts) = shafts {
            let unlit = LightshaftConstants {
                sun_pos: [0.0; 4], inner_size: [0.0; 4], intensity_clamp: 0.0, tint: [0.0; 3], blur_center_scale: [0.0; 4], second_scale: 0.0,
            };
            shafts.stages(&cx.input.view, cx.caps.size, &unlit, Halo3Slot::LightShafts, out);
        }
    }
}

impl FrameFeature<ReachGame> for PictureEnd {
    fn view(&self, cx: &ViewContext<'_>, _: &mut ReachViewState, out: &mut ReachView) {
        self.prepare::<ReachGame>(cx, out);
        if !self.can_meter(cx.input) {
            out.camera_effects.exposure.auto = false;
        }
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        self.targets_for(cx, out);
        if shows_post(cx.input) && let Some((shaders, view)) = self.shaders.as_ref().zip(cx.game.reach()) {
            shaders.pre_transparent_targets(&view.screen.sample.shaders, out);
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        if !cx.input.layers.shown(Layer::Post) {
            self.plain(LATER_DARK, ReachSlot::Composite, out);
            self.finish(cx, 1.0, ReachSlot::AntiAliasing, out);
            return;
        }
        let Some(view) = cx.game.reach() else { return };
        let screen = &view.screen;
        if shows_post(cx.input) && let Some(shaders) = &self.shaders {
            shaders.pre_transparent_stages(&cx.input.view, &screen.sample.shaders, out);
        }
        let bloom_view = BloomView { camera: &cx.input.view, size: cx.caps.size, shafts: false, blend: None };
        let bloom = self.bloom(cx, bloom_view, &view.camera_effects, &Grading::None, ReachSlot::Bloom, out);
        if let Some(composite) = &self.composite {
            let source = self.scaled(cx.caps.size, bloom, screen.sample.settings.view_scale(HALF_LENS), ReachSlot::Composite, out);
            out.push(ReachSlot::Composite, composite.stage(&cx.input.view, cx.caps.size, screen, [&Grading::None; 2], 1.0, source, bloom));
        } else {
            self.plain(LATER_DARK, ReachSlot::Composite, out);
        }
        self.effects(cx, screen, ReachSlot::AntiAliasing, out);
        self.smooth(cx, screen, ReachSlot::AntiAliasing, out);
        self.blur(cx, screen, ReachSlot::AntiAliasing, out);
        self.finish(cx, screen.sample.settings.view_scale(HALF_LENS), ReachSlot::AntiAliasing, out);
    }
}

impl FrameFeature<Halo4Game> for PictureEnd {
    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        self.stages(cx, out);
        let shafted = self.bloom.as_ref().filter(|_| out.has_stage(StageId::LightShaftsMarch) && out.has_stage(StageId::BloomAdd));
        // Another cluster's camera fx entry may meter, or grade otherwise.
        if let Some(view) = cx.game.halo4().filter(|_| warms_post(cx)) {
            let tables = bindable_tables(&view.grading.tables, cx.caps.max_volume);
            let first = tables.first().map(|(table, weight)| Grading::Table { table: Arc::clone(table), weight: *weight });
            self.warm_meter(cx, &view.camera_effects, first.as_ref().unwrap_or(&Grading::None), Halo4Slot::Bloom, out);
            self.warm_gradings(cx, view, out);
        }
        // Turning past the sun switches between two different texture layouts.
        // Only request the third input if the shaft feature supplied it. The
        // add with the shafts comes last: the graph keeps only the last writer
        // of the bloom, and the shafts' own stages only while that one reads
        // them; the chains above add without shafts.
        if let Some(chain) = shafted {
            let add = |shafts| BloomView { camera: &cx.input.view, size: cx.caps.size, shafts, blend: None };
            let shafts = cx.game.halo4().is_some_and(|view| view.shafts.is_some()) && cx.input.layers.shown(Layer::Flares);
            if shafts {
                out.push(Halo4Slot::Bloom, chain.small_add(add(false), [0.0; 4]));
            }
            out.push(Halo4Slot::Bloom, chain.small_add(add(true), [0.0; 4]));
        }
    }

    fn view(&self, cx: &ViewContext<'_>, _: &mut Halo4ViewState, out: &mut Halo4View) {
        self.prepare::<Halo4Game>(cx, out);
        if !self.can_meter(cx.input) {
            out.camera_effects.exposure.auto = false;
        }
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        self.targets_for(cx, out);
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        if !cx.input.layers.shown(Layer::Post) {
            self.plain(LATER_DARK, Halo4Slot::Composite, out);
            self.finish(cx, 1.0, Halo4Slot::AntiAliasing, out);
            return;
        }
        let Some(view) = cx.game.halo4() else { return };
        let zoom = view.screen.sample.settings.view_scale(HALF_LENS);
        if let Some((suck, amount)) = self.h4.as_ref().and_then(|picture| picture.suck.as_ref()).zip(view.screen.sample.settings.suck()) {
            suck.stages(&cx.input.view, amount, Halo4Slot::ScreenEffects, out);
        }
        // A volume the device cannot make is left out of both, as Sapien leaves
        // out a table it cannot bind.
        let tables = bindable_tables(&view.grading.tables, cx.caps.max_volume);
        let grade = |i: usize| tables.get(i).map(|(table, weight)| Grading::Table { table: table.clone(), weight: *weight });
        let [first, second] = [grade(0), grade(1)];
        let shafts = view.shafts.is_some() && cx.input.layers.shown(Layer::Flares);
        let bloom_view = BloomView { camera: &cx.input.view, size: cx.caps.size, shafts, blend: second.as_ref() };
        let bloomed = self.bloom(cx, bloom_view, &view.camera_effects, first.as_ref().unwrap_or(&Grading::None), Halo4Slot::Bloom, out);
        if let Some(h4) = &self.h4 {
            let source = self.scaled(cx.caps.size, bloomed, zoom, Halo4Slot::Composite, out);
            let stage = h4.composite.graded_stage(&cx.input.view, view, &tables, cx.exposure, source, TargetRef::Ldr, bloomed);
            out.push(Halo4Slot::Composite, stage);
        }
        self.effects(cx, &view.screen, Halo4Slot::AntiAliasing, out);
        self.smooth(cx, &view.screen, Halo4Slot::AntiAliasing, out);
        self.blur(cx, &view.screen, Halo4Slot::AntiAliasing, out);
        self.finish(cx, zoom, Halo4Slot::AntiAliasing, out);
    }
}

const COMPOSITE: EntryName = EntryName("picture composite");

impl Composite {
    /// `None`, with a note, if the kit lacks the shader: then the light is shown
    /// without it.
    fn load(cx: &LoadCx<'_>, sink: &mut SceneSink, game: GameId) -> Result<Option<Self>, LoadError> {
        let materials = cx.materials()?;
        let (row, kind, noise) = if game == GameId::HaloReach {
            let noise = reach_noise(cx, materials.textures);
            (REACH_FINAL_COMPOSITE, CompositeKind::Reach { noise: noise.as_ref().map(|(_, size)| *size) }, noise)
        } else {
            (HALO3_FINAL_COMPOSITE, CompositeKind::Halo3, None)
        };
        let black = TextureTable::constant(TextureKind::D2, [0; 4], SamplerState::point_clamp());
        let pass = kit_pass(materials, COMPOSITE, row).and_then(|pass| {
            let pass = pass.texture("bloom_sampler", black);
            match noise {
                Some((noise, _)) => pass.texture("noise_sampler", noise),
                None => pass,
            }
            .build()
        });
        match pass {
            Ok(pass) => Ok(Some(Self { quad: ScreenQuad::on(sink, COMPOSITE, pass, corner_mesh), kind })),
            Err(why) => {
                cx.note(format!("the picture has no bloom, tone curve or screen colors: {why}"));
                Ok(None)
            }
        }
    }

    /// `source`: the lit picture. `grading`: the old table and the new one, which
    /// counts by `weight` (Halo 3).
    #[allow(clippy::too_many_arguments, reason = "the stage's own inputs")]
    fn stage(
        &self, view: &View, size: [u32; 2], screen: &ScreenEffectView, grading: [&Grading; 2], weight: f32, source: TargetRef, bloomed: bool,
    ) -> StageDesc {
        let mut textures = vec![frame_input("surface_sampler", source, SamplerState::point_clamp())];
        let mut reads = vec![source];
        if bloomed {
            textures.push(frame_input("bloom_sampler", BLOOM, SamplerState::bilinear_clamp()));
            reads.push(BLOOM);
        }
        // Both tables are read always, whatever the weight. ODST has none.
        let [old, new] = grading.map(|grading| grading.table().map(|(table, _)| table.texture.clone()));
        for (name, table) in [("color_grading0", old.or_else(|| new.clone())), ("color_grading1", new)] {
            textures.extend(table.map(|table| (None, TextureSlot::Name(name), table)));
        }
        let overrides = DrawOverrides { values: composite_values(self.kind, size, screen, weight), textures, ..DrawOverrides::default() };
        let to = match self.kind {
            CompositeKind::Halo3 => COMPOSITE_LIGHT,
            CompositeKind::Reach { .. } => TargetRef::Ldr,
        };
        let stage = self.quad.draw(StageId::Composite, view, TargetSet { color: vec![to], ..TargetSet::default() }, &reads, overrides);
        if screen.fxaa || self.kind == CompositeKind::Halo3 {
            return StageDesc { content: Content::Overwrite, ..stage };
        }
        // Without the smoothing nothing takes the luma out of the alpha again.
        let clear = ClearValues { color: Some([0.0, 0.0, 0.0, 1.0]), ..ClearValues::default() };
        let mut stage = StageDesc { clear: Some(clear), ..stage };
        if let StageKind::Draw(draw) = &mut stage.kind {
            draw.state_override = Some(color_only());
        }
        stage
    }
}

fn color_only() -> PassState {
    PassState { write_mask: [wgpu::ColorWrites::COLOR.bits() as u8, 0, 0, 0], ..screen_state() }
}

type Values = Vec<(Option<u32>, &'static str, OverrideValue)>;

/// The color matrix as the kits' `mul(float4(color, 1), matrix)` takes it: its
/// rows, one after the other, each what one channel of the color adds.
pub(super) fn color_matrix_value(settings: &blam_sim::effects::screen_effect::Gen3ScreenSettings) -> OverrideValue {
    let matrix = settings.color_matrix();
    OverrideValue::Matrix(std::array::from_fn(|i| matrix[i / 4][i % 4]))
}

/// What the composite reads beside its textures. A name that one of the games
/// lacks is left out for it.
fn composite_values(kind: CompositeKind, size: [u32; 2], screen: &ScreenEffectView, weight: f32) -> Values {
    let settings = &screen.sample.settings;
    let matrix = color_matrix_value(settings);
    let gamma = settings.gamma();
    let row = |name, row| (None, name, OverrideValue::Vec4(row));
    match kind {
        CompositeKind::Halo3 => vec![
            (None, "ps_postprocess_hue_saturation_matrix", matrix),
            row("ps_postprocess_contrast", [gamma, gamma, gamma, gamma - 1.0]),
            // The most a channel holds, then the curve's three terms.
            row("tone_curve_constants", [1.0, 1.5, 0.0, -0.5]),
            row("cg_blend_factor", [weight, 0.0, 0.0, 0.0]),
            row("bloom_sampler_xform", [1.0, 1.0, 0.0, 0.0]),
            // ODST's shield over the picture, at rest.
            row("shield_constants", [1.0; 4]),
            row("shield_mult_base", [1.0, 1.0, 1.0, 0.0]),
        ],
        CompositeKind::Reach { noise } => {
            let [width, height] = size.map(|side| side.max(1) as f32);
            let [noise_width, noise_height] = noise.unwrap_or([1.0; 2]);
            let frame = screen.noise.filter(|_| noise.is_some());
            let [x, y] = frame.map_or([0.0; 2], |frame| frame.offset);
            let half = reach_composite_gamma(gamma);
            vec![
                (None, "color_matrix", matrix),
                row("gamma", [gamma, gamma, half, gamma - 1.0]),
                row("noise_params", frame.map_or(reach_noise_params(0.0, 0.0), |frame| frame.params)),
                row("pixel_space_xform", [1.0, 1.0, 0.0, 0.0]),
                // One texel of the noise to a pixel.
                row("noise_space_xform", [width / noise_width, height / noise_height, x, y]),
            ]
        }
    }
}

/// The shaders of a game's `render_postprocess_blur`, and what they call their
/// constants.
#[derive(Debug)]
struct BlurShaders {
    quarter: EngineShaderId,
    across: EngineShaderId,
    down: EngineShaderId,
    apply: EngineShaderId,
    pixel_size: &'static str,
    scale: &'static str,
    /// The taps that both directions take. `None`: ODST's stand in the shaders.
    kernel: Option<&'static str>,
}

/// What the blur's shaders call the picture they read; each has one of them.
const BLUR_SOURCES: [&str; 7] = [
    "source_sampler", "target_sampler", "source_samplerTexture", "source_sampler_texture", "ps_source_sampler", "ps_source_samplerTexture",
    "ps_source_sampler_texture",
];

impl BlurShaders {
    /// Explicit shaders 39, 11, 12 and 2 (ODST Sapien `0x1408CB040`,
    /// `0x1408CBD40`, `0x1408746C0`).
    const ODST: Self = Self {
        quarter: HALO3_DOWNSAMPLE_4X4_BLOCK,
        across: HALO3_BLUR_11_HORIZONTAL,
        down: HALO3_BLUR_11_VERTICAL,
        apply: HALO3_COPY_SURFACE,
        pixel_size: "ps_postprocess_pixel_size",
        scale: "ps_postprocess_scale",
        kernel: None,
    };
    /// 39, 34 twice, and 2 (Reach Sapien `0x140B74190`, `0x140B4F1A0`,
    /// `0x140B50100`).
    const REACH: Self = Self {
        quarter: REACH_DOWNSAMPLE_4X4_BLOCK,
        across: REACH_KERNEL_5_PLAIN,
        down: REACH_KERNEL_5_PLAIN,
        apply: REACH_COPY_SURFACE,
        pixel_size: "pixel_size",
        scale: "scale",
        kernel: Some("kernel"),
    };
    /// As Reach's (Halo 4 Sapien `0x140C71710`, `0x140C4A5F0`, `0x140C4ADB0`).
    const HALO4: Self = Self {
        quarter: HALO4_DOWNSAMPLE_4X4_BLOCK,
        across: HALO4_KERNEL_5,
        down: HALO4_KERNEL_5,
        apply: HALO4_COPY_SURFACE,
        pixel_size: "ps_pixel_size",
        scale: "ps_scale",
        kernel: Some("ps_kernel"),
    };

    /// Halo 3's screen effects have no blur (nothing that draws its picture
    /// calls `0x140843080`).
    fn of(game: GameId) -> Option<&'static Self> {
        match game {
            GameId::Halo3Odst => Some(&Self::ODST),
            GameId::HaloReach => Some(&Self::REACH),
            GameId::Halo4 | GameId::Halo2Amp => Some(&Self::HALO4),
            GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        }
    }

    fn all(&self) -> [EngineShaderId; 4] {
        [self.quarter, self.across, self.down, self.apply]
    }
}

/// `kernel_5`'s taps along one axis, for a Gaussian of the deviation `along`:
/// the place in texels on the axis and beside it, and the weight. `aside` is the
/// other axis' deviation. Above 1 the ten texels stand half a texel off, which
/// the other direction undoes.
fn blur_taps(along: f32, aside: f32) -> [[f32; 3]; 5] {
    let wide = along * along > 1.0;
    let deviation = if wide { (along * along - 0.25).sqrt() } else { along };
    let (first, center) = if wide { (0, 4.5) } else { (1, 5.0) };
    let mut weights = [0.0f32; 10];
    for (at, weight) in weights.iter_mut().enumerate().skip(first) {
        let away = at as f32 - center;
        *weight = (-away * away / (2.0 * deviation * deviation)).exp();
    }
    let sum: f32 = weights.iter().sum();
    let beside = if aside * aside > 1.0 { 0.5 } else { 0.0 };
    std::array::from_fn(|pair| {
        let [left, right] = [weights[pair * 2] / sum, weights[pair * 2 + 1] / sum];
        let both = left + right;
        let at = if both > 0.0 { pair as f32 * 2.0 - 4.0 - left / both } else { 0.5 };
        [at, beside, both]
    })
}

const SCREEN_BLUR: EntryName = EntryName("screen blur");

/// The blur of a screen effect, over the finished picture.
struct ScreenBlur {
    shaders: &'static BlurShaders,
    /// In the order of [`BlurShaders::all`].
    quads: [ScreenQuad; 4],
}

impl ScreenBlur {
    /// `None`, with a note, if the kit lacks one of the shaders.
    fn load(cx: &LoadCx<'_>, sink: &mut SceneSink, shaders: &'static BlurShaders) -> Result<Option<Self>, LoadError> {
        let materials = cx.materials()?;
        let pass = |row| kit_pass(materials, SCREEN_BLUR, row);
        let [quarter, across, down, apply] = shaders.all();
        let apply = pass(apply).and_then(|pass| pass.state(blur_state()).build());
        let [quarter, across, down] = [quarter, across, down].map(|row| pass(row)?.build());
        match [quarter, across, down, apply] {
            [Ok(quarter), Ok(across), Ok(down), Ok(apply)] => {
                let quads = [quarter, across, down, apply].map(|pass| ScreenQuad::on(sink, SCREEN_BLUR, pass, stored_corner_mesh));
                Ok(Some(Self { shaders, quads }))
            }
            passes => {
                let why = passes.into_iter().find_map(Result::err).unwrap_or_default();
                cx.note(format!("screen effects do not blur the picture: {why}"));
                Ok(None)
            }
        }
    }

    fn rebase(&mut self, at: SceneBase) {
        for quad in &mut self.quads {
            quad.rebase(at);
        }
    }

    /// `widths`: the deviations across and down; `share`: how much of the blurred
    /// copy covers the picture.
    fn stages<G: FrameGame>(&self, view: &View, size: [u32; 2], widths: [f32; 2], share: f32, slot: G::Slot, out: &mut StageList<G>) {
        let small = TargetSize::Divided(4).at(size);
        let [x, y] = widths;
        let taps = [
            [[0.0; 4]; 5],
            blur_taps(x, y).map(|[along, aside, weight]| [along, aside, weight, 0.0]),
            blur_taps(y, x).map(|[along, aside, weight]| [aside, along, weight, 0.0]),
            [[0.0; 4]; 5],
        ];
        let steps = [(TargetRef::Ldr, BLUR, size), (BLUR, BLUR_SCRATCH, small), (BLUR_SCRATCH, BLUR, small), (BLUR, TargetRef::Ldr, small)];
        for ((quad, taps), (from, to, read)) in self.quads.iter().zip(taps).zip(steps) {
            let [width, height] = read.map(|side| side.max(1) as f32);
            let mut values: Values = vec![
                (None, self.shaders.pixel_size, OverrideValue::Vec4([width.recip(), height.recip(), width, height])),
                (None, self.shaders.scale, OverrideValue::Vec4([1.0; 4])),
            ];
            values.extend(self.shaders.kernel.map(|name| (None, name, OverrideValue::Rows(Arc::from(taps)))));
            let textures = BLUR_SOURCES.map(|name| frame_input(name, from, SamplerState::bilinear_clamp())).to_vec();
            let targets = TargetSet { color: vec![to], ..TargetSet::default() };
            let stage = quad.draw(StageId::ScreenBlur, view, targets, &[from], DrawOverrides { values, textures, ..DrawOverrides::default() });
            out.push(slot, if to == TargetRef::Ldr {
                StageDesc { blend_constant: Some([f64::from(share); 4]), ..stage }
            } else {
                StageDesc { content: Content::Overwrite, ..stage }
            });
        }
    }
}

/// The blurred copy over the picture by the blend's constant. The alpha stays.
fn blur_state() -> PassState {
    let color = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Constant,
        dst_factor: wgpu::BlendFactor::OneMinusConstant,
        operation: wgpu::BlendOperation::Add,
    };
    let blend = BlendKey::new(Some(wgpu::BlendState { color, alpha: wgpu::BlendComponent::REPLACE }));
    PassState { blend: [blend; 4], ..color_only() }
}

/// Light to the bytes of the picture, which has no sRGB view of its own here.
/// `rows[0]`: a factor, and whether the alpha is kept, the luma for the
/// smoothing.
const RESOLVE_TEXT: &str = r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let light = textureLoad(input0, vec2<i32>(frag.xy), 0);
    return vec4<f32>(encode(light.rgb * rows[0].x), select(1.0, light.a, rows[0].y > 0.0));
}
";

/// The light in the middle `rows[0].z` of its width and height.
const ZOOM_TEXT: &str = r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = (frag.xy / rows[0].xy - vec2<f32>(0.5)) * rows[0].z + vec2<f32>(0.5);
    if rows[0].w > 0.0 {
        return bilinear(input0, uv);
    }
    if any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) {
        return vec4<f32>(0.0);
    }
    let size = vec2<f32>(textureDimensions(input0));
    return textureLoad(input0, vec2<i32>(uv * size), 0);
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::Gpu;
    use crate::render::screen_postprocess::assert_kit_pass;

    #[test]
    fn blur_uses_one_quarter_kernel_and_blends_rgb_only() {
        let blur = ScreenBlur { shaders: &BlurShaders::REACH, quads: [0, 1, 2, 3].map(|slot| ScreenQuad::placed(slot, SCREEN_BLUR)) };
        let mut stages = StageList::<ReachGame>::new();
        blur.stages(&View::default(), [641, 479], [2.0, 0.35], 64.0 / 255.0, ReachSlot::AntiAliasing, &mut stages);
        let stages = stages.finish();
        let reads: Vec<_> = stages.iter().map(|stage| stage.reads[0].0).collect();
        assert_eq!(reads, [TargetRef::Ldr, BLUR, BLUR_SCRATCH, BLUR]);
        assert_eq!(stages[3].targets.color, [TargetRef::Ldr]);
        assert_eq!(stages[3].blend_constant, Some([f64::from(64.0f32 / 255.0); 4]));
        assert!(matches!(stages[3].content, Content::Keep));
        assert_eq!(blur_state().write_mask[0], wgpu::ColorWrites::COLOR.bits() as u8);
    }

    /// Both directions together leave the light where it was and keep its sum,
    /// whichever of them is wide.
    #[test]
    fn the_blurs_taps_are_centered_and_whole() {
        for [x, y] in [[0.35, 0.35], [2.5, 0.35], [0.35, 2.5], [3.0, 2.0]] {
            let (across, down) = (blur_taps(x, y), blur_taps(y, x));
            for (taps, other) in [(across, down), (down, across)] {
                assert!((taps.iter().map(|[_, _, weight]| weight).sum::<f32>() - 1.0).abs() < 1e-5);
                let middle: f32 = taps.iter().map(|[at, _, weight]| at * weight).sum();
                assert!((middle + other[0][1]).abs() < 1e-3, "{x} {y}: {middle}");
            }
        }
        // At rest a pixel is nearly its own.
        let [_, _, [at, _, weight], ..] = blur_taps(0.35, 0.35);
        assert!((-0.05..=0.0).contains(&at) && weight > 0.95, "{at} {weight}");
    }

    /// The kits' shaders name what the composite and the blur give them.
    #[test]
    fn the_kits_have_the_composite_and_the_blur() {
        let shared = ["ps_postprocess_hue_saturation_matrix", "ps_postprocess_contrast", "tone_curve_constants"];
        for (game, own, tables) in [
            (GameId::Halo3, &["cg_blend_factor", "bloom_sampler_xform"][..], &["color_grading0", "color_grading1"][..]),
            (GameId::Halo3Odst, &["shield_constants", "shield_mult_base"][..], &[][..]),
        ] {
            assert_kit_pass(game, HALO3_FINAL_COMPOSITE, &[&shared[..], own].concat(), &[&["surface_sampler", "bloom_sampler"][..], tables].concat());
        }
        let members = ["color_matrix", "gamma", "noise_params", "pixel_space_xform", "noise_space_xform"];
        assert_kit_pass(GameId::HaloReach, REACH_FINAL_COMPOSITE, &members, &["surface_sampler", "bloom_sampler", "noise_sampler"]);
        for (game, sources) in [
            (GameId::Halo3Odst, ["source_sampler", "target_sampler", "target_sampler", "source_sampler"]),
            (GameId::HaloReach, ["source_sampler", "target_sampler", "target_sampler", "source_sampler"]),
        ] {
            let shaders = BlurShaders::of(game).expect("a game whose screen effects blur");
            for (at, (row, source)) in shaders.all().into_iter().zip(sources).enumerate() {
                let kernel = shaders.kernel.filter(|_| at == 1 || at == 2);
                let members: Vec<_> = kernel.into_iter().chain((at < 3).then_some(shaders.pixel_size)).chain((at == 3).then_some(shaders.scale)).collect();
                assert_kit_pass(game, row, &members, &[source]);
            }
        }
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            assert_kit_pass(game, HALO4_DOWNSAMPLE_4X4_BLOCK, &["ps_pixel_size"], &[]);
            assert_kit_pass(game, HALO4_KERNEL_5, &["ps_pixel_size", "ps_scale", "ps_kernel"], &[]);
            assert_kit_pass(game, HALO4_COPY_SURFACE, &["ps_scale"], &[]);
        }
    }

    #[test]
    fn plain_resolve_uses_only_exposed_scene_color() {
        let resolve = ScreenPass::new("picture resolve", 1, 1, &format!("{SRGB_WGSL}{RESOLVE_TEXT}"));
        resolve.assert_valid();
        let stage = resolve.draw(StageId::Resolve, &[TargetRef::Hdr], TargetRef::Ldr, &[[8.0, 0.0, 0.0, 0.0]]);
        assert_eq!(stage.targets.inputs, [TargetRef::Hdr]);
        assert_eq!(stage.targets.color, [TargetRef::Ldr]);
        assert!(stage.state.is_none());
    }

    #[test]
    fn studio_programs_validate() {
        studio_camouflage::passes().into_iter().for_each(ScreenPass::assert_valid);
        ScreenPass::new("picture scale", 1, 1, ZOOM_TEXT).assert_valid();
    }

    fn float_texture(gpu: &Gpu, [width, height]: [u32; 2], texel: impl Fn(u32, u32) -> [f32; 4]) -> wgpu::Texture {
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("picture end test"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let texels = (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
        let bytes: Vec<u8> = texels.flat_map(|(x, y)| texel(x, y)).flat_map(f32::to_le_bytes).collect();
        gpu.queue.write_texture(
            texture.as_image_copy(),
            &bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 16), rows_per_image: None },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        texture
    }

    /// Runs `pass` over a target of `size` as the executor does and gives the
    /// texels back.
    fn run(gpu: &Gpu, pass: &ScreenPass, inputs: &[&wgpu::Texture], rows: &[[f32; 4]], size: [u32; 2]) -> Vec<[f32; 4]> {
        let output = float_texture(gpu, size, |_, _| [0.0; 4]);
        let source = format!(
            "{}\n@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{\n    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));\n    return vec4<f32>(p * 2.0 - 1.0, 0.5, 1.0);\n}}\n",
            pass.stage().source().text()
        );
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("picture end test"), source: wgpu::ShaderSource::Wgsl(source.into()) });
        let pipeline = gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("picture end test"),
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: output.format(), blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let views: Vec<_> = inputs.iter().map(|input| input.create_view(&wgpu::TextureViewDescriptor::default())).collect();
        let block: Vec<u8> = rows.iter().flatten().flat_map(|value| value.to_le_bytes()).collect();
        let buffer = gpu.buffer_with_contents("picture end test", &block, wgpu::BufferUsages::UNIFORM);
        let resources = views.iter().map(wgpu::BindingResource::TextureView).chain([buffer.as_entire_binding()]);
        let entries: Vec<_> = resources.enumerate().map(|(at, resource)| wgpu::BindGroupEntry { binding: at as u32, resource }).collect();
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("picture end test"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let view = output.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("picture end test") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("picture end test"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([encoder.finish()]);
        let bytes = crate::rasterizer::rasterizer_readback::read_back(gpu, &output, wgpu::TextureAspect::All, 0, 0).expect("the texture reads back");
        let floats: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        floats.as_chunks::<4>().0.to_vec()
    }

    /// An object alone, drawn over black, goes onto the page's backdrop by its
    /// coverage: solid where it has depth, by the light's alpha elsewhere, so
    /// glass and glows keep the backdrop behind them in part. What comes out
    /// keeps the coverage in alpha. Reads the copy of the picture, the depth
    /// and the light (`finish`).
    #[test]
    fn the_object_lies_on_the_backdrop_by_its_coverage() {
        let stage = studio_camouflage::backdrop_stage(STUDIO_COPY, [0.2, 0.4, 0.6], 1.0);
        assert_eq!(stage.targets.inputs, [STUDIO_COPY, TargetRef::Depth, TargetRef::Hdr]);
        assert_eq!(stage.targets.color, [TargetRef::Ldr]);
        let Some(gpu) = crate::harness::device::gpu_for("the_object_lies_on_the_backdrop_by_its_coverage") else { return };
        let size = [4, 1];
        let picture = float_texture(gpu, size, |_, _| [0.1, 0.2, 0.3, 1.0]);
        // Only the first pixel has depth (reversed: above 0 is drawn).
        let depth = float_texture(gpu, size, |x, _| [if x == 0 { 0.5 } else { 0.0 }; 4]);
        let coverage = [0.3, 0.25, 0.0, 1.0];
        let light = float_texture(gpu, size, |x, _| [0.0, 0.0, 0.0, coverage[x as usize]]);
        let backdrop = studio_camouflage::passes()[1];
        let out = run(gpu, backdrop, &[&picture, &depth, &light], &[[0.2, 0.4, 0.6, 0.0], [1.0, 0.0, 0.0, 0.0]], size);
        let expected: [[f32; 4]; 4] = [
            [0.1, 0.2, 0.3, 1.0],
            [0.1 + 0.2 * 0.75, 0.2 + 0.4 * 0.75, 0.3 + 0.6 * 0.75, 0.25],
            [0.1 + 0.2, 0.2 + 0.4, 0.3 + 0.6, 0.0],
            [0.1, 0.2, 0.3, 1.0],
        ];
        for (x, (got, want)) in out.iter().zip(expected).enumerate() {
            assert!(got.iter().zip(want).all(|(got, want)| (got - want).abs() < 1e-5), "pixel {x}: {got:?}, not {want:?}");
        }
    }

    fn opening(shot: &crate::harness::world_shot::WorldShot, game: GameId) -> ViewInput {
        use blam_sim::game::game_rules::GameRules;
        shot.input(shot.opening_camera().view(GameRules::of(Some(game)).camera, [320, 200]))
    }

    /// The numbers of the frame's composite.
    fn composite_numbers(frame: &crate::render::views::render_view_frame::ViewFrame) -> Values {
        let draw = frame.stages.stages.iter().find_map(|stage| match &stage.kind {
            StageKind::Draw(draw) if stage.id == StageId::Composite && draw.entry == COMPOSITE => Some(draw),
            _ => None,
        });
        draw.expect("a composite").overrides.as_ref().expect("the composite's numbers").values.clone()
    }

    fn number(values: &Values, name: &str) -> OverrideValue {
        values.iter().find(|(_, own, _)| *own == name).map(|(_, _, value)| value.clone()).unwrap_or_else(|| panic!("no {name}"))
    }

    /// The composite of an object opened in Halo 3 carries the screen settings
    /// of its view: the color matrix, row by row, and the gamma; at rest
    /// the identity and a gamma of 1. It reads the bloom the page draws, and its
    /// light becomes the picture.
    #[test]
    fn the_composite_carries_its_settings() {
        let Some(mut shot) = crate::harness::world_shot::WorldShot::object(GameId::Halo3, (b"bipd", r"objects\characters\masterchief\masterchief")) else { return };
        let input = opening(&shot, GameId::Halo3);
        let frame = shot.frame(&input);
        let values = composite_numbers(&frame);
        let screen = &frame.game.halo3().expect("a Halo 3 view").screen;
        let settings = &screen.sample.settings;
        let given = color_matrix_value(settings);
        assert_eq!(number(&values, "ps_postprocess_hue_saturation_matrix"), given);
        let identity = OverrideValue::Matrix(std::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 }));
        assert_eq!(given, identity, "the page's view has no screen effect at rest");
        assert_eq!(number(&values, "ps_postprocess_contrast"), OverrideValue::Vec4([1.0, 1.0, 1.0, 0.0]));
        let resolve = frame.stages.stages.iter().find(|stage| stage.id == StageId::Resolve).expect("the light becomes the picture");
        assert_eq!((&resolve.targets.inputs[..], &resolve.targets.color[..]), (&[COMPOSITE_LIGHT][..], &[TargetRef::Ldr][..]));
        let composite = frame.stages.stages.iter().find(|stage| stage.id == StageId::Composite).expect("a composite");
        assert_eq!(composite.reads.first().map(|(target, _)| *target), Some(TargetRef::Hdr));
        assert!(composite.reads.iter().any(|(target, _)| *target == BLOOM), "the page's bloom reaches the composite");
    }

    /// m45's holo globe hangs an area screen effect that adds noise (dark
    /// noise 0.1, `maximum distance` 2.2 from its `globe_center`): a camera
    /// inside the globe samples it, and Reach's composite grains the picture by its bright and
    /// dark noise through `rasterizer_globals`' noise map (without the map the
    /// parameters would be the identity). The picture ends in Reach's order:
    /// the bloom, the composite (half the gamma, the Reach curve), then the
    /// screen shaders before the screen blur, and the smoothing after the
    /// composite.
    #[test]
    fn a_reach_object_whose_screen_effect_adds_noise_reads_the_composite_noise_map() {
        let globe = r"objects\levels\solo\m45\m45_corvette_holo_globe\m45_corvette_holo_globe";
        let Some(mut shot) = crate::harness::world_shot::WorldShot::object(GameId::HaloReach, (b"scen", globe)) else { return };
        shot.advance_to(1.0);
        // The page's opening camera stands back from the whole globe, past the
        // effect's 2.2 units: the camera goes to the globe's own place, up its
        // axis until the effect reaches it.
        let globe_at = {
            use blam_sim::objects::object_placement::{ObjectIndex, ObjectOrigin};
            let objects = shot.preview.world.objects.objects();
            let opened = objects.objects.iter().position(|object| matches!(object.origin, ObjectOrigin::Opened)).expect("the page has its object");
            let t = &shot.preview.world.objects.row(ObjectIndex(opened as u32)).transform;
            [t[9], t[10], t[11]]
        };
        let camera_at = |z: f32| {
            use blam_sim::game::game_rules::GameRules;
            let camera = blam_sim::camera::flying_camera::FlyingCamera {
                position: blam_sim::structures::cluster_partitions::engine_point([globe_at[0], globe_at[1], globe_at[2] + z]),
                ..shot.opening_camera()
            };
            shot.input(camera.view(GameRules::of(Some(GameId::HaloReach)).camera, [320, 200]))
        };
        let input = (0..=12)
            .map(|step| camera_at(0.25 * step as f32))
            .find(|input| {
                let [bright, dark] = shot.preview.world.sim.effects.screens.sample(&input.view).settings.noise();
                bright != 0.0 || dark != 0.0
            })
            .unwrap_or_else(|| camera_at(0.0));
        let frame = shot.frame(&input);
        let screen = &frame.game.reach().expect("a Reach view").screen;
        let settings = &screen.sample.settings;
        let [bright, dark] = settings.noise();
        assert!(bright != 0.0 || dark != 0.0, "the globe's screen effect adds noise");
        let noise = screen.noise.expect("Reach's composite has its noise map");
        assert_eq!(noise.params, reach_noise_params(bright, dark));
        let values = composite_numbers(&frame);
        assert_ne!(noise.params, reach_noise_params(0.0, 0.0));
        assert_eq!(number(&values, "noise_params"), OverrideValue::Vec4(noise.params));
        let OverrideValue::Vec4([_, _, x, y]) = number(&values, "noise_space_xform") else { panic!("a row") };
        assert_eq!([x, y], noise.offset);
        let OverrideValue::Vec4([_, _, half, _]) = number(&values, "gamma") else { panic!("a row") };
        assert_eq!(half, reach_composite_gamma(settings.gamma()));

        let ids: Vec<StageId> = frame.stages.stages.iter().map(|stage| stage.id).collect();
        let at = |wanted: &[StageId]| ids.iter().enumerate().filter(|(_, id)| wanted.contains(*id)).map(|(at, _)| at).collect::<Vec<_>>();
        // A screen effect that widens the lens scales the picture first.
        let composite = at(&[StageId::Composite]).pop().expect("a composite");
        let bloom = at(&[
            StageId::BloomSource, StageId::BloomThreshold, StageId::BloomThresholdLdr, StageId::BloomDown,
            StageId::BloomBlurAcross, StageId::BloomBlurDown, StageId::BloomAdd,
        ]);
        assert!(!bloom.is_empty() && bloom.iter().all(|&at| at < composite), "{ids:?}");
        let shaders: Vec<_> = at(&[StageId::ScreenShaders]).into_iter().filter(|&at| at > composite).collect();
        let blur = at(&[StageId::ScreenBlur]);
        assert!(blur.iter().all(|&at| at > composite && shaders.iter().all(|&shader| shader < at)), "{ids:?}");
        assert!(at(&[StageId::Fxaa]).iter().all(|&at| at > composite), "{ids:?}");
    }
}
