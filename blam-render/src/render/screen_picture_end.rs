//! The lit picture's display passes, shared by levels and the object studio.

use std::sync::{Arc, Mutex, PoisonError};

use blam_shade::interface::TextureKind;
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
use crate::render::render_stages::{StageDesc, TargetDesc, TargetRef, TargetSet, TargetSize, TextureSlot};
use crate::render::render_studio::Backdrop;
use crate::render::studio_camouflage;
use crate::render::render_view_features::{FeatureGame, GradingView, NoiseFrame, ScreenEffectView};
use crate::render::screen_bloom::{BLOCK_TEXT, BloomChain, BloomCurve, BloomRules, BloomSettings, BloomView, PLAIN_BLUR_OFFSETS, blur_passes, size_row};
use crate::render::screen_fxaa::FxaaPass;
use crate::render::screen_motion_blur::{Halo4Suck, MotionBlurPass};
use crate::render::screen_postprocess::{SCREEN_QUAD, SHAFTS_SOURCE, SRGB_WGSL, ScreenPass, ScreenQuad, ScreenShafts, quad_pass, quad_values, screen_state, shafts_in};
pub use crate::render::screen_postprocess::ScreenShaders;
use crate::render::screen_postprocess_halo4::H4Composite;
use crate::render::screen_postprocess_reach::noise as reach_noise;
use crate::render::views::game_views::{Halo1Game, Halo2Game, Halo3Game, Halo3View, Halo3ViewState, Halo4Game, Halo4View, Halo4ViewState, ReachGame, ReachView, ReachViewState};
use crate::render::views::render_view_frame::{GameView, ViewInput};
use crate::render_methods::material_build::request_ahead;
use crate::render_methods::render_method_submit::MaterialTexture;

#[derive(Clone, Default)]
pub enum Grading {
    #[default]
    None,
    Identity,
    Table { table: Arc<GradingTable>, weight: f32 },
}

impl Grading {
    pub(crate) fn table(&self) -> Option<(&Arc<GradingTable>, f32)> {
        match self {
            Self::None | Self::Identity => None,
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
    pub alpha: Arc<[u8]>,
}

const BLOOM: TargetRef = TargetRef::Frame(TargetId::BloomSmall);
const BLOOM_SCRATCH: TargetRef = TargetRef::Frame(TargetId::BloomSmallScratch);
const POST_SOURCE: TargetRef = TargetRef::Frame(TargetId::PostSource);
const STUDIO_COPY: TargetRef = TargetRef::Frame(TargetId::Composited);
const BLUR: TargetRef = TargetRef::Frame(TargetId::Spare0);
const BLUR_SCRATCH: TargetRef = TargetRef::Frame(TargetId::Spare1);
const LATER_DARK: f32 = 8.0;
pub(crate) const HALF_LENS: f32 = std::f32::consts::PI / 6.0;

/// The same display chain is present even while the Post layer is hidden.
pub struct PictureEnd {
    game: GameId,
    resolve: ScreenPass,
    composite: Option<ScreenQuad>,
    h4: Option<LaterPicture>,
    bloom: Option<BloomChain>,
    shafts: Option<ScreenShafts>,
    shaders: Option<ScreenShaders>,
    fxaa: Option<FxaaPass>,
    motion: Option<MotionBlurPass>,
    blur: Option<ScreenBlur>,
    noise_map: bool,
    textures: TextureTable,
    /// A content cache shared by the views. A changing camera never rewrites an
    /// existing texture; the texture cache can keep a prior table in flight.
    grading: Mutex<Vec<(ColorGrading, Arc<GradingTable>)>>,
}

struct LaterPicture {
    composite: H4Composite,
    zoom: ScreenPass,
    suck: Option<Halo4Suck>,
}

impl LaterPicture {
    fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Self, LoadError> {
        let composite = H4Composite::load(cx, sink)?;
        let zoom = ScreenPass::new("halo4 picture scale", 1, 1, ZOOM_TEXT);
        cx.sink.stage(zoom.stage());
        Ok(Self { composite, zoom, suck: Halo4Suck::load(cx) })
    }

    fn inputs(&self, size: [u32; 2], bloom_size: Option<[u32; 2]>, scale: f32, out: &mut StageList<Halo4Game>) -> TargetRef {
        if scale == 1.0 || !scale.is_finite() || scale <= 0.0 {
            return TargetRef::Hdr;
        }
        let slot = Halo4Slot::Composite;
        let [width, height] = size.map(|side| side as f32);
        out.push(slot, self.zoom.draw(StageId::Composite, &[TargetRef::Hdr], POST_SOURCE, &[[width, height, scale, 0.0]]));
        if let Some([width, height]) = bloom_size {
            out.push(slot, StageDesc::copy(StageId::FrameCopy, BLOOM, BLOOM_SCRATCH));
            out.push(slot, self.zoom.draw(StageId::Composite, &[BLOOM_SCRATCH], BLOOM, &[[width as f32, height as f32, scale, 1.0]]));
        }
        POST_SOURCE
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
        let bloom = BloomRules::of(game).map(BloomChain::new);
        let fxaa = rules.fxaa.map(|source| FxaaPass::load(cx, sink, source)).transpose()?.flatten();
        // Halo 3 Sapien 0x140843E40 and ODST 0x1408CBF30 consult the
        // selected throttle row before choosing the motion-blur shader.
        let motion = rules.motion_blur
            .filter(|_| !cx.level.is_some_and(|level| level.throttles.set.flags.disable_motion_blur))
            .map(|source| MotionBlurPass::load(cx, sink, source)).transpose()?.flatten();
        let shafts = (game == GameId::Halo3 && !cx.level.is_some_and(|level| level.throttles.set.flags.disable_light_shafts))
            .then(ScreenShafts::new);
        let shaders = ScreenShaders::load(cx, sink)?;
        let blur = bloom.as_ref().map(|_| ScreenBlur::new());
        let noise = if game == GameId::HaloReach { reach_noise(cx, &textures) } else { None };
        let noise_map = noise.is_some();
        let composite = match game {
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => Some(composite_quad(cx, sink, noise)?),
            GameId::HaloCe | GameId::Halo2 | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 => None,
        };
        let h4 = matches!(game, GameId::Halo4 | GameId::Halo2Amp).then(|| LaterPicture::load(cx, sink)).transpose()?;
        let resolve = ScreenPass::new("picture resolve", 1, 1, &format!("{SRGB_WGSL}{RESOLVE_TEXT}"));
        cx.sink.stage(resolve.stage());
        if cx.level.is_none() {
            studio_camouflage::passes().into_iter().for_each(|pass| cx.sink.stage(pass.stage()));
        }
        if let Some(chain) = &bloom {
            chain.shaders().into_iter().for_each(|shader| cx.sink.stage(shader));
        }
        if let Some(shafts) = &shafts {
            shafts.shaders().into_iter().for_each(|shader| cx.sink.stage(shader));
        }
        if let Some(shaders) = &shaders {
            shaders.shaders().for_each(|shader| cx.sink.stage(shader));
        }
        if let Some(blur) = &blur {
            blur.passes().into_iter().for_each(|pass| cx.sink.stage(pass.stage()));
        }
        Ok(Self { game, resolve, composite, h4, bloom, shafts, shaders, fxaa, motion, blur, noise_map, textures, grading: Mutex::default() })
    }

    fn grade(&self, settings: &ColorGrading) -> Grading {
        if self.game == GameId::Halo3Odst {
            return Grading::None;
        }
        if !settings.enabled {
            return Grading::Identity;
        }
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
            alpha: vec![255; 16 * 16 * 16].into(),
        });
        if kept.len() == 32 {
            kept.remove(0);
        }
        kept.push((*settings, table.clone()));
        Grading::Table { table, weight: 1.0 }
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
        if self.h4.is_some() {
            out.push(TargetDesc::full(TargetId::PostSource, cx.caps.hdr));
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
        screen.motion_blur = self.motion.as_ref().map(|motion| motion.of(&cx.input.view, screen.sample.settings.suck()));
        screen.noise = (self.noise_map || matches!(self.game, GameId::Halo4 | GameId::Halo2Amp)).then(|| {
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
            (_, BloomCurve::Halo3 { .. }) | (false, BloomCurve::Reach | BloomCurve::Halo4) => {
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

    fn composite(
        &self, view: &View, screen: &ScreenEffectView, grading: [&Grading; 2], weight: f32, bloomed: bool, source: TargetRef,
    ) -> Option<StageDesc> {
        let quad = self.composite?;
        let settings = &screen.sample.settings;
        let reach = self.game == GameId::HaloReach;
        let mut rows: Vec<_> = (0..4).map(|column| settings.color_matrix().map(|row| row[column])).collect();
        rows.push([
            if reach { reach_composite_gamma(settings.gamma()) } else { settings.gamma() },
            settings.view_scale(HALF_LENS),
            if reach { 1.0 } else { 0.0 },
            if screen.fxaa { 1.0 } else { 0.0 },
        ]);
        let grading_kind = |grade: &Grading| match grade {
            Grading::None => 0.0,
            Grading::Identity => 1.0,
            Grading::Table { .. } => 2.0,
        };
        rows.extend([
            [grading_kind(grading[0]), grading_kind(grading[1]), weight, 0.0],
            screen.noise.map_or([0.0, 0.0, 1.0, 0.0], |noise| noise.params),
            screen.noise.map_or([0.0; 4], |noise| [noise.offset[0], noise.offset[1], 0.0, 0.0]),
        ]);
        let mut overrides = quad_values(rows);
        for (slot, grade) in [2, 3].into_iter().zip(grading) {
            if let Grading::Table { table, .. } = grade {
                overrides.textures.push((None, TextureSlot::Index(slot), table.texture.clone()));
            }
        }
        let mut reads = vec![TargetRef::Hdr];
        if bloomed {
            reads.push(BLOOM);
            overrides.textures.push((None, TextureSlot::Index(1), MaterialTexture::frame(BLOOM, SamplerState::bilinear_clamp())));
        }
        let targets = TargetSet { color: vec![source], depth: None, inputs: Vec::new() };
        Some(quad.draw(StageId::Composite, view, targets, &reads, overrides))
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
            blur.stages(cx.caps.size, share, slot, out);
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
        let view = BloomView { size: cx.caps.size, shafts: false, blend: None };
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
                let bloom_view = BloomView { size: cx.caps.size, shafts: false, blend: second.as_ref() };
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
        if let Some(quad) = &mut self.composite {
            quad.rebase(at);
        }
        if let Some(shaders) = &mut self.shaders {
            shaders.rebase(at);
        }
        if let Some(fxaa) = &mut self.fxaa {
            fxaa.rebase(at);
        }
        if let Some(motion) = &mut self.motion {
            motion.rebase(at);
        }
        // Halo 4 installs its translated composite after the layer merge.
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
        if !shows_post(cx.input) {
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
        let bloom_view = BloomView { size: cx.caps.size, shafts: false, blend: None };
        let bloom = self.bloom(cx, bloom_view, &view.camera_effects, &grading, Halo3Slot::Bloom, out);
        let shafts = self.shafts.as_ref().zip(shafts_in(&view.camera_effects));
        let target = if shafts.is_some() { SHAFTS_SOURCE } else { TargetRef::Ldr };
        if let Some(stage) = self.composite(&cx.input.view, screen, [&from, &grading], weight, bloom, target) {
            out.push(Halo3Slot::Composite, stage);
        }
        if let Some((shafts, constants)) = shafts {
            shafts.stages(cx.caps.size, constants, Halo3Slot::LightShafts, out);
        }
        self.effects(cx, screen, Halo3Slot::ScreenEffects, out);
        self.smooth(cx, screen, Halo3Slot::AntiAliasing, out);
        self.blur(cx, screen, Halo3Slot::Visr, out);
        self.finish(cx, screen.sample.settings.view_scale(HALF_LENS), Halo3Slot::Visr, out);
    }

    /// The opening camera's stages, and those that another cluster's camera fx
    /// entry can switch on: the meter and Halo 3's light shafts, with the
    /// composite into their source.
    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        self.stages(cx, out);
        let Some(view) = cx.game.halo3().filter(|_| warms_post(cx)) else { return };
        self.warm_meter(cx, &view.camera_effects, &Grading::None, Halo3Slot::Bloom, out);
        if let Some(shafts) = self.shafts.as_ref().filter(|_| !out.has_stage(StageId::LightShaftsMarch)) {
            if let Some(stage) = self.composite(&cx.input.view, &view.screen, [&Grading::None; 2], 1.0, false, SHAFTS_SOURCE) {
                out.push(Halo3Slot::Composite, stage);
            }
            let unlit = LightshaftConstants {
                sun_pos: [0.0; 4], inner_size: [0.0; 4], intensity_clamp: 0.0, tint: [0.0; 3], blur_center_scale: [0.0; 4], second_scale: 0.0,
            };
            shafts.stages(cx.caps.size, &unlit, Halo3Slot::LightShafts, out);
        }
    }
}

impl FrameFeature<ReachGame> for PictureEnd {
    fn view(&self, cx: &ViewContext<'_>, _: &mut ReachViewState, out: &mut ReachView) {
        self.prepare::<ReachGame>(cx, out);
        if !shows_post(cx.input) {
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
        let bloom_view = BloomView { size: cx.caps.size, shafts: false, blend: None };
        let bloom = self.bloom(cx, bloom_view, &view.camera_effects, &Grading::None, ReachSlot::Bloom, out);
        if let Some(stage) = self.composite(&cx.input.view, screen, [&Grading::None; 2], 1.0, bloom, TargetRef::Ldr) {
            out.push(ReachSlot::Composite, stage);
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
            let shafts = cx.game.halo4().is_some_and(|view| view.shafts.is_some()) && cx.input.layers.shown(Layer::Flares);
            if shafts {
                out.push(Halo4Slot::Bloom, chain.small_add(false, &[[0.0; 4]; 2]));
            }
            out.push(Halo4Slot::Bloom, chain.small_add(true, &[[0.0; 4]; 2]));
        }
    }

    fn view(&self, cx: &ViewContext<'_>, _: &mut Halo4ViewState, out: &mut Halo4View) {
        self.prepare::<Halo4Game>(cx, out);
        if !shows_post(cx.input) {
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
        let bloom_view = BloomView { size: cx.caps.size, shafts, blend: second.as_ref() };
        let bloomed = self.bloom(cx, bloom_view, &view.camera_effects, first.as_ref().unwrap_or(&Grading::None), Halo4Slot::Bloom, out);
        if let Some(h4) = &self.h4 {
            let bloom_size = self.bloom.as_ref().filter(|_| bloomed).map(|chain| chain.small_size(cx.caps.size));
            let source = h4.inputs(cx.caps.size, bloom_size, zoom, out);
            let stage = h4.composite.graded_stage(&cx.input.view, view, &tables, cx.exposure, source, TargetRef::Ldr, bloomed);
            out.push(Halo4Slot::Composite, stage);
        }
        self.effects(cx, &view.screen, Halo4Slot::AntiAliasing, out);
        self.smooth(cx, &view.screen, Halo4Slot::AntiAliasing, out);
        self.blur(cx, &view.screen, Halo4Slot::AntiAliasing, out);
        self.finish(cx, zoom, Halo4Slot::AntiAliasing, out);
    }
}

fn composite_quad(cx: &LoadCx<'_>, sink: &mut SceneSink, noise: Option<MaterialTexture>) -> Result<ScreenQuad, LoadError> {
    let point = SamplerState::point_clamp();
    let linear = SamplerState::bilinear_clamp();
    let black = TextureTable::constant(TextureKind::D2, [0; 4], point);
    let volume = TextureTable::constant(TextureKind::D3, [0; 4], linear);
    let kinds = &[TextureKind::D2, TextureKind::D2, TextureKind::D3, TextureKind::D3, TextureKind::D2];
    let pass = quad_pass("picture composite", 8, kinds, &format!("{SRGB_WGSL}{COMPOSITE_TEXT}"))
        .entry(SCREEN_QUAD)
        .texture("scene", MaterialTexture::frame(TargetRef::Hdr, point))
        .texture("bloom", black.clone())
        .texture("old_grade", volume.clone())
        .texture("grade", volume)
        .texture("noise", noise.unwrap_or(black))
        .build()
        .map_err(LoadError::Failed)?;
    request_ahead(cx.sink, &*pass);
    Ok(ScreenQuad::new(sink, SCREEN_QUAD, pass))
}

struct ScreenBlur {
    quarter: ScreenPass,
    across: ScreenPass,
    down: ScreenPass,
    apply: ScreenPass,
}

impl ScreenBlur {
    fn new() -> Self {
        let [across, down] = blur_passes(PLAIN_BLUR_OFFSETS, 1.0, None);
        Self {
            quarter: ScreenPass::new("screen blur quarter", 1, 1, &format!("{BLOCK_TEXT}{QUARTER_TEXT}")),
            across,
            down,
            apply: ScreenPass::new("screen blur apply", 1, 1, APPLY_BLUR_TEXT),
        }
    }

    fn passes(&self) -> [&ScreenPass; 4] {
        [&self.quarter, &self.across, &self.down, &self.apply]
    }

    fn stages<G: FrameGame>(&self, size: [u32; 2], share: f32, slot: G::Slot, out: &mut StageList<G>) {
        let small = size_row(TargetSize::Divided(4).at(size));
        const ID: StageId = StageId::ScreenBlur;
        out.push(slot, self.quarter.draw(ID, &[TargetRef::Ldr], BLUR, &[small]));
        out.push(slot, self.across.draw(ID, &[BLUR], BLUR_SCRATCH, &[small]));
        out.push(slot, self.down.draw(ID, &[BLUR_SCRATCH], BLUR, &[small, [1.0; 4]]));
        let color = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Constant,
            dst_factor: wgpu::BlendFactor::OneMinusConstant,
            operation: wgpu::BlendOperation::Add,
        };
        let blend = BlendKey::new(Some(wgpu::BlendState { color, alpha: wgpu::BlendComponent::REPLACE }));
        let state = PassState { blend: [blend; 4], write_mask: [wgpu::ColorWrites::COLOR.bits() as u8, 0, 0, 0], ..screen_state() };
        out.push(slot, StageDesc {
            blend_constant: Some([f64::from(share); 4]),
            ..self.apply.draw_over(ID, &[BLUR], TargetRef::Ldr, &[size_row(size)], state)
        });
    }
}

const RESOLVE_TEXT: &str = r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let color = textureLoad(input0, vec2<i32>(frag.xy), 0).rgb * rows[0].x;
    return vec4<f32>(encode(color), 1.0);
}
";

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

const COMPOSITE_TEXT: &str = r"
@group(1) @binding(0) var scene: texture_2d<f32>;
@group(1) @binding(2) var bloom: texture_2d<f32>;
@group(1) @binding(3) var bloom_sampler: sampler;
@group(1) @binding(4) var old_grade: texture_3d<f32>;
@group(1) @binding(5) var old_grade_sampler: sampler;
@group(1) @binding(6) var grade: texture_3d<f32>;
@group(1) @binding(7) var grade_sampler: sampler;
@group(1) @binding(8) var noise: texture_2d<f32>;

fn grade_color(table: texture_3d<f32>, sample_state: sampler, kind: f32, curve: vec3<f32>) -> vec3<f32> {
    if kind == 1.0 {
        return curve * (15.0 / 16.0);
    }
    if kind == 2.0 {
        let at = curve * (15.0 / 16.0) + vec3<f32>(0.5 / 16.0);
        return textureSampleLevel(table, sample_state, at, 0.0).rgb;
    }
    return curve;
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<f32>(textureDimensions(scene));
    let uv = (frag.xy / size - vec2<f32>(0.5)) * rows[4].y + vec2<f32>(0.5);
    let p = clamp(vec2<i32>(uv * size), vec2<i32>(0), vec2<i32>(size) - vec2<i32>(1));
    let inside = all(uv >= vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0));
    let base = select(vec3<f32>(0.0), textureLoad(scene, p, 0).rgb, inside);
    let light = base + max(textureSampleLevel(bloom, bloom_sampler, uv, 0.0).rgb, vec3<f32>(0.0));
    let hue = mat4x4<f32>(rows[0], rows[1], rows[2], rows[3]);
    var color: vec3<f32>;
    var luma: f32;
    if rows[4].z > 0.0 {
        let raised = pow(max(light * 8.0, vec3<f32>(0.0)), vec3<f32>(rows[4].x));
        color = clamp((vec4<f32>(raised, 1.0) * hue).rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        if any(rows[6].xy != vec2<f32>(0.0)) {
            let noise_size = vec2<f32>(textureDimensions(noise));
            let at = floor(frag.xy + rows[7].xy * noise_size);
            let noise_value = textureLoad(noise, vec2<i32>(at - noise_size * floor(at / noise_size)), 0).b;
            let gain = noise_value * rows[6].xy + rows[6].zw;
            color = clamp(color * gain.x + gain.y, vec3<f32>(0.0), vec3<f32>(1.0));
        }
        luma = dot(color, vec3<f32>(0.299, 0.587, 0.114));
    } else {
        var adjusted = (vec4<f32>(light, 1.0) * hue).rgb;
        let mean = dot(adjusted, vec3<f32>(0.333));
        if mean > 0.0 {
            adjusted *= pow(mean, rows[4].x) / mean;
        }
        let c = clamp(adjusted, vec3<f32>(0.0), vec3<f32>(1.0));
        let curve = 1.5 * c - 0.5 * c * c * c;
        var toned = grade_color(grade, grade_sampler, rows[5].y, curve);
        if rows[5].z < 1.0 {
            let previous = grade_color(old_grade, old_grade_sampler, rows[5].x, curve);
            toned = mix(previous, toned, rows[5].z);
        }
        luma = sqrt(dot(toned, vec3<f32>(0.299, 0.587, 0.114)));
        color = encode(toned);
    }
    return vec4<f32>(color, select(1.0, luma, rows[4].w > 0.0));
}
";

const QUARTER_TEXT: &str = r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    return 0.25 * block_sum(frag.xy / rows[0].xy);
}
";

const APPLY_BLUR_TEXT: &str = r"
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    return bilinear(input0, frag.xy / rows[0].xy);
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::Gpu;
    use crate::render::render_stages::Content;
    use crate::render::screen_postprocess::assert_quad_wgsl;

    #[test]
    fn blur_uses_one_quarter_kernel_and_blends_rgb_only() {
        let blur = ScreenBlur::new();
        blur.passes().into_iter().for_each(ScreenPass::assert_valid);
        let mut stages = StageList::<Halo3Game>::new();
        blur.stages([641, 479], 64.0 / 255.0, Halo3Slot::Visr, &mut stages);
        let stages = stages.finish();
        assert_eq!(stages.len(), 4);
        assert_eq!(stages[0].targets.inputs, [TargetRef::Ldr]);
        assert_eq!(stages[1].targets.inputs, [BLUR]);
        assert_eq!(stages[2].targets.inputs, [BLUR_SCRATCH]);
        assert_eq!(stages[3].targets.inputs, [BLUR]);
        assert_eq!(stages[3].blend_constant, Some([f64::from(64.0f32 / 255.0); 4]));
        assert!(matches!(stages[3].content, Content::Keep));
        assert_eq!(stages[3].state.as_ref().map(|state| state.write_mask[0]), Some(wgpu::ColorWrites::COLOR.bits() as u8));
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
    fn composite_and_studio_programs_validate() {
        assert_quad_wgsl(8, &format!("{SRGB_WGSL}{COMPOSITE_TEXT}"));
        studio_camouflage::passes().into_iter().for_each(ScreenPass::assert_valid);
        ScreenPass::new("halo4 picture scale", 1, 1, ZOOM_TEXT).assert_valid();
    }

    /// Reach's side of the composite raises eight times the light to its gamma
    /// (`convert_to_gamma2_and_apply_color_adjustments`), with no tone curve
    /// and no sRGB encode; Halo 3's side has both (the control).
    #[test]
    fn the_reach_composite_has_no_tone_curve() {
        let (_, after) = COMPOSITE_TEXT.split_once("if rows[4].z > 0.0 {").expect("Reach's side");
        let (reach, halo3) = after.split_once("} else {").expect("Halo 3's side");
        assert!(reach.contains("light * 8.0") && reach.contains("rows[4].x"), "{reach}");
        assert!(!reach.contains("1.5 * c") && !reach.contains("encode("), "{reach}");
        assert!(halo3.contains("1.5 * c - 0.5 * c * c * c") && halo3.contains("encode(toned)"), "{halo3}");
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

    /// The rows of the frame's composite quad.
    fn composite_rows(frame: &crate::render::views::render_view_frame::ViewFrame) -> Arc<[[f32; 4]]> {
        use crate::render::render_stages::{OverrideValue, StageKind};
        let draw = frame.stages.stages.iter().find_map(|stage| match &stage.kind {
            StageKind::Draw(draw) if stage.id == StageId::Composite && draw.entry == SCREEN_QUAD => Some(draw),
            _ => None,
        });
        let overrides = draw.expect("a composite").overrides.as_ref().expect("the composite's rows");
        let rows = overrides.values.iter().find_map(|(_, name, value)| match value {
            OverrideValue::Rows(rows) if *name == "rows" => Some(Arc::clone(rows)),
            _ => None,
        });
        rows.expect("the composite's rows")
    }

    /// The composite of an object opened in Halo 3 carries the screen settings
    /// of its view: the colour matrix by columns, the gamma and the zoom, no
    /// Reach curve, no noise; at rest the identity, a gamma of 1, no zoom. It
    /// reads the bloom the page draws.
    #[test]
    fn the_composite_carries_its_settings() {
        let Some(mut shot) = crate::harness::world_shot::WorldShot::object(GameId::Halo3, (b"bipd", r"objects\characters\masterchief\masterchief")) else { return };
        let input = opening(&shot, GameId::Halo3);
        let frame = shot.frame(&input);
        let rows = composite_rows(&frame);
        let screen = &frame.game.halo3().expect("a Halo 3 view").screen;
        let settings = &screen.sample.settings;
        let matrix = settings.color_matrix();
        for column in 0..4 {
            assert_eq!(rows[column], matrix.map(|row| row[column]), "column {column}");
        }
        assert_eq!(rows[4], [settings.gamma(), settings.view_scale(HALF_LENS), 0.0, if screen.fxaa { 1.0 } else { 0.0 }]);
        assert_eq!(rows[6], [0.0, 0.0, 1.0, 0.0], "Halo 3 has no grain");
        let identity: [[f32; 4]; 4] = std::array::from_fn(|row| std::array::from_fn(|column| if row == column { 1.0 } else { 0.0 }));
        assert_eq!(rows[..4], identity, "the page's view has no screen effect at rest");
        assert_eq!(rows[4][..2], [1.0, 1.0]);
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
        let rows = composite_rows(&frame);
        assert_ne!(rows[6], [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(rows[6], noise.params);
        assert_eq!(rows[7], [noise.offset[0], noise.offset[1], 0.0, 0.0]);
        assert_eq!(rows[4][..3], [reach_composite_gamma(settings.gamma()), settings.view_scale(HALF_LENS), 1.0]);

        let ids: Vec<StageId> = frame.stages.stages.iter().map(|stage| stage.id).collect();
        let at = |wanted: &[StageId]| ids.iter().enumerate().filter(|(_, id)| wanted.contains(*id)).map(|(at, _)| at).collect::<Vec<_>>();
        let composite = at(&[StageId::Composite]);
        assert_eq!(composite.len(), 1, "{ids:?}");
        let composite = composite[0];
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
