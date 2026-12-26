//! The sun glow of Halo CE and Halo 2: the disk and the halo of the sun, drawn
//! over the picture apart from the sprites of its lens flare. Both games make
//! it alike (Halo CE MCC `0x850360`, Halo 2 `0x92E7C0` and `0x952F70`):
//!
//! 1. **Mask.** A square around the sun gets the `rasterizer data` bitmap
//!    `glow` where nothing stands in front of the sun: four times its alpha.
//! 2. **Copy.** The square's part of the mask goes into two small square
//!    targets, the weight of every later step into their alpha.
//! 3. **Blur.** Four times from one of the two to the other, each time the
//!    source at the four diagonal half texels, black outside, multiplied by
//!    the weight that lies in the target.
//! 4. **Glow.** Sixteen squares over the picture, each larger and fainter than
//!    the one before.
//!
//! Every program is the kit's. Halo CE's are `sun_glow_draw.psh` (mask and glow)
//! behind `lens_flare.vsh`, and `sun_glow_convolve.psh` (copy and blur) behind
//! `convolution.vsh`. Halo 2's are the built-in `lens_flare.sun_texture`,
//! `screen.copy`, `lens_flare.sunshine` and `lens_flare.tinted` behind the
//! vertex shaders `lens_flare`, `screen_1_stage`, `convolution` and
//! `lens_flare`.
//!
//! What stands before the sun hides the glow by the mask's depth test. Halo CE
//! asks nothing else of the flare: it draws the glow of each whose test square
//! has a size (`entry+44`, written by MCC Sapien `0x62C810`, read at `0x62CB00`),
//! however many of its samples pass. Halo 2 draws none for a flare that is
//! hidden wholly (`first_seen`).
//!
//! The numbers that differ are [`SunGlowRules`]. The games' ways to find the
//! square and its strength are [`sun_glow_square`] and `halo2_sun`. Halo 2
//! takes the first sun of its sky that is seen.

use std::sync::Arc;

use blam_shade::dxbc::{Library, Role};
use blam_shade::interface::TextureKind;
use blam_shade::shader_library::ShaderSources;
use blam_shade::translate::blob_vertex_halo2::BlobFeed;
use blam_sim::camera::camera_rules::CameraRules;
use blam_sim::effects::effect_world::PartKey;
use blam_sim::effects::lens_flares::{FlareInput, LensFlareDefinition};
use blam_sim::objects::lights_halo1::sun_glow::sun_glow_square;
use blam_sim::render::rasterizer_glow::read_glow;
use blam_sim::render::render_lens_flares::LevelFlare;
use blam_sim::render::render_lens_flares_halo2::{seen_from, sky_flares};
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::DefaultImage;
use blam_sim::render_methods::shader_files::TagShaderFiles;
use blam_tags::game::GameId;
use blam_tags::math::real_math::{dot, minus, unit_unless_tiny};

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_occlusion_queries::{FlareAnswer, FlareWatch};
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, PassState};
use crate::rasterizer::rasterizer_vertex_definitions::screen_quad_layout;
use crate::render::render_flares::ListedFlare;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::{Halo1Slot, Halo2Slot};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_layer_filter::Layer;
use crate::render::render_lens_flares_halo1::CeLevelFlares;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{
    ClearValues, Content, DrawOverrides, OverrideValue, StageDesc, StageKind, TargetDesc, TargetRef, TargetSet,
};
use crate::render::render_view_features::FlaresView;
use crate::render::screen_postprocess::ScreenQuad;
use crate::render::screen_postprocess_halo1::{Tap, blur_taps, built, convolution_rows, kit_pass, over_state, placed, registers, screen_rows};
use crate::render::screen_postprocess_halo2::{
    BlobQuad, BlobRecipe, BlobRows, BlobValues, BlobVertex, H2BlobMaterial, ScreenCoord, ScreenVertex, kit_vertex, screen_vertex,
};
use crate::render::views::game_views::{Halo1Game, Halo1View, Halo1ViewState, Halo2Game, Halo2View, Halo2ViewState};
use crate::render::views::render_view_frame::GameView;
use crate::render_methods::render_method_submit::{DrawContext, EntryName, MaterialPasses, MaterialTexture};
use crate::render_methods::shader_pass::ShaderPass;

// ---------------------------------------------------------------------------
// The games' numbers

/// What the two games do differently, in numbers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SunGlowRules {
    /// Of the two small targets.
    pub side: SunGlowSide,
    /// What every blur but the first is multiplied by.
    pub blur_weight: f32,
    /// Halo 2: the angle that the picture's half field of view is compared
    /// with, and the angle from the middle of the picture at which a sun has no
    /// glow, for a picture as wide as the first. Halo CE's are part of its
    /// square's rule ([`sun_glow_square`]).
    pub fade_degrees: [f32; 2],
    /// The more fog lies over the sky, the weaker the glow.
    pub sky_fog: bool,
    /// Drawn before the bloom takes the picture. Neither game does.
    pub before_bloom: bool,
}

/// How many pixels wide and high the small targets are.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SunGlowSide {
    Fixed(u32),
    /// A share of the picture's height, the fraction dropped.
    OfHeight(f32),
}

impl SunGlowSide {
    fn pixels(self, height: u32) -> u32 {
        match self {
            Self::Fixed(side) => side,
            Self::OfHeight(share) => ((height as f32 * share) as u32).max(1),
        }
    }
}

impl SunGlowRules {
    /// MCC `0x850360`, `0x84FD70`, `0x84F950`.
    pub const HALO1: Self = Self {
        side: SunGlowSide::Fixed(64),
        blur_weight: 0.5,
        fade_degrees: [0.0; 2],
        sky_fog: false,
        before_bloom: false,
    };

    pub const HALO2: Self = Self {
        // MCC Sapien `0xA6C823`: the height times `0x3E088889` (0xF69670),
        // truncated, for both targets.
        side: SunGlowSide::OfHeight(f32::from_bits(0x3E08_8889)),
        blur_weight: 127.0 / 255.0,
        // MCC Sapien `0xAB12D0`; the cosine of the second at `0xAB1814`.
        fade_degrees: [35.0, 45.0],
        sky_fog: true,
        before_bloom: false,
    };

    /// The game's picture rules' glow. `None`: the game draws no such glow.
    pub fn of(game: GameId) -> Option<&'static Self> {
        crate::render::render_rules::RenderRules::of(Some(game)).picture.sun_glow.as_ref()
    }
}

// ---------------------------------------------------------------------------
// The sun in a view

/// The sun whose glow a view shows.
#[derive(Debug, Clone, PartialEq)]
pub struct SunGlowView {
    /// From the eye to the sun, unit length.
    pub direction: [f32; 3],
    /// The square whose part of the mask is blurred, in pixels: left, top,
    /// width, height.
    pub rect: [f32; 4],
    /// Half the square's width and height in pixels, before its sides were
    /// moved to whole ones: what the sixteen squares grow by.
    pub half: [f32; 2],
    /// The sun's reversed depth. Only what is nearer hides it.
    pub depth: f32,
    /// 0 to 1.
    pub strength: f32,
    /// The square's sides on screen, 1 at the picture's edges and y up: left,
    /// bottom, right, top.
    sides: [f32; 4],
    /// Halo CE can draw more than one sun in the same view.
    others: Vec<SunGlowView>,
}

/// Four thirds: the shape of the picture that the games' angles are meant for.
const USUAL_ASPECT: f32 = 4.0 / 3.0;

/// How far from the middle a corner lies that is `across` to the side and `up`
/// above it, both angles in radians: a length on the unit sphere.
fn corner_reach(across: f32, up: f32) -> f32 {
    across.sin().hypot(up.sin())
}

/// The view's size as numbers to divide by.
fn picture_size(view: &View) -> [f32; 2] {
    view.size.map(|side| side.max(1) as f32)
}

fn on_screen([left, bottom, right, top]: [f32; 4]) -> bool {
    left < 1.0 && bottom < 1.0 && right > -1.0 && top > -1.0
}

/// Halo CE's square and strength for the flare `definition` at `input`
/// (`sun_glow_square`), its square turned from the game's pixels, whose centers
/// are whole numbers under Direct3D 9's rule.
fn halo1_sun(definition: &LensFlareDefinition, input: &FlareInput, view: &View) -> Option<SunGlowView> {
    let square = sun_glow_square(definition, input, view)?;
    let [left, top, right, bottom] = square.rect;
    let size = picture_size(view);
    let across = |pixel: f32| (2.0 * pixel - 1.0) / size[0] - 1.0;
    let up = |pixel: f32| 1.0 - (2.0 * pixel - 1.0) / size[1];
    let sides = [across(left), up(bottom), across(right), up(top)];
    (square.fade > 0.0 && on_screen(sides)).then(|| SunGlowView {
        direction: unit_unless_tiny(minus(input.position, view.position)),
        rect: [left, top, right - left, bottom - top],
        half: square.half,
        depth: square.depth.max(0.0),
        strength: square.fade,
        sides,
        others: Vec::new(),
    })
}

/// Half the width of Halo 2's square, world units on the far plane.
const HALO2_HALF_SIZE: f32 = 64.0;

/// Halo 2's square and strength for a sun `to_sun` from the eye, `clear` the
/// share of the sky that no fog covers (`0x952F70`, `0x937170`). The sun is put
/// on the far plane, so everything that was drawn hides it.
fn halo2_sun(to_sun: [f32; 3], clear: f32, view: &View) -> Option<SunGlowView> {
    let direction = unit_unless_tiny(to_sun);
    let ahead = dot(direction, unit_unless_tiny(view.forward));
    let far = CameraRules::HALO2.far?;
    if ahead <= 0.0 {
        return None;
    }
    let sun = std::array::from_fn(|axis| view.position[axis] + direction[axis] * (far / ahead));
    let [x, y, z, w] = view.clip(sun);
    if w <= 0.0 {
        return None;
    }
    let size = picture_size(view);
    // How much of the screen, half of it being 1, a world unit covers at a clip
    // w of 1.
    let focal = [0, 1].map(|axis| view.projection[axis][axis].abs().max(1e-6));
    let center = [x / w, y / w];
    let reach = focal.map(|focal| focal * HALO2_HALF_SIZE / w);
    let sides = [center[0] - reach[0], center[1] - reach[1], center[0] + reach[0], center[1] + reach[1]];
    if !on_screen(sides) {
        return None;
    }
    // Whole pixels, the fraction dropped, from the middle of the picture that
    // is a whole pixel too.
    let middle = view.size.map(|side| (side / 2) as f32);
    let across = |at: f32| (size[0] * at * 0.5 + middle[0]).trunc();
    let down = |at: f32| (size[1] - (size[1] * at * 0.5 + middle[1])).trunc();
    let [left, top, right, bottom] = [across(sides[0]), down(sides[3]), across(sides[2]), down(sides[1])];

    let [reference, gone_at] = SunGlowRules::HALO2.fade_degrees.map(f32::to_radians);
    let half_up = (1.0 / focal[1]).atan();
    let half_across = (half_up.tan() * size[0] / size[1]).atan();
    let [reference_across, reference_up] = halo2_reference(reference);
    // How much farther off the middle the sun counts than it is.
    let narrowing = corner_reach(reference_across, reference_up) / corner_reach(half_across, half_up) * USUAL_ASPECT / (size[0] / size[1]);
    let sine = ahead.min(1.0).acos().sin() * narrowing.min(1.0);
    let gone = gone_at.cos();
    let strength = ((sine.asin().cos() - gone) / (1.0 - gone)).clamp(0.0, 1.0) * clear.clamp(0.0, 1.0);
    (strength > 0.0).then(|| SunGlowView {
        direction,
        rect: [left, top, right - left, bottom - top],
        half: [reach[0] * size[0] * 0.5, reach[1] * size[1] * 0.5],
        depth: (z / w).clamp(0.0, 1.0),
        strength,
        sides,
        others: Vec::new(),
    })
}

/// The half fields of view, across and up, that Halo 2 compares the picture's
/// with: `angle` through the observer's and the render camera's conversions
/// (`0x442A20`, their 0.785 and 0.85), and once more through the first of them.
fn halo2_reference(angle: f32) -> [f32; 2] {
    let up_of = |across: f32| (across.tan() / USUAL_ASPECT).atan() * 0.785;
    let across_of = |up: f32| (up.tan() * USUAL_ASPECT).atan();
    let up = up_of(across_of((up_of(angle).tan() / 0.85).atan()));
    [across_of(up), up]
}

// ---------------------------------------------------------------------------
// The feature

/// The flares of the level that are suns.
enum Suns {
    Halo1 {
        flares: CeLevelFlares,
        /// Places in its `flares`.
        suns: Vec<usize>,
    },
    /// Of its skies' lights.
    Halo2(Vec<LevelFlare>),
}

/// What draws the steps, by game.
enum Programs {
    Halo1(Halo1Programs),
    /// One quad for the five passes: [`MASK_PASS`], [`COPY_PASS`],
    /// [`BLUR_PASSES`] and [`GLOW_PASS`].
    Halo2(BlobQuad),
}

struct Halo1Programs {
    mask: ScreenQuad,
    copy: ScreenQuad,
    /// From the first small target and from the second.
    blurs: [ScreenQuad; 2],
    glow: ScreenQuad,
}

/// The sun glow of a level. It gives no stage while no sun is in view.
pub struct SunGlow {
    rules: &'static SunGlowRules,
    suns: Suns,
    programs: Programs,
}

const MASK_PASS: EntryName = EntryName("sun glow mask");
const COPY_PASS: EntryName = EntryName("sun glow copy");
/// From the first small target and from the second.
const BLUR_PASSES: [EntryName; 2] = [EntryName("sun glow blur, from the first"), EntryName("sun glow blur, from the second")];
const GLOW_PASS: EntryName = EntryName("sun glow");

const MASK: TargetRef = TargetRef::Frame(TargetId::SunGlowMask);
/// The small target that holds the finished glow.
const FIRST: TargetRef = TargetRef::Frame(TargetId::SunGlowBlur);
const SECOND: TargetRef = TargetRef::Frame(TargetId::SunGlowScratch);

impl SunGlow {
    /// `None`: the game has no sun glow, or no sky and no structure of the
    /// level has a sun.
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let (Some(game), Some(level)) = (cx.game, cx.level) else { return Ok(None) };
        let Some(rules) = SunGlowRules::of(game) else { return Ok(None) };
        let mut notes = Vec::new();
        let suns = if game == GameId::HaloCe {
            let flares = CeLevelFlares::load(level, cx.tags, &mut notes);
            let suns: Vec<usize> = (0..flares.flares.len()).filter(|&at| flares.flares[at].flare.definition.flags.sun).collect();
            let carried_sun = cx.effects.runnable().flares.iter().any(|flare| flare.flags.sun);
            (!suns.is_empty() || carried_sun).then_some(Suns::Halo1 { flares, suns })
        } else {
            let mut suns = sky_flares(level, cx.tags, &mut notes);
            suns.retain(|level| level.flare.definition.flags.sun);
            (!suns.is_empty()).then_some(Suns::Halo2(suns))
        };
        notes.into_iter().for_each(|note| cx.note(note));
        let Some(suns) = suns else { return Ok(None) };

        let Some(glow) = read_glow(cx.tags) else {
            cx.note("the globals name no `glow` bitmap, so the sun has no glow".to_owned());
            return Ok(None);
        };
        // CE's glow bitmap is trilinear (`0x756C10`). The intermediate
        // targets still use bilinear sampling.
        let sampler = if game == GameId::HaloCe {
            SamplerState { filter: Filter::Trilinear, ..SamplerState::LINEAR_CLAMP }
        } else {
            SamplerState::LINEAR_CLAMP
        };
        let glow = cx.materials()?.textures.bitmap(cx.tags, Some(&glow.bitmap), DefaultImage::Black, TextureKind::D2, sampler);
        let programs = if game == GameId::HaloCe { halo1_programs(cx, sink, &glow)? } else { halo2_programs(cx, sink, &glow) };
        Ok(programs.map(|programs| Self { rules, suns, programs }))
    }

    /// Halo CE: the flares that are suns, of those the view lists.
    fn halo1(&self, cx: &ViewContext<'_>, drawn: &FlaresView) -> Option<SunGlowView> {
        let Suns::Halo1 { flares, suns } = &self.suns else { return None };
        let view = &cx.input.view;
        let admitted = |key| drawn.draws.iter().any(|draw| draw.key == key);
        let placed = suns.iter().filter_map(|&at| {
            let flare = &flares.flares.get(at)?.flare;
            let input = flares.input(at, view.position, cx.time).filter(|_| admitted(flare.key))?;
            halo1_sun(&flare.definition, &input, view)
        });
        let carried = cx.sim.effects.flares.iter().filter_map(|flare| {
            let definition = &flare.definition;
            let input = &flare.input;
            (definition.flags.sun && admitted(flare.key)).then(|| halo1_sun(definition, input, view))?
        });
        let mut suns = placed.chain(carried);
        let mut first = suns.next()?;
        first.others.extend(suns);
        Some(first)
    }

    /// Halo 2: the first light of the view's sky whose flare is a sun that is
    /// seen (`0x92C920`), and the patches of `drawn` to ask back about.
    fn halo2(&self, cx: &ViewContext<'_>, sky: Option<u16>, clear: f32, drawn: &FlaresView, answers: &mut SunAnswers) -> (Option<SunGlowView>, Vec<FlareWatch>) {
        let (Suns::Halo2(suns), Some(visible)) = (&self.suns, cx.visible) else { return (None, Vec::new()) };
        let view = &cx.input.view;
        let listed = suns.iter().filter(|sun| sun.listing.listed(view, visible, sky)).map(|sun| sun.flare.key);
        let (seen, watches) = first_seen(listed, |flare| patch_of(flare, drawn), answers);
        let sun = seen.and_then(|seen| suns.iter().find(|sun| sun.flare.key == seen));
        (sun.and_then(|sun| Self::halo2_view(sun, clear, view)), watches)
    }

    fn halo2_view(sun: &LevelFlare, clear: f32, view: &View) -> Option<SunGlowView> {
        let input = seen_from(sun, view.position);
        let to_sun = minus(input.position, view.position);
        halo2_sun(to_sun, clear, view)
    }

    /// Only requested in a frame that has a sun in view.
    fn frame_targets(&self, cx: &FrameContext<'_>) -> [TargetDesc; 3] {
        let side = self.rules.side.pixels(cx.input.view.size[1]);
        let small = |id| TargetDesc::sized(id, wgpu::TextureFormat::Rgba8Unorm, [side; 2]);
        [TargetDesc::full(TargetId::SunGlowMask, wgpu::TextureFormat::Rgba8Unorm), small(TargetId::SunGlowBlur), small(TargetId::SunGlowScratch)]
    }

    /// One step into `to`.
    fn stage(&self, view: &View, step: Step, square: &Square, to: TargetRef) -> StageDesc {
        let (id, reads) = match step {
            Step::Mask => (StageId::SunGlowMask, None),
            Step::Copy => (StageId::SunGlowCopy, Some(MASK)),
            Step::Blur { from, .. } => (StageId::SunGlowBlur, Some([FIRST, SECOND][from])),
            Step::Glow(_) => (StageId::SunGlow, Some(FIRST)),
        };
        let targets = TargetSet { color: vec![to], depth: matches!(step, Step::Mask).then_some(TargetRef::Depth), ..TargetSet::default() };
        let side = self.rules.side.pixels(view.size[1]);
        let mut stage = match &self.programs {
            Programs::Halo1(programs) => {
                let quad = match step {
                    Step::Mask => &programs.mask,
                    Step::Copy => &programs.copy,
                    Step::Blur { from, .. } => &programs.blurs[from],
                    Step::Glow(_) => &programs.glow,
                };
                let mut stage = quad.draw(id, view, targets, reads.as_slice(), halo1_registers(step, square, side));
                if let Step::Glow(glow) = step {
                    // The game has it in the vertices' alpha, which
                    // `sun_glow_draw.psh` hands on and the blend multiplies by.
                    stage.blend_constant = Some([f64::from(glow_alpha(square.strength, glow)); 4]);
                }
                stage
            }
            Programs::Halo2(quad) => {
                let entry = match step {
                    Step::Mask => MASK_PASS,
                    Step::Copy => COPY_PASS,
                    Step::Blur { from, .. } => BLUR_PASSES[from],
                    Step::Glow(_) => GLOW_PASS,
                };
                let mut stage = quad.stage(id, entry, view, targets, reads.as_slice());
                if let StageKind::Draw(draw) = &mut stage.kind {
                    let rows = OverrideValue::Rows(halo2_rows(step, square, side).into());
                    draw.overrides = Some(Arc::new(DrawOverrides { values: vec![(None, SUN_ROWS, rows)], ..DrawOverrides::default() }));
                }
                stage
            }
        };
        match step {
            Step::Mask => {
                stage.depth_read_only = true;
                // The game clears the square's alpha alone, its picture being
                // the target (`sun_glow_draw.psh`'s `clear_alpha`).
                stage.clear = Some(ClearValues { color: Some([0.0; 4]), depth: None, stencil: None });
            }
            Step::Copy => stage.content = Content::Overwrite,
            // Each is weighted by the alpha that its target holds since the
            // copy, so it does not overwrite.
            Step::Blur { .. } | Step::Glow(_) => {}
        }
        stage
    }

    fn frame_stages(&self, view: &View, square: &Square) -> Vec<StageDesc> {
        let mut stages = vec![self.stage(view, Step::Mask, square, MASK)];
        stages.extend([FIRST, SECOND].map(|to| self.stage(view, Step::Copy, square, to)));
        let after = self.rules.blur_weight;
        for (from, weight) in [(0, 1.0), (1, after), (0, after), (1, after)] {
            stages.push(self.stage(view, Step::Blur { from, weight }, square, [SECOND, FIRST][from]));
        }
        stages.extend((0..GLOWS).map(|glow| self.stage(view, Step::Glow(glow), square, TargetRef::Ldr)));
        stages
    }

    fn stages_of(&self, cx: &FrameContext<'_>) -> Vec<StageDesc> {
        let Some(sun) = sun_of(cx.game) else {
            return Vec::new();
        };
        let view = &cx.input.view;
        std::iter::once(sun).chain(&sun.others).flat_map(|sun| self.frame_stages(view, &Square::of(sun, view))).collect()
    }

    /// Every pass of the glow, whether or not the opening camera sees a sun:
    /// turning toward it would otherwise wait for its pipelines.
    fn warm_stages_of(&self, cx: &FrameContext<'_>) -> Vec<StageDesc> {
        self.frame_stages(&cx.input.view, &Square::default())
    }
}

impl LayerOutput for SunGlow {
    fn rebase(&mut self, at: SceneBase) {
        match &mut self.programs {
            Programs::Halo1(Halo1Programs { mask, copy, blurs, glow }) => {
                for quad in [mask, copy, glow].into_iter().chain(blurs) {
                    quad.rebase(at);
                }
            }
            Programs::Halo2(quad) => quad.rebase(at),
        }
    }
}

impl FrameFeature<Halo1Game> for SunGlow {
    fn view(&self, cx: &ViewContext<'_>, _state: &mut Halo1ViewState, out: &mut Halo1View) {
        out.flares.sun = self.halo1(cx, &out.flares.flares);
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        // A warm frame (all clusters) asks for the glow wherever the sun is.
        if cx.input.all_clusters || sun_of(cx.game).is_some() {
            out.extend(self.frame_targets(cx));
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        self.stages_of(cx).into_iter().for_each(|stage| out.push(Halo1Slot::SunGlow, stage));
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        self.warm_stages_of(cx).into_iter().for_each(|stage| out.push(Halo1Slot::SunGlow, stage));
    }
}

impl FrameFeature<Halo2Game> for SunGlow {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo2ViewState, out: &mut Halo2View) {
        let clear = if self.rules.sky_fog { 1.0 - out.fog.sky_alpha } else { 1.0 };
        (out.flares.sun, out.flares.flares.watches) = self.halo2(cx, out.sky, clear, &out.flares.flares, &mut state.suns);
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        // A warm frame (all clusters) asks for the glow wherever the sun is.
        if cx.input.all_clusters || sun_of(cx.game).is_some() {
            out.extend(self.frame_targets(cx));
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        self.stages_of(cx).into_iter().for_each(|stage| out.push(Halo2Slot::SunGlow, stage));
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        self.warm_stages_of(cx).into_iter().for_each(|stage| out.push(Halo2Slot::SunGlow, stage));
    }
}

fn sun_of(game: &GameView) -> Option<&SunGlowView> {
    match game {
        GameView::Halo1(view) => view.flares.sun.as_ref(),
        GameView::Halo2(view) => view.flares.sun.as_ref(),
        GameView::Halo3(_) | GameView::Reach(_) | GameView::Halo4(_) => None,
    }
}

// ---------------------------------------------------------------------------
// Whether Halo 2's sun is seen

/// What a view knows of the flares of Halo 2's suns: the answers of the frames
/// before, and those still on their way.
#[derive(Debug, Default)]
pub(crate) struct SunAnswers(Vec<(PartKey, Arc<FlareAnswer>)>);

impl SunAnswers {
    fn of(&mut self, flare: PartKey) -> Arc<FlareAnswer> {
        if let Some((_, answer)) = self.0.iter().find(|(key, _)| *key == flare) {
            return Arc::clone(answer);
        }
        let answer = Arc::default();
        self.0.push((flare, Arc::clone(&answer)));
        answer
    }

    /// The answers as they are, for a picture of one frame. What its own
    /// frames count does not come back to this view.
    pub(crate) fn held(&self) -> Self {
        Self(self.0.iter().map(|(key, answer)| (*key, Arc::new(answer.held()))).collect())
    }
}

/// The first of `suns` that is seen, and what the frame asks about all of them.
/// Halo 2 lists a sun where it draws its flare, past the test that leaves out a
/// flare whose shown share is 0 (MCC Sapien `0xA98030`), so a hidden one has no
/// glow. The share is the one that earlier frames counted (`0xAA2760`). A flare
/// without a `patch` is not tested; one that was never counted passes as seen.
fn first_seen(suns: impl IntoIterator<Item = PartKey>, patch: impl Fn(PartKey) -> Option<u32>, answers: &mut SunAnswers) -> (Option<PartKey>, Vec<FlareWatch>) {
    let mut watches = Vec::new();
    let mut first = None;
    for sun in suns {
        let seen = patch(sun).is_none_or(|patch| {
            let answer = answers.of(sun);
            let known = answer.seen();
            watches.push(FlareWatch { patch, answer, known: known.is_some() });
            known.unwrap_or(true)
        });
        if seen {
            first = first.or(Some(sun));
        }
    }
    // One that is asked about again starts anew, as the game's does.
    answers.0.retain(|(_, answer)| watches.iter().any(|watch| Arc::ptr_eq(&watch.answer, answer)));
    (first, watches)
}

/// The outer patch of `flare`. The counter numbers patches in draw order even
/// when a flare has no drawable reflections.
fn patch_of(flare: PartKey, flares: &FlaresView) -> Option<u32> {
    let mut patch = 0;
    for draw in &flares.draws {
        if draw.key == flare {
            return draw.patches[0].is_some().then_some(patch);
        }
        patch += draw.patches.iter().flatten().count() as u32;
    }
    None
}

// ---------------------------------------------------------------------------
// One sun's numbers

/// How many squares the glow is made of.
const GLOWS: u32 = 16;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Step {
    Mask,
    /// The square's part of the mask into a small target.
    Copy,
    /// Out of the first (0) or the second (1) small target into the other.
    Blur { from: usize, weight: f32 },
    /// One of the sixteen squares.
    Glow(u32),
}

/// A sun's square as the shaders have it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Square {
    /// On the screen, 1 at the picture's edges and y up: left, bottom, right,
    /// top.
    sides: [f32; 4],
    /// Half its width and height in the same measure.
    half: [f32; 2],
    /// Its part of the picture, 0 to 1 and down from the top: left, top, width,
    /// height.
    share: [f32; 4],
    depth: f32,
    strength: f32,
}

impl Square {
    fn of(sun: &SunGlowView, view: &View) -> Self {
        let [width, height] = picture_size(view);
        let [left, top, across, down] = sun.rect;
        Self {
            sides: sun.sides,
            half: [2.0 * sun.half[0] / width, 2.0 * sun.half[1] / height],
            share: [left / width, top / height, across / width, down / height],
            depth: sun.depth,
            strength: sun.strength,
        }
    }

    /// The sides of square `glow` of the sixteen: `(80 glow / 16 - 4) / 32` of
    /// its half size farther out on each side.
    fn grown(&self, glow: u32) -> [f32; 4] {
        let grow = (glow as f32 * 5.0 - 4.0) * 0.03125;
        let [left, bottom, right, top] = self.sides;
        let [across, up] = self.half.map(|half| half * grow);
        [left - across, bottom - up, right + across, top + up]
    }
}

/// The alpha of square `glow` of the sixteen, a byte with the fraction dropped.
fn glow_alpha(strength: f32, glow: u32) -> f32 {
    ((strength / (glow as f32 + 1.0)).clamp(0.0, 1.0) * 255.0).trunc() / 255.0
}

/// Into color alone; alpha keeps what the target has.
fn blended(source: wgpu::BlendFactor, target: wgpu::BlendFactor) -> PassState {
    let add = |src_factor, dst_factor| wgpu::BlendComponent { src_factor, dst_factor, operation: wgpu::BlendOperation::Add };
    let blend = wgpu::BlendState { color: add(source, target), alpha: add(wgpu::BlendFactor::Zero, wgpu::BlendFactor::One) };
    PassState { blend: [BlendKey::new(Some(blend)); 4], write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4], ..over_state() }
}

fn blur_state() -> PassState {
    blended(wgpu::BlendFactor::DstAlpha, wgpu::BlendFactor::Zero)
}

/// `channels` where nothing nearer than the sun was drawn.
fn mask_state(channels: wgpu::ColorWrites) -> PassState {
    PassState { depth_compare: CompareKey::new(wgpu::CompareFunction::GreaterEqual), write_mask: [channels.bits() as u8; 4], ..over_state() }
}

/// What the blurs read: the four diagonal half texels, black outside.
fn blurred(source: usize) -> MaterialTexture {
    let border = SamplerState { address: [wgpu::AddressMode::ClampToBorder; 3], border: Some([0.0; 4]), ..SamplerState::LINEAR_CLAMP };
    MaterialTexture::frame([FIRST, SECOND][source], border)
}

// ---------------------------------------------------------------------------
// Halo CE's programs

const DRAW_FILE: &str = "shaders\\fx\\sun_glow_draw.psh";
const CONVOLVE_FILE: &str = "shaders\\fx\\sun_glow_convolve.psh";
const BLUR_TAPS: [&str; 4] = ["s0", "s1", "s2", "s3"];

/// `None`: the kit lacks a shader, and the user was told.
fn halo1_programs(cx: &LoadCx<'_>, sink: &mut SceneSink, glow: &MaterialTexture) -> Result<Option<Programs>, LoadError> {
    let Some(mask) = kit_pass(cx, "lens_flare.vsh", DRAW_FILE, "main_T0_P2")? else { return Ok(None) };
    let Some(copy) = kit_pass(cx, "convolution.vsh", CONVOLVE_FILE, "main_T0_P0")? else { return Ok(None) };
    let Some(first) = kit_pass(cx, "convolution.vsh", CONVOLVE_FILE, "main_T0_P1")? else { return Ok(None) };
    let Some(second) = kit_pass(cx, "convolution.vsh", CONVOLVE_FILE, "main_T0_P1")? else { return Ok(None) };
    let Some(squares) = kit_pass(cx, "lens_flare.vsh", DRAW_FILE, "main_T0_P0")? else { return Ok(None) };

    let mask = mask.entry(MASK_PASS).state(mask_state(wgpu::ColorWrites::ALPHA)).texture("s0", glow.clone());
    let copy = copy.entry(COPY_PASS).texture("s0", MaterialTexture::frame(MASK, SamplerState::LINEAR_CLAMP)).texture("s1", glow.clone());
    let blur = |pass: ShaderPass, source: usize| {
        let pass = pass.entry(BLUR_PASSES[source]).state(blur_state());
        BLUR_TAPS.into_iter().fold(pass, |pass, name| pass.texture(name, blurred(source)))
    };
    let squares = squares
        .entry(GLOW_PASS)
        .state(blended(wgpu::BlendFactor::Constant, wgpu::BlendFactor::One))
        .texture("s0", MaterialTexture::frame(FIRST, SamplerState::LINEAR_CLAMP));
    let made = [mask, copy, blur(first, 0), blur(second, 1), squares].map(|pass| built(cx, pass));
    let [Some(mask), Some(copy), Some(first), Some(second), Some(squares)] = made else { return Ok(None) };

    Ok(Some(Programs::Halo1(Halo1Programs {
        mask: placed(sink, MASK_PASS, Layer::Flares, mask, false),
        copy: placed(sink, COPY_PASS, Layer::Flares, copy, false),
        blurs: [placed(sink, BLUR_PASSES[0], Layer::Flares, first, false), placed(sink, BLUR_PASSES[1], Layer::Flares, second, false)],
        glow: placed(sink, GLOW_PASS, Layer::Flares, squares, true),
    })))
}

fn halo1_registers(step: Step, square: &Square, side: u32) -> DrawOverrides {
    match step {
        Step::Mask => registers(&screen_rows(square.sides, square.depth), &[]),
        Step::Copy => {
            let [left, top, across, down] = square.share;
            let mask = Tap { scale: [across, down], offset: [left, top] }.rows_up();
            registers(&convolution_rows([mask, Tap::WHOLE, Tap::WHOLE, Tap::WHOLE].map(Tap::rows)), &[])
        }
        Step::Blur { weight, .. } => registers(&convolution_rows(blur_taps(side)), &[[0.0, 0.0, 0.0, weight]]),
        Step::Glow(glow) => registers(&screen_rows(square.grown(glow), square.depth), &[]),
    }
}

// ---------------------------------------------------------------------------
// Halo 2's programs

/// The name of a stage's [`halo2_rows`].
const SUN_ROWS: &str = "sun";

/// The square's corners as the game writes them, rows 0 and 1 of
/// [`halo2_rows`]. The mask has the bitmap head down (`0x952F70`) and all else
/// is read from targets of ours, whose rows run from the bottom of the picture
/// up, so every coordinate is the corner's own.
const SQUARE_FEED: BlobFeed<'static> = BlobFeed {
    attributes: &[("POSITION0", 0)],
    rows: 2,
    buffer: false,
    functions: "",
    code: "",
    inputs: &[
        ("POSITION0", "vec4(mix(feed_rows[0].xy, feed_rows[0].zw, mesh_POSITION0.xy), feed_rows[1].x, 1.0)"),
        ("TEXCOORD0", "vec4(mesh_POSITION0.xy, 0.0, 1.0)"),
        ("COLOR0", "vec4(1.0, 1.0, 1.0, feed_rows[1].y)"),
    ],
    registers: &[],
};

/// Row 0 the square's sides or, for the copy, its part of the mask (left, `v` of
/// its bottom, width, height), row 1 depth and vertex alpha, then the eight rows
/// from c18 on that `convolution` reads.
fn halo2_rows(step: Step, square: &Square, side: u32) -> [[f32; 4]; 10] {
    const WHOLE: [f32; 4] = [-1.0, -1.0, 1.0, 1.0];
    let [left, top, across, down] = square.share;
    let (place, depth, alpha) = match step {
        Step::Mask => (square.sides, square.depth, 1.0),
        Step::Copy => ([left, 1.0 - top - down, across, down], 0.0, 1.0),
        Step::Blur { weight, .. } => (WHOLE, 0.0, weight),
        Step::Glow(glow) => (square.grown(glow), square.depth, glow_alpha(square.strength, glow)),
    };
    let mut rows = [[0.0; 4]; 10];
    rows[0] = place;
    rows[1] = [depth, alpha, 0.0, 0.0];
    let half = 0.5 / side.max(1) as f32;
    for (rows, [across, up]) in rows[2..].as_chunks_mut::<2>().0.iter_mut().zip([[-half, -half], [half, half], [-half, half], [half, -half]]) {
        *rows = [[1.0, 0.0, 0.0, across], [0.0, 1.0, 0.0, up]];
    }
    rows
}

fn rows_of<'a>(draw: &DrawContext<'a>) -> &'a [[f32; 4]] {
    match draw.overrides.and_then(|overrides| overrides.values.first()) {
        Some((_, _, OverrideValue::Rows(rows))) => rows,
        _ => &[],
    }
}

/// `None`: the kit lacks a shader, and the user was told.
fn halo2_programs(cx: &LoadCx<'_>, sink: &mut SceneSink, glow: &MaterialTexture) -> Option<Programs> {
    let library = H2BlobMaterial::library(cx)?;
    match halo2_passes(&library, &*TagShaderFiles::new(cx.tags), glow) {
        Ok(passes) => Some(Programs::Halo2(BlobQuad::new(sink, Layer::Flares, passes))),
        Err(why) => {
            cx.note(format!("the sun has no glow: {why}"));
            None
        }
    }
}

fn halo2_passes(library: &Library, sources: &dyn ShaderSources, glow: &MaterialTexture) -> Result<Vec<Arc<dyn MaterialPasses>>, String> {
    let square = kit_vertex(sources, "lens_flare", &SQUARE_FEED)?;
    let convolution = kit_vertex(sources, "convolution", &SQUARE_FEED)?;
    let screen = screen_vertex(sources, 1)?;
    let placed: BlobValues = Arc::new(|draw: &DrawContext<'_>, out: &mut BlobRows<'_>| {
        if let Some((feed, taps)) = rows_of(draw).split_at_checked(2) {
            out.vertex(0, feed);
            out.register(18, taps);
        }
    });
    let copied: BlobValues = Arc::new(|draw: &DrawContext<'_>, out: &mut BlobRows<'_>| {
        let Some(&[left, bottom, across, up]) = rows_of(draw).first() else { return };
        let mut vertex = ScreenVertex::default();
        vertex.coords[0] = ScreenCoord { a: [across, 0.0, 0.0], b: [0.0, up, 0.0], k: [left, bottom, 0.0] };
        out.screen(&vertex);
    });
    let layout = screen_quad_layout().id();
    let pass = |entry, role, vertex: BlobVertex<'_>, state, texture: MaterialTexture, values: &BlobValues| -> Result<Arc<dyn MaterialPasses>, String> {
        let recipe = BlobRecipe { entry, vertex, state, blend_constant: None, texture: &|_| texture.clone(), constants: &[], values: Arc::clone(values) };
        let made: Arc<dyn MaterialPasses> = H2BlobMaterial::new(library, role, recipe)?;
        Ok(made)
    };
    let target = |target| MaterialTexture::frame(target, SamplerState::LINEAR_CLAMP);
    let on_square = || BlobVertex::Kit { shader: &square, layout };
    let mut passes = vec![
        pass(MASK_PASS, Role::LensFlareSunTexture, on_square(), mask_state(wgpu::ColorWrites::ALL), glow.clone(), &placed)?,
        pass(COPY_PASS, Role::ScreenCopy, BlobVertex::Screen(&screen), over_state(), target(MASK), &copied)?,
    ];
    for (source, entry) in BLUR_PASSES.into_iter().enumerate() {
        let vertex = BlobVertex::Kit { shader: &convolution, layout };
        passes.push(pass(entry, Role::LensFlareSunshine, vertex, blur_state(), blurred(source), &placed)?);
    }
    let added = blended(wgpu::BlendFactor::SrcAlpha, wgpu::BlendFactor::One);
    passes.push(pass(GLOW_PASS, Role::LensFlareTinted, on_square(), added, target(FIRST), &placed)?);
    Ok(passes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::effects::lens_flares::{FlareRules, OcclusionSize};
    use blam_sim::render::render_view::{look_along, reversed_projection};

    use crate::render::screen_postprocess_halo1::assert_kit_pass;

    fn view(rules: &CameraRules) -> View {
        let forward = [1.0, 0.0, 0.0];
        View {
            view: look_along([0.0; 3], forward, [0.0, 0.0, 1.0]),
            projection: reversed_projection(1.0, 640.0 / 480.0, rules.near, rules.far),
            size: [640, 480],
            forward,
            ..View::default()
        }
    }

    /// Off the view's axis, to the side.
    fn toward(degrees: f32) -> [f32; 3] {
        [degrees.to_radians().cos(), degrees.to_radians().sin(), 0.0]
    }

    fn sky_flare(direction: [f32; 3]) -> FlareInput {
        FlareInput {
            position: direction.map(|axis| axis * 1023.875),
            forward: direction.map(|axis| -axis),
            up: [0.0, 0.0, 1.0],
            color: [1.0; 3],
            scale: 1.0,
            age: 0.0,
            light_scale: 1.0,
        }
    }

    fn sun() -> LensFlareDefinition {
        let mut sun = LensFlareDefinition::bare(&FlareRules::HALO1, Vec::new());
        sun.occlusion.size = OcclusionSize::Radius(50.0);
        sun
    }

    /// Straight ahead both games' squares lie in the middle, a pixel at most
    /// beside it, at full strength; behind the eye there is none.
    #[test]
    fn a_sun_ahead_is_in_the_middle_at_full_strength() {
        let ahead = [1.0, 0.0, 0.0];
        let halo1 = halo1_sun(&sun(), &sky_flare(ahead), &view(&CameraRules::HALO1)).expect("in view");
        let halo2 = halo2_sun(ahead, 1.0, &view(&CameraRules::HALO2)).expect("in view");
        for sun in [&halo1, &halo2] {
            let [left, top, width, height] = sun.rect;
            assert!((left + width * 0.5 - 320.0).abs() <= 1.0 && (top + height * 0.5 - 240.0).abs() <= 1.0, "{sun:?}");
            assert!((width - 2.0 * sun.half[0]).abs() <= 1.0 && (height - 2.0 * sun.half[1]).abs() <= 1.0, "{sun:?}");
            assert!((sun.strength - 1.0).abs() < 1e-5, "{sun:?}");
        }
        // The far plane; Halo CE's sun stands before it.
        assert!(halo2.depth < 1e-6 && halo1.depth > 0.0);
        assert_eq!(halo1_sun(&sun(), &sky_flare([-1.0, 0.0, 0.0]), &view(&CameraRules::HALO1)), None);
        assert_eq!(halo2_sun([-1.0, 0.0, 0.0], 1.0, &view(&CameraRules::HALO2)), None);
        assert_eq!(halo2_sun(ahead, 0.0, &view(&CameraRules::HALO2)), None);
    }

    /// The fade goes by the angle; fog takes its share in Halo 2.
    #[test]
    fn the_glow_fades_off_the_middle_and_in_fog() {
        let strengths = |of: &dyn Fn([f32; 3]) -> Option<SunGlowView>| [0.0, 10.0, 20.0].map(|angle| of(toward(angle)).map_or(0.0, |sun| sun.strength));
        let (first, second) = (view(&CameraRules::HALO1), view(&CameraRules::HALO2));
        for [ahead, near, far] in [strengths(&|to| halo1_sun(&sun(), &sky_flare(to), &first)), strengths(&|to| halo2_sun(to, 1.0, &second))] {
            assert!(ahead > near && near > far && far > 0.0, "{ahead} {near} {far}");
        }
        let foggy = halo2_sun(toward(0.0), 0.25, &second).expect("in view");
        assert!((foggy.strength - 0.25).abs() < 1e-5);
    }

    /// Halo 2 compares the picture's half fields of view with those 35 degrees
    /// make (MCC Sapien `0xAB12D0`, `0x7FA7D7`), and a sun 45 degrees off the
    /// middle has no glow (the cosine at `0xAB1814`). In a picture as wide as
    /// that reference the sun counts as far off as it is, so 20 degrees off
    /// the glow is `(cos 20° - cos 45°) / (1 - cos 45°)`.
    #[test]
    fn halo_2s_glow_fades_by_35_and_45_degrees() {
        assert_eq!(SunGlowRules::HALO2.fade_degrees, [35.0, 45.0]);
        let [_, up] = halo2_reference(35.0_f32.to_radians());
        let forward = [1.0, 0.0, 0.0];
        let reference = View {
            view: look_along([0.0; 3], forward, [0.0, 0.0, 1.0]),
            projection: reversed_projection(2.0 * up, USUAL_ASPECT, CameraRules::HALO2.near, CameraRules::HALO2.far),
            size: [640, 480],
            forward,
            ..View::default()
        };
        let strength = |degrees: f32| halo2_sun(toward(degrees), 1.0, &reference).map_or(0.0, |sun| sun.strength);
        let gone = 45.0_f32.to_radians().cos();
        let expected = (20.0_f32.to_radians().cos() - gone) / (1.0 - gone);
        assert!((strength(20.0) - expected).abs() < 1e-4, "{} {expected}", strength(20.0));
        assert!((strength(0.0) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn a_glow_is_a_byte_with_the_fraction_dropped() {
        assert_eq!(glow_alpha(1.0, 0), 1.0);
        assert_eq!(glow_alpha(1.0, 1), 127.0 / 255.0);
        assert_eq!(glow_alpha(1.0, 15), 15.0 / 255.0);
    }

    #[test]
    fn the_small_targets_follow_the_height_in_halo_2_alone() {
        assert_eq!([480, 1080].map(|height| SunGlowRules::HALO1.side.pixels(height)), [64, 64]);
        assert_eq!([480, 1080].map(|height| SunGlowRules::HALO2.side.pixels(height)), [64, 144]);
    }

    /// The names that the passes set, in the kit's own files.
    #[test]
    fn halo_ces_shaders_have_what_the_passes_set() {
        assert_kit_pass("lens_flare.vsh", DRAW_FILE, "main_T0_P2", 0, &["s0"]);
        assert_kit_pass("lens_flare.vsh", DRAW_FILE, "main_T0_P0", 0, &["s0"]);
        assert_kit_pass("convolution.vsh", CONVOLVE_FILE, "main_T0_P0", 0, &["s0", "s1"]);
        assert_kit_pass("convolution.vsh", CONVOLVE_FILE, "main_T0_P1", 1, &BLUR_TAPS);
    }

    /// The five passes of Halo 2 are made from the kit's tags and executable.
    #[test]
    fn halo_2s_shaders_make_the_passes() {
        let Some(kit) = blam_sim::tag_files::test_kits::kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let Some(folder) = tags.kit().kit_folder().filter(|folder| folder.join("halo2_tag_test.exe").is_file()) else { return };
        let library = blam_shade::dxbc::scan::cached(folder);
        let made = halo2_passes(&library, &*TagShaderFiles::new(&tags), &blurred(0)).unwrap_or_else(|why| panic!("{why}"));
        assert_eq!(made.len(), 5);
    }

    fn feature(game: GameId) -> SunGlow {
        let quad = |slot, entry| ScreenQuad::placed(slot, entry);
        if game == GameId::Halo2 {
            let quad = BlobQuad::new(&mut SceneSink::default(), Layer::Flares, Vec::new());
            return SunGlow { rules: &SunGlowRules::HALO2, suns: Suns::Halo2(Vec::new()), programs: Programs::Halo2(quad) };
        }
        let programs = Programs::Halo1(Halo1Programs {
            mask: quad(0, MASK_PASS),
            copy: quad(1, COPY_PASS),
            blurs: [quad(2, BLUR_PASSES[0]), quad(3, BLUR_PASSES[1])],
            glow: quad(4, GLOW_PASS),
        });
        SunGlow { rules: &SunGlowRules::HALO1, suns: Suns::Halo2(Vec::new()), programs }
    }

    fn entry_of(stage: &StageDesc) -> EntryName {
        match &stage.kind {
            StageKind::Draw(draw) => draw.entry,
            _ => panic!("{:?} draws no quad", stage.id),
        }
    }

    fn reads_of(stage: &StageDesc) -> Vec<TargetRef> {
        stage.reads.iter().map(|&(target, _)| target).collect()
    }

    /// Both games (Halo CE `0x850360`, Halo 2 `0x92E7C0`): the mask starts
    /// cleared and tests the picture's depth; the copy fills both small
    /// targets; the blur goes from the first to the second and back twice,
    /// so the glow reads the first. Nothing else touches the mask.
    #[test]
    fn the_mask_starts_cleared_and_the_blur_ping_pongs() {
        let view = view(&CameraRules::HALO2);
        for game in [GameId::HaloCe, GameId::Halo2] {
            let mut stages = feature(game).frame_stages(&view, &Square::default());
            let mask = stages.remove(0);
            assert_eq!((mask.id, entry_of(&mask)), (StageId::SunGlowMask, MASK_PASS));
            assert_eq!(mask.clear.and_then(|clear| clear.color), Some([0.0; 4]), "the mask starts cleared");
            assert_eq!((mask.targets.color.as_slice(), mask.targets.depth, mask.depth_read_only), (&[MASK][..], Some(TargetRef::Depth), true));
            let ids: Vec<StageId> = stages.iter().map(|stage| stage.id).collect();
            assert_eq!(ids[..6], [[StageId::SunGlowCopy; 2].as_slice(), &[StageId::SunGlowBlur; 4]].concat());
            assert_eq!(ids[6..], [StageId::SunGlow; 16]);
            assert_eq!(stages[..2].iter().map(|stage| (stage.targets.color[0], reads_of(stage))).collect::<Vec<_>>(), [(FIRST, vec![MASK]), (SECOND, vec![MASK])]);
            let blurs = &stages[2..6];
            assert_eq!(blurs.iter().map(|stage| stage.targets.color[0]).collect::<Vec<_>>(), [SECOND, FIRST, SECOND, FIRST]);
            assert_eq!(blurs.iter().map(reads_of).collect::<Vec<_>>(), [vec![FIRST], vec![SECOND], vec![FIRST], vec![SECOND]]);
            assert_eq!(blurs.iter().map(entry_of).collect::<Vec<_>>(), [BLUR_PASSES[0], BLUR_PASSES[1], BLUR_PASSES[0], BLUR_PASSES[1]]);
            assert!(stages[6..].iter().all(|stage| stage.targets.color == [TargetRef::Ldr] && reads_of(stage) == [FIRST] && entry_of(stage) == GLOW_PASS));
        }
    }

    /// Halo 2 lists no sun whose flare shows a share of 0 (MCC Sapien
    /// `0xA98030`): the next one that is seen has the glow. One that no frame
    /// has counted yet, or that has no patch to count, passes as seen.
    #[test]
    fn a_hidden_flare_of_halo_2_is_no_sun() {
        let key = |slot| PartKey { run: u32::MAX, slot };
        let suns = [key(0), key(1)];
        let patch = |flare: PartKey| Some(flare.slot + 4);
        let mut answers = SunAnswers::default();

        let (first, watches) = first_seen(suns, patch, &mut answers);
        assert_eq!(first, Some(key(0)), "not counted yet");
        assert_eq!(watches.iter().map(|watch| (watch.patch, watch.known)).collect::<Vec<_>>(), [(4, false), (5, false)]);

        watches[0].answer.give(0.0);
        watches[1].answer.give(1.0 / 255.0);
        let (first, watches) = first_seen(suns, patch, &mut answers);
        assert_eq!(first, Some(key(1)), "the least share is seen, none is not");
        assert!(watches.iter().all(|watch| watch.known), "a hidden sun is still asked about");

        // A picture of one frame starts with the answers and keeps its own.
        let mut still = answers.held();
        let (first, of_still) = first_seen(suns, patch, &mut still);
        assert_eq!(first, Some(key(1)));
        of_still[0].answer.give(1.0);
        watches[1].answer.give(0.0);
        assert_eq!(first_seen(suns, patch, &mut answers).0, None, "both are hidden");
        assert_eq!(first_seen(suns, |_| None, &mut answers).0, Some(key(0)), "a flare without a test is never hidden");
        assert_eq!(first_seen(suns, patch, &mut answers).0, Some(key(0)), "one that was away is counted anew");
    }

    /// Halo CE `0x850360`, Halo 2 `0x952F70`: the first square is an eighth of
    /// the half size smaller, the last `71 / 32` of it larger, on each side.
    #[test]
    fn the_sixteen_squares_grow_by_the_half_size() {
        let square = Square { sides: [-0.5, -0.25, 0.5, 0.25], half: [0.5, 0.25], ..Square::default() };
        assert_eq!(square.grown(0), [-0.4375, -0.21875, 0.4375, 0.21875]);
        assert_eq!(square.grown(15), [-1.609_375, -0.804_687_5, 1.609_375, 0.804_687_5]);
    }

    /// The square's part of the mask, whose first row is the picture's bottom:
    /// both games' copies read the same place for the same row of the target.
    #[test]
    fn both_copies_read_the_square_from_the_bottom_up() {
        let square = Square { share: [0.25, 0.125, 0.5, 0.25], ..Square::default() };
        let [left, bottom, across, up] = halo2_rows(Step::Copy, &square, 64)[0];
        assert_eq!([left, bottom, across, up], [0.25, 0.625, 0.5, 0.25]);
        let halo1 = halo1_registers(Step::Copy, &square, 64);
        let Some((_, _, OverrideValue::Rows(rows))) = halo1.values.first() else { panic!("the vertex registers") };
        // The bottom corner of Halo CE's quad has v 1.
        let at = |[x, y, _, w]: [f32; 4], [u, v]: [f32; 2]| x * u + y * v + w;
        assert_eq!([at(rows[0], [0.0, 1.0]), at(rows[1], [0.0, 1.0])], [left, bottom]);
        assert_eq!([at(rows[0], [1.0, 0.0]), at(rows[1], [1.0, 0.0])], [left + across, bottom + up]);
    }

    /// On kit levels: a camera that looks at a sun gets the glow's chain
    /// whole, Halo CE's after the lens flares and Halo 2's after the bloom,
    /// and the glow brightens the picture, also with the sun off the middle.
    /// The controls: the mask's draw left out (nothing passes the depth, as
    /// behind a wall) changes nothing; turned away, there is no chain.
    mod kit {
        use std::sync::Arc;

        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::game::game_rules::GameRules;
        use blam_sim::scenario::scenario_zone_sets::BspSelection;
        use blam_sim::structures::cluster_partitions::engine_point;
        use blam_tags::game::GameId;

        use super::super::SunGlowView;
        use crate::harness::gates::compare;
        use crate::harness::world_shot::WorldShot;
        use crate::render::render_frame_ids::StageId;
        use crate::render::render_stages::StageView;
        use crate::render::render_visibility::VisibleSet;
        use crate::render::views::render_view_frame::{GameView, ViewInput};

        const SIZE: [u32; 2] = [640, 360];
        const LSB: f32 = 1.0 / 255.0;
        const GLOW: [StageId; 4] = [StageId::SunGlowMask, StageId::SunGlowCopy, StageId::SunGlowBlur, StageId::SunGlow];

        fn sun(game: &GameView) -> Option<&SunGlowView> {
            match game {
                GameView::Halo1(view) => view.flares.sun.as_ref(),
                GameView::Halo2(view) => view.flares.sun.as_ref(),
                GameView::Halo3(_) | GameView::Reach(_) | GameView::Halo4(_) => None,
            }
        }

        fn input(shot: &WorldShot, game: GameId, position: [f32; 3], yaw: f32, pitch: f32) -> ViewInput {
            let camera = FlyingCamera { position: engine_point(position), yaw, pitch, ..FlyingCamera::default() };
            shot.input(camera.view(GameRules::of(Some(game)).camera, SIZE))
        }

        fn brightness(pixels: &[u8]) -> u64 {
            pixels.as_chunks::<4>().0.iter().map(|p| u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2])).sum()
        }

        /// The heading and pitch from `position` straight at the first sun a
        /// sweep of headings sees.
        fn facing_the_sun(shot: &mut WorldShot, game: GameId, position: [f32; 3]) -> Option<(f32, f32)> {
            for pitch in [0.2f32, 0.5, 0.8, 1.1, -0.1] {
                for step in 0..16 {
                    let yaw = step as f32 * std::f32::consts::TAU / 16.0;
                    let looking = input(shot, game, position, yaw, pitch);
                    let frame = shot.frame(&looking);
                    if let Some(sun) = sun(&frame.game) {
                        let [x, y, z] = sun.direction;
                        return Some((y.atan2(x), z.atan2(x.hypot(y))));
                    }
                }
            }
            None
        }

        fn glow_gate(game: GameId, scenario: &str, selection: Option<BspSelection>, position: Option<[f32; 3]>) {
            let Some(mut shot) = WorldShot::level(game, scenario, selection) else { return };
            let position = position.unwrap_or_else(|| {
                let at = shot.opening_camera().position;
                [at.x, at.y, at.z]
            });
            let (yaw, pitch) = facing_the_sun(&mut shot, game, position).unwrap_or_else(|| panic!("{scenario}: no heading from {position:?} sees a sun"));
            for (label, yaw, pitch) in [("at the sun", yaw, pitch), ("16° off", yaw + 0.288, pitch - 0.155)] {
                let looking = input(&shot, game, position, yaw, pitch);
                let with = shot.draw(&looking);
                assert!(with.stats.pipelines_failed == 0 && with.stats.errors.is_empty(), "{scenario} {label}: {:?}", with.stats.errors);
                let ids: Vec<StageId> = with.frame.stages.stages.iter().map(|stage| stage.id).collect();
                let first = ids.iter().position(|id| GLOW.contains(id)).unwrap_or_else(|| panic!("{scenario} {label}: no sun glow stage in {ids:?}"));
                let last = ids.iter().rposition(|id| GLOW.contains(id)).expect("the glow");
                assert!(ids[first..=last].iter().all(|id| GLOW.contains(id)) && ids[first] == StageId::SunGlowMask && ids[last] == StageId::SunGlow, "{scenario} {label}: the chain is whole: {ids:?}");
                let before = if game == GameId::HaloCe { StageId::Flares } else { StageId::BloomAdd };
                assert!(ids[..first].contains(&before) && !ids[last..].contains(&before), "{scenario} {label}: the glow follows {before:?}: {ids:?}");

                let without = shot.draw_changed(&looking, |frame| frame.stages.stages.retain(|stage| !GLOW.contains(&stage.id)));
                let changed = compare(&with.ldr, &without.ldr, LSB).differing;
                assert!(changed > 20, "{scenario} {label}: the glow changed {changed} pixels");
                assert!(brightness(&with.ldr) > brightness(&without.ldr), "{scenario} {label}: the glow adds");

                let hidden = shot.draw_changed(&looking, |frame| {
                    for stage in frame.stages.stages.iter_mut().filter(|stage| stage.id == StageId::SunGlowMask) {
                        if let Some(own) = stage.view.as_mut() {
                            *own = Arc::new(StageView { view: own.view, visible: Some(VisibleSet::default()), viewport: own.viewport });
                        }
                    }
                });
                assert_eq!(compare(&hidden.ldr, &without.ldr, LSB).differing, 0, "{scenario} {label}: a sun nothing shows draws no glow");
            }
            let away = input(&shot, game, position, yaw + std::f32::consts::PI, -pitch);
            assert!(!shot.frame(&away).stages.stages.iter().any(|stage| GLOW.contains(&stage.id)), "{scenario}: a sun behind the eye draws no glow");
        }

        /// a30's `skydusk0` carries `sky_a30\skydusk0\sun`, whose occlusion
        /// radius of 50 makes it a sun. The first player start stands inside
        /// `lifepod_crashed`, whose hull covers the sun as it does in the game,
        /// so the eye stands at eye height 6 units from it toward the sun, on
        /// the cliff's edge (ground 58.60): no structure, pod, tree or boulder
        /// lies within 6 degrees of the way to the sun from there.
        #[test]
        fn ce_sun_glow_follows_the_flares() {
            glow_gate(GameId::HaloCe, r"levels\a30\a30", None, Some([27.19, -107.47, 59.22]));
        }

        /// 03a's second BSP from the rooftop at (-514.99, -485.50, 56.09):
        /// `bsp2.sky`'s light carries `sun_earthcity`, a sun.
        #[test]
        fn oldmombasa_03a_draws_its_sun_glow() {
            glow_gate(GameId::Halo2, r"scenarios\solo\03a_oldmombasa\03a_oldmombasa", Some(BspSelection::SingleBsp(1)), Some([-514.99, -485.50, 56.09]));
        }
    }
}
