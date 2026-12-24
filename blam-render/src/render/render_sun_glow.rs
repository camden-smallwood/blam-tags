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
//! The numbers that differ are [`SunGlowRules`]. The games' ways to find the
//! square and its strength are [`sun_glow_square`] and `halo2_sun`. Halo 2
//! takes the first sun of its sky.

use std::sync::{Arc, LazyLock};

use blam_shade::interface::TextureKind;
use blam_shade::stage::ShaderStage;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::camera::camera_rules::CameraRules;
use blam_sim::effects::effect_world::PartKey;
use blam_sim::effects::lens_flares::{FlareInput, LensFlareDefinition};
use blam_sim::objects::lights_halo1::sun_glow::sun_glow_square;
use blam_sim::render::rasterizer_glow::read_glow;
use blam_sim::render::render_lens_flares::LevelFlare;
use blam_sim::render::render_lens_flares_halo2::{seen_from, sky_flares};
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::DefaultImage;
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::{Aabb, dot, minus, unit_unless_tiny};

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey, PassState};
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::rasterizer::rasterizer_wgsl::{SCREEN_TRIANGLE_WGSL, TO_CLIP_WGSL};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::{Halo1Slot, Halo2Slot};
use crate::render::render_flares::ListedFlare;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_lens_flares_halo1::CeLevelFlares;
use crate::render::render_mesh::{MeshDesc, MeshPart, PartKind};
use crate::render::render_quad_batches::quad_indices;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{
    ClearValues, Content, DrawOrder, DrawOverrides, DrawStage, OverrideValue, PassFilter, Read, Select, StageDesc, StageView, TargetDesc, TargetRef, TargetSet,
};
use crate::render::render_view_features::FlaresView;
use crate::render::render_visibility::VisibleSet;
use crate::render::views::game_views::{Halo1Game, Halo1View, Halo1ViewState, Halo2Game, Halo2View, Halo2ViewState};
use crate::render::views::render_view_frame::GameView;
use crate::render_methods::render_method_submit::{DrawContext, EntryName, MaterialEntry, MaterialId, MaterialPasses, MaterialTexture};
use crate::render_methods::shader_pass::{DrawSlots, ShaderPass};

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
    /// The part of the bitmap's alpha that weights each blur.
    pub weight: f32,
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
        weight: 192.0 / 255.0 * 2.0,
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
        weight: 1.505_882_5,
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
    /// The flare it belongs to: hidden wholly, it has no glow.
    flare: PartKey,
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
fn halo1_sun(definition: &LensFlareDefinition, input: &FlareInput, view: &View, flare: PartKey) -> Option<SunGlowView> {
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
        flare,
        others: Vec::new(),
    })
}

/// Half the width of Halo 2's square, world units on the far plane.
const HALO2_HALF_SIZE: f32 = 64.0;

/// Halo 2's square and strength for a sun `to_sun` from the eye, `clear` the
/// share of the sky that no fog covers (`0x952F70`, `0x937170`). The sun is put
/// on the far plane, so everything that was drawn hides it.
fn halo2_sun(to_sun: [f32; 3], clear: f32, view: &View, flare: PartKey) -> Option<SunGlowView> {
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
        flare,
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

/// Instance slots, one for each material.
struct Slots {
    /// The uncounted mask tests only the depth of each pixel. CE also has a
    /// mask that reads the flare's occlusion result.
    mask: u32,
    counted_mask: u32,
    copy: u32,
    /// The first blur, then the ones from the second target and from the first.
    blurs: [u32; 3],
    glow: u32,
}

/// The sun glow of a level. It gives no stage while no sun is in view.
pub struct SunGlow {
    rules: &'static SunGlowRules,
    suns: Suns,
    slots: Slots,
}

/// The entry of all its materials.
const SUN_GLOW: EntryName = EntryName("sun glow");
const SUN_ROWS: &str = "sun";

const MASK: TargetRef = TargetRef::Frame(TargetId::SunGlowMask);
/// The small target that holds the finished glow.
const FIRST: TargetRef = TargetRef::Frame(TargetId::SunGlowBlur);
const SECOND: TargetRef = TargetRef::Frame(TargetId::SunGlowScratch);
const COUNTS: TargetRef = TargetRef::Frame(TargetId::FlareCounts);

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
        match place(sink, rules, game, &glow) {
            Ok(slots) => Ok(Some(Self { rules, suns, slots })),
            Err(why) => {
                cx.note(format!("the sun has no glow: {why}"));
                Ok(None)
            }
        }
    }

    /// Halo CE: the flares that are suns, of those the view lists.
    fn halo1(&self, cx: &ViewContext<'_>, drawn: &FlaresView) -> Option<SunGlowView> {
        let Suns::Halo1 { flares, suns } = &self.suns else { return None };
        let view = &cx.input.view;
        let admitted = |key| drawn.draws.iter().any(|draw| draw.key == key);
        let placed = suns.iter().filter_map(|&at| {
            let flare = &flares.flares.get(at)?.flare;
            let input = flares.input(at, view.position, cx.time).filter(|_| admitted(flare.key))?;
            halo1_sun(&flare.definition, &input, view, flare.key)
        });
        let carried = cx.sim.effects.flares.iter().filter_map(|flare| {
            let definition = &flare.definition;
            let input = &flare.input;
            (definition.flags.sun && admitted(flare.key)).then(|| halo1_sun(definition, input, view, flare.key))?
        });
        let mut suns = placed.chain(carried);
        let mut first = suns.next()?;
        first.others.extend(suns);
        Some(first)
    }

    /// Halo 2: the first light of the view's sky whose flare is a sun
    /// (`0x92C920`).
    fn halo2(&self, cx: &ViewContext<'_>, sky: Option<u16>, clear: f32) -> Option<SunGlowView> {
        let Suns::Halo2(suns) = &self.suns else { return None };
        let (view, visible) = (&cx.input.view, cx.visible?);
        let sun = suns.iter().find(|sun| sun.listing.listed(view, visible, sky))?;
        let input = seen_from(sun, view.position);
        let to_sun = minus(input.position, view.position);
        halo2_sun(to_sun, clear, view, sun.flare.key)
    }

    /// Only requested in a frame that has a sun in view.
    fn frame_targets(&self, cx: &FrameContext<'_>) -> [TargetDesc; 3] {
        let side = self.rules.side.pixels(cx.input.view.size[1]);
        let small = |id| TargetDesc::sized(id, wgpu::TextureFormat::Rgba8Unorm, [side; 2]);
        [TargetDesc::full(TargetId::SunGlowMask, wgpu::TextureFormat::R8Unorm), small(TargetId::SunGlowBlur), small(TargetId::SunGlowScratch)]
    }

    /// One draw of the instance `slot` over `color`, with what it reads.
    fn stage(view: &View, id: StageId, slot: u32, color: &[TargetRef], reads: &[TargetRef], overrides: Option<&Arc<DrawOverrides>>) -> StageDesc {
        let visible = VisibleSet::new(vec![(slot, 1.0)], Vec::new());
        let draw = DrawStage {
            select: Select { tags: DrawableTags::SCREEN, pass: PassFilter::All },
            entry: SUN_GLOW,
            order: DrawOrder::StateSorted,
            overrides: overrides.cloned(),
            ..DrawStage::default()
        };
        StageDesc {
            targets: TargetSet { color: color.to_vec(), ..TargetSet::default() },
            reads: reads.iter().map(|&target| (target, Read::Material)).collect(),
            view: Some(Arc::new(StageView { view: *view, visible: Some(visible), viewport: None })),
            ..StageDesc::draw(id, draw)
        }
    }

    /// `counted`: the count of the sun's flare is there to be read.
    fn frame_stages(&self, view: &View, counted: bool, rows: [[f32; 4]; 8]) -> Vec<StageDesc> {
        let slots = &self.slots;
        let values = Arc::new(DrawOverrides {
            values: vec![(None, SUN_ROWS, OverrideValue::Rows(Arc::from(rows)))],
            ..DrawOverrides::default()
        });
        let (mask, reads) = if counted { (slots.counted_mask, &[COUNTS][..]) } else { (slots.mask, &[][..]) };
        let mut mask = Self::stage(view, StageId::SunGlowMask, mask, &[MASK], reads, Some(&values));
        mask.targets.depth = Some(TargetRef::Depth);
        mask.depth_read_only = true;
        mask.clear = Some(ClearValues { color: Some([0.0; 4]), depth: None, stencil: None });
        let mut copy = Self::stage(view, StageId::SunGlowCopy, slots.copy, &[FIRST, SECOND], &[MASK], Some(&values));
        copy.content = Content::Overwrite;
        // Each blur is weighted by the alpha that its target holds since the
        // copy, so it does not overwrite.
        let [first, back, forth] = slots.blurs;
        let blur = |slot, from, to| Self::stage(view, StageId::SunGlowBlur, slot, &[to], &[from], None);
        let mut stages = vec![mask, copy, blur(first, FIRST, SECOND), blur(back, SECOND, FIRST), blur(forth, FIRST, SECOND), blur(back, SECOND, FIRST)];
        stages.push(Self::stage(view, StageId::SunGlow, slots.glow, &[TargetRef::Ldr], &[FIRST], Some(&values)));
        stages
    }

    fn stages_of(&self, cx: &FrameContext<'_>) -> Vec<StageDesc> {
        let Some((sun, flares)) = sun_of(cx.game) else {
            return Vec::new();
        };
        let halo2 = matches!(cx.game, GameView::Halo2(_));
        let view = &cx.input.view;
        std::iter::once(sun)
            .chain(&sun.others)
            .flat_map(|sun| {
                let count = if halo2 { None } else { count_of(sun, flares) };
                self.frame_stages(view, count.is_some(), sun_rows(sun, view, halo2, count))
            })
            .collect()
    }
}

impl SunGlow {
    /// Every pass of the glow, whether or not the opening camera sees a sun:
    /// turning toward it would otherwise wait for its pipelines. `counted`:
    /// Halo CE's mask that reads the flare's count as well.
    fn warm_stages_of(&self, cx: &FrameContext<'_>, counted: bool) -> Vec<StageDesc> {
        let view = &cx.input.view;
        let mut stages = self.frame_stages(view, false, [[0.0; 4]; 8]);
        if counted {
            stages.extend(self.frame_stages(view, true, [[0.0; 4]; 8]).into_iter().filter(|stage| stage.id == StageId::SunGlowMask));
        }
        stages
    }
}

impl LayerOutput for SunGlow {
    fn rebase(&mut self, at: SceneBase) {
        let Slots { mask, counted_mask, copy, blurs, glow } = &mut self.slots;
        for slot in [mask, counted_mask, copy, glow].into_iter().chain(blurs) {
            *slot += at.instance;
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
        self.warm_stages_of(cx, true).into_iter().for_each(|stage| out.push(Halo1Slot::SunGlow, stage));
    }
}

impl FrameFeature<Halo2Game> for SunGlow {
    fn view(&self, cx: &ViewContext<'_>, _state: &mut Halo2ViewState, out: &mut Halo2View) {
        let clear = if self.rules.sky_fog { 1.0 - out.fog.sky_alpha } else { 1.0 };
        out.flares.sun = self.halo2(cx, out.sky, clear);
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
        self.warm_stages_of(cx, false).into_iter().for_each(|stage| out.push(Halo2Slot::SunGlow, stage));
    }
}

/// The sun of a view, and the flares it is one of.
fn sun_of(game: &GameView) -> Option<(&SunGlowView, &FlaresView)> {
    match game {
        GameView::Halo1(view) => Some((view.flares.sun.as_ref()?, &view.flares.flares)),
        GameView::Halo2(view) => Some((view.flares.sun.as_ref()?, &view.flares.flares)),
        GameView::Halo3(_) | GameView::Reach(_) | GameView::Halo4(_) => None,
    }
}

/// The outer share's texel. The counter numbers patches in draw order even
/// when a flare has no drawable reflections.
fn count_of(sun: &SunGlowView, flares: &FlaresView) -> Option<[f32; 2]> {
    let mut texel = 0;
    for draw in &flares.draws {
        if draw.key == sun.flare {
            return draw.patches[0].is_some().then_some([texel as f32, 1.0]);
        }
        texel += draw.patches.iter().flatten().count();
    }
    None
}

// ---------------------------------------------------------------------------
// Materials

/// How many squares the glow is made of.
const GLOWS: u32 = 16;

/// `count` quads that the vertex stage lays out by the vertex's number.
/// A zero count draws the full-screen triangle.
fn quads_mesh(count: u32, material: MaterialId) -> MeshDesc {
    let layout = placeholder_layout();
    let (vertices, indices) = if count == 0 { (3, vec![0, 1, 2]) } else { (count * 4, quad_indices(0..count).collect()) };
    let vertices = vec![0u8; vertices as usize * layout.stride as usize];
    let part = MeshPart { kind: PartKind::Transparent, ..MeshPart::new(0, indices.len() as u32, material) };
    MeshDesc::new(layout, vertices, indices, vec![part], Aabb::default())
}

/// The materials and their instances.
fn place(sink: &mut SceneSink, rules: &SunGlowRules, game: GameId, glow: &MaterialTexture) -> Result<Slots, String> {
    let shaders = &*SHADERS;
    let target = |target| MaterialTexture::frame(target, SamplerState::LINEAR_CLAMP);
    let sun = Arc::new(|draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>| {
        if let Some((_, _, OverrideValue::Rows(rows))) = draw.overrides.and_then(|overrides| overrides.values.first()) {
            slots.set(0, UniformValue::Rows(rows));
        }
    });
    let pass = |vertex: &Arc<ShaderStage>, fragment: &Arc<ShaderStage>, textures: &'static [TextureKind], state: PassState| {
        ShaderPass::wgsl(Arc::clone(vertex), Some(Arc::clone(fragment)), textures).entry(SUN_GLOW).layout(placeholder_layout().id()).state(state)
    };
    let of_sun = |pass: ShaderPass| pass.draw_values(&[SUN_ROWS], sun.clone());

    let mask = of_sun(pass(&shaders.mask_corners, &shaders.mask, &[TextureKind::D2], mask_state())).texture("glow", glow.clone()).build()?;
    let counts = MaterialTexture::frame(COUNTS, SamplerState::point_clamp());
    let counted_mask = of_sun(pass(&shaders.counted_corners, &shaders.mask, &[TextureKind::D2, TextureKind::D2], mask_state()))
        .texture("glow", glow.clone())
        .texture("counts", counts)
        .build()?;
    // Halo 2's mask holds the weight too, hidden where the sun is; Halo CE
    // reads the bitmap a second time.
    let from_mask = f32::from(u8::from(game == GameId::Halo2));
    let copy = of_sun(pass(&shaders.copy_corners, &shaders.copy, &[TextureKind::D2, TextureKind::D2], over_state()))
        .texture("glow", glow.clone())
        .texture("mask", target(MASK))
        .value("weight", UniformValue::Vec4([rules.weight, from_mask, 0.0, 0.0]))
        .build()?;
    let blur = |source, weight: f32| {
        pass(&shaders.blur_corners, &shaders.blur, &[TextureKind::D2], blur_state())
            .texture("source", target(source))
            .value("weight", UniformValue::Vec4([weight, 0.0, 0.0, 0.0]))
            .build()
    };
    let blurs = [blur(FIRST, 1.0)?, blur(SECOND, rules.blur_weight)?, blur(FIRST, rules.blur_weight)?];
    let glows = of_sun(pass(&shaders.glow_corners, &shaders.glow, &[TextureKind::D2], glow_state())).texture("source", target(FIRST)).build()?;

    let mut slot = |passes: Arc<ShaderPass>, quads: u32| {
        let passes: Arc<dyn MaterialPasses> = passes;
        let material = sink.material(MaterialEntry { passes, origin: None, wants_scope_camera: false });
        let mesh = sink.mesh(quads_mesh(quads, material));
        sink.instance(Instance {
            mesh,
            transform: IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            // A rig bit too: only the stages that name it draw it.
            tags: DrawableTags::SCREEN.union(DrawableTags::FLARE),
            pick: PickId::NONE,
            object: None,
            parts: PartChoice::All,
            layer: Layer::Flares,
        })
    };
    Ok(Slots {
        mask: slot(mask, 1),
        counted_mask: slot(counted_mask, 1),
        copy: slot(copy, 0),
        blurs: blurs.map(|blur| slot(blur, 0)),
        glow: slot(glows, GLOWS),
    })
}

/// The rows of the shaders' `Sun`: 128 bytes, made once per sun.
fn sun_rows(sun: &SunGlowView, view: &View, halo2: bool, count: Option<[f32; 2]>) -> [[f32; 4]; 8] {
    let mut rows = [[0.0; 4]; 8];
    let [width, height] = picture_size(view);
    let [left, top, across, down] = sun.rect;
    let count = count.unwrap_or([-1.0, 1.0]);
    // Halo 2 lays the bitmap on the mask with its top edge below.
    let head_down = f32::from(u8::from(halo2));
    rows[0] = sun.sides;
    rows[1] = [left / width, top / height, across / width, down / height];
    rows[2] = [2.0 * sun.half[0] / width, 2.0 * sun.half[1] / height, sun.depth, 0.0];
    rows[3] = [count[0], count[1], head_down, 0.0];
    for (at, value) in rows[4..].iter_mut().flatten().enumerate() {
        *value = glow_alpha(sun.strength, at as u32);
    }
    rows
}

/// The alpha of square `glow` of the sixteen, a byte with the fraction dropped.
fn glow_alpha(strength: f32, glow: u32) -> f32 {
    ((strength / (glow as f32 + 1.0)).clamp(0.0, 1.0) * 255.0).trunc() / 255.0
}

/// Written over what is there, whatever its depth.
fn over_state() -> PassState {
    PassState { depth_write: false, depth_compare: CompareKey::new(wgpu::CompareFunction::Always), cull: CullKey::NONE, ..PassState::opaque() }
}

/// Where nothing nearer than the sun was drawn.
fn mask_state() -> PassState {
    PassState { depth_compare: CompareKey::new(wgpu::CompareFunction::GreaterEqual), ..over_state() }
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

fn glow_state() -> PassState {
    blended(wgpu::BlendFactor::SrcAlpha, wgpu::BlendFactor::One)
}

// ---------------------------------------------------------------------------
// Shaders

struct Shaders {
    mask_corners: Arc<ShaderStage>,
    counted_corners: Arc<ShaderStage>,
    mask: Arc<ShaderStage>,
    copy_corners: Arc<ShaderStage>,
    copy: Arc<ShaderStage>,
    blur_corners: Arc<ShaderStage>,
    blur: Arc<ShaderStage>,
    glow_corners: Arc<ShaderStage>,
    glow: Arc<ShaderStage>,
}

static SHADERS: LazyLock<Shaders> = LazyLock::new(|| {
    let [mask, copy, blur, glow] = texts().map(Arc::<str>::from);
    let stage = |label, text: &Arc<str>, entry| ShaderStage::wgsl(label, Arc::clone(text), entry);
    Shaders {
        mask_corners: stage("sun glow mask", &mask, "vs_mask"),
        counted_corners: stage("sun glow mask, counted", &mask, "vs_counted_mask"),
        mask: stage("sun glow mask", &mask, "fs_mask"),
        copy_corners: stage("sun glow copy", &copy, "vs_screen"),
        copy: stage("sun glow copy", &copy, "fs_copy"),
        blur_corners: stage("sun glow blur", &blur, "vs_screen"),
        blur: stage("sun glow blur", &blur, "fs_blur"),
        glow_corners: stage("sun glow", &glow, "vs_glow"),
        glow: stage("sun glow", &glow, "fs_glow"),
    }
});

/// The four modules: mask, copy, blur, glow.
fn texts() -> [String; 4] {
    [
        format!("{TO_CLIP_WGSL}{SUN_WGSL}{MASK_WGSL}"),
        format!("{TO_CLIP_WGSL}{SCREEN_TRIANGLE_WGSL}{SUN_WGSL}{COPY_WGSL}"),
        format!("{SCREEN_TRIANGLE_WGSL}{BLUR_WGSL}"),
        format!("{TO_CLIP_WGSL}{SUN_WGSL}{GLOW_WGSL}"),
    ]
}

/// `Sun` is [`sun_rows`]: offsets 0, 16, 32, 48 and 64, 128 bytes.
const SUN_WGSL: &str = r"
struct Sun {
    // The square on the screen, y up: left, bottom, right, top.
    square: vec4<f32>,
    // The same as a share of the picture: left, top, width, height.
    share: vec4<f32>,
    // Half its size on the screen, and its depth.
    reach: vec4<f32>,
    // Where the count of its flare stands, what it is when nothing hides the
    // flare, and 1 where the bitmap lies head down.
    count: vec4<f32>,
    // Of the sixteen squares.
    alphas: array<vec4<f32>, 4>,
};
@group(3) @binding(3) var<uniform> sun: Sun;

struct SquareOut {
    @builtin(position) position: vec4<f32>,
    // Down from the square's top.
    @location(0) uv: vec2<f32>,
    @location(1) alpha: f32,
};

// Corner 0 left bottom, 1 right bottom, 2 left top, 3 right top, `grow` halves
// farther out on each side.
fn square_corner(index: u32, grow: f32) -> SquareOut {
    let at = vec2<f32>(f32(index & 1u), f32((index >> 1u) & 1u));
    let low = sun.square.xy - sun.reach.xy * grow;
    let high = sun.square.zw + sun.reach.xy * grow;
    var out: SquareOut;
    out.position = to_clip(vec4<f32>(mix(low, high, at), sun.reach.z, 1.0));
    out.uv = vec2<f32>(at.x, 1.0 - at.y);
    out.alpha = 1.0;
    return out;
}

fn bitmap_uv(uv: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(uv.x, mix(uv.y, 1.0 - uv.y, sun.count.z));
}
";

const MASK_WGSL: &str = r"
@group(1) @binding(0) var glow: texture_2d<f32>;
@group(1) @binding(1) var glow_sampler: sampler;
@group(1) @binding(2) var counts: texture_2d<f32>;

@vertex
fn vs_mask(@builtin(vertex_index) index: u32) -> SquareOut {
    return square_corner(index, 0.0);
}

// No glow for a flare that is hidden wholly.
@vertex
fn vs_counted_mask(@builtin(vertex_index) index: u32) -> SquareOut {
    var out = square_corner(index, 0.0);
    let size = textureDimensions(counts);
    let at = u32(max(sun.count.x, 0.0));
    if (textureLoad(counts, vec2<u32>(at % size.x, at / size.x), 0).x <= 0.0) {
        out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    return out;
}

@fragment
fn fs_mask(i: SquareOut) -> @location(0) vec4<f32> {
    let seen = textureSample(glow, glow_sampler, bitmap_uv(i.uv)).a;
    return vec4<f32>(min(seen * 4.0, 1.0));
}
";

const COPY_WGSL: &str = r"
@group(1) @binding(0) var glow: texture_2d<f32>;
@group(1) @binding(1) var glow_sampler: sampler;
@group(1) @binding(2) var mask: texture_2d<f32>;
@group(1) @binding(3) var mask_sampler: sampler;

struct Copied {
    // The weight's factor, and 1 where the mask hides it too.
    weight: vec4<f32>,
};
@group(3) @binding(1) var<uniform> copied: Copied;

struct Targets {
    @location(0) first: vec4<f32>,
    @location(1) second: vec4<f32>,
};

// The small targets hold the square's top row first; the mask, like all
// targets of the picture, its bottom row.
@fragment
fn fs_copy(i: ScreenOut) -> Targets {
    let at = sun.share.xy + i.uv * sun.share.zw;
    let seen = textureSample(mask, mask_sampler, vec2<f32>(at.x, 1.0 - at.y)).r;
    let whole = textureSample(glow, glow_sampler, bitmap_uv(i.uv)).a;
    // The mask is full from a quarter of the bitmap's alpha on; below that it
    // is four times the alpha itself.
    let hidden = seen * max(whole, 0.25);
    let weight = copied.weight.x * mix(whole, hidden, copied.weight.y);
    let both = vec4<f32>(vec3<f32>(seen), clamp(weight, 0.0, 1.0));
    return Targets(both, both);
}
";

/// The games sample at the four diagonal half texels, each the mean of the four
/// texels around it, and add up halves of the four. Texel by texel that is 1, 2,
/// 1 across and down, over 8.
const BLUR_WGSL: &str = r"
@group(1) @binding(0) var source: texture_2d<f32>;

struct Blurred {
    weight: vec4<f32>,
};
@group(3) @binding(1) var<uniform> blurred: Blurred;

@fragment
fn fs_blur(i: ScreenOut) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(source));
    let middle = vec2<i32>(floor(i.position.xy));
    var sum = vec3<f32>(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let at = middle + vec2<i32>(x, y);
            // Black outside.
            if (at.x < 0 || at.y < 0 || at.x >= size.x || at.y >= size.y) {
                continue;
            }
            sum += textureLoad(source, at, 0).rgb * f32((2 - abs(x)) * (2 - abs(y)));
        }
    }
    return vec4<f32>(clamp(sum * 0.125 * blurred.weight.x, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
";

const GLOW_WGSL: &str = r"
@group(1) @binding(0) var source: texture_2d<f32>;
@group(1) @binding(1) var source_sampler: sampler;

// Square n is larger by (80 n / 16 - 4) / 32 of its half size on each side.
@vertex
fn vs_glow(@builtin(vertex_index) index: u32) -> SquareOut {
    let n = index / 4u;
    var out = square_corner(index, (f32(n) * 5.0 - 4.0) * 0.03125);
    out.alpha = sun.alphas[n / 4u][n % 4u];
    return out;
}

// The bright middle is white, the rest yellow.
@fragment
fn fs_glow(i: SquareOut) -> @location(0) vec4<f32> {
    let t = textureSample(source, source_sampler, i.uv).rgb;
    let white = clamp(2.0 * t.b - 1.0, 0.0, 1.0);
    return vec4<f32>(t * mix(vec3<f32>(0.6901961, 0.6901961, 0.5019608), vec3<f32>(1.0), white), i.alpha);
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::effects::lens_flares::{FlareRules, OcclusionSize};
    use blam_sim::render::render_view::{look_along, reversed_projection};

    const KEY: PartKey = PartKey { run: u32::MAX, slot: 0 };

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
        let halo1 = halo1_sun(&sun(), &sky_flare(ahead), &view(&CameraRules::HALO1), KEY).expect("in view");
        let halo2 = halo2_sun(ahead, 1.0, &view(&CameraRules::HALO2), KEY).expect("in view");
        for sun in [&halo1, &halo2] {
            let [left, top, width, height] = sun.rect;
            assert!((left + width * 0.5 - 320.0).abs() <= 1.0 && (top + height * 0.5 - 240.0).abs() <= 1.0, "{sun:?}");
            assert!((width - 2.0 * sun.half[0]).abs() <= 1.0 && (height - 2.0 * sun.half[1]).abs() <= 1.0, "{sun:?}");
            assert!((sun.strength - 1.0).abs() < 1e-5, "{sun:?}");
        }
        // The far plane; Halo CE's sun stands before it.
        assert!(halo2.depth < 1e-6 && halo1.depth > 0.0);
        assert_eq!(halo1_sun(&sun(), &sky_flare([-1.0, 0.0, 0.0]), &view(&CameraRules::HALO1), KEY), None);
        assert_eq!(halo2_sun([-1.0, 0.0, 0.0], 1.0, &view(&CameraRules::HALO2), KEY), None);
        assert_eq!(halo2_sun(ahead, 0.0, &view(&CameraRules::HALO2), KEY), None);
    }

    /// The fade goes by the angle; fog takes its share in Halo 2.
    #[test]
    fn the_glow_fades_off_the_middle_and_in_fog() {
        let strengths = |of: &dyn Fn([f32; 3]) -> Option<SunGlowView>| [0.0, 10.0, 20.0].map(|angle| of(toward(angle)).map_or(0.0, |sun| sun.strength));
        let (first, second) = (view(&CameraRules::HALO1), view(&CameraRules::HALO2));
        for [ahead, near, far] in [strengths(&|to| halo1_sun(&sun(), &sky_flare(to), &first, KEY)), strengths(&|to| halo2_sun(to, 1.0, &second, KEY))] {
            assert!(ahead > near && near > far && far > 0.0, "{ahead} {near} {far}");
        }
        let foggy = halo2_sun(toward(0.0), 0.25, &second, KEY).expect("in view");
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
        let strength = |degrees: f32| halo2_sun(toward(degrees), 1.0, &reference, KEY).map_or(0.0, |sun| sun.strength);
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

    /// The texts only meet a compiler when a stage is made; the block has the
    /// size of its rows.
    #[test]
    fn the_shaders_are_valid() {
        for text in texts() {
            let module = naga::front::wgsl::parse_str(&text).unwrap_or_else(|error| panic!("{}", error.emit_to_string(&text)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|error| panic!("{error:?}"));
            for (_, ty) in module.types.iter().filter(|(_, ty)| ty.name.as_deref() == Some("Sun")) {
                assert!(matches!(&ty.inner, naga::TypeInner::Struct { span: 128, .. }));
            }
        }
    }

    fn feature() -> SunGlow {
        SunGlow {
            rules: &SunGlowRules::HALO2,
            suns: Suns::Halo2(Vec::new()),
            slots: Slots { mask: 0, counted_mask: 1, copy: 2, blurs: [3, 4, 5], glow: 6 },
        }
    }

    fn slot_of(stage: &StageDesc) -> u32 {
        stage.view.as_ref().and_then(|own| own.visible.as_ref()).expect("a stage of its own instance").instances[0].0
    }

    fn reads_of(stage: &StageDesc) -> Vec<TargetRef> {
        stage.reads.iter().map(|&(target, _)| target).collect()
    }

    /// Both games (Halo CE `0x850360`, Halo 2 `0x92E7C0`): the mask starts
    /// cleared and tests the picture's depth; the copy fills both small
    /// targets; the blur goes from the first to the second and back twice,
    /// so the glow reads the first.
    #[test]
    fn the_mask_starts_cleared_and_the_blur_ping_pongs() {
        let view = view(&CameraRules::HALO2);
        for counted in [false, true] {
            let stages = feature().frame_stages(&view, counted, [[0.0; 4]; 8]);
            let ids: Vec<StageId> = stages.iter().map(|stage| stage.id).collect();
            assert_eq!(
                ids,
                [StageId::SunGlowMask, StageId::SunGlowCopy, StageId::SunGlowBlur, StageId::SunGlowBlur, StageId::SunGlowBlur, StageId::SunGlowBlur, StageId::SunGlow]
            );
            let mask = &stages[0];
            assert_eq!(mask.clear.and_then(|clear| clear.color), Some([0.0; 4]), "the mask starts cleared");
            assert_eq!((mask.targets.color.as_slice(), mask.targets.depth, mask.depth_read_only), (&[MASK][..], Some(TargetRef::Depth), true));
            assert_eq!(slot_of(mask), if counted { 1 } else { 0 });
            assert_eq!(reads_of(mask), if counted { vec![COUNTS] } else { Vec::new() }, "only a counted mask reads the flare's count");
            assert_eq!((stages[1].targets.color.as_slice(), reads_of(&stages[1])), (&[FIRST, SECOND][..], vec![MASK]));
            let blurs = &stages[2..6];
            assert_eq!(blurs.iter().map(|stage| stage.targets.color[0]).collect::<Vec<_>>(), [SECOND, FIRST, SECOND, FIRST]);
            assert_eq!(blurs.iter().map(reads_of).collect::<Vec<_>>(), [vec![FIRST], vec![SECOND], vec![FIRST], vec![SECOND]]);
            assert_eq!(blurs.iter().map(slot_of).collect::<Vec<_>>(), [3, 4, 5, 4]);
            let glow = &stages[6];
            assert_eq!((glow.targets.color.as_slice(), reads_of(glow), slot_of(glow)), (&[TargetRef::Ldr][..], vec![FIRST], 6));
        }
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
