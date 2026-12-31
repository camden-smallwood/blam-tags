//! Lens flare collection and drawing, shared by levels and object previews.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::effects::effect_world::{PartKey, PartLocation};
use blam_sim::effects::effects::started::{EffectHost, RunId};
use blam_sim::effects::flare_world::{FlareSourceKind, RunningFlare};
use blam_sim::effects::lens_flares::{FlareInput, FlareMath, LensFlareDefinition};
use blam_sim::objects::light_definitions::{LightDefinition, LitLight};
use blam_sim::objects::light_locations::LightListing;
use blam_sim::objects::light_priority::LightPriority;
use blam_sim::objects::lights::LightSource;
use blam_sim::objects::object_placement::ObjectOrigin;
use blam_sim::render::render_lens_flares::{FlareListing, LaterLevelFlares, LevelFlare};
use blam_sim::render::render_lens_flares_halo2::Halo2LevelFlares;
use blam_sim::render::render_lights::{halo3_gives_light, halo3_light_priority};
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_sim::structures::cluster_partitions::{MAXIMUM_CLUSTERS_PER_OBJECT, casts_lightmap_shadow, object_clusters_in_sphere};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::visibility::visibility_collection::{FadeRange, PortalGraph};
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::{BoundingSphere, SphereTest, sphere_test};

use crate::render::views::render_view_frame::Out;
use crate::effects::effect_feed::effect_pvs_row;
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_occlusion_queries::{FlareCounter, FlareCurveRead, FlarePace, FlarePatch, FlareQuery, shares_target, shown_share};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::{Halo1Slot, Halo2Slot, Halo3Slot, Halo4Slot, ReachSlot};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_lens_flares::patches;
use crate::render::render_lens_flares_halo1::CeLevelFlares;
use crate::render::render_lens_flares_halo4::transition_steps;
use crate::render::render_lights_reach::carrier_shown_by;
use crate::render::render_quad_batches::{FlareTexels, QuadKey, QuadList, QuadLook, QuadProgram, QuadRecord, QuadShaders, quad_indices, quad_mesh};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_sort::SortKey;
use crate::render::render_stages::{
    Content, DrawOrder, DrawStage, PassFilter, Read, Select, StageDesc, StageView, TargetDesc, TargetRef, TargetSet, ViewIndices,
};
use crate::render::render_view_features::{CollectedLight, CollectedLights, FeatureGame, FlaresView};
use crate::render::render_visibility::{VisibleLevel, VisibleSet};
use crate::render::views::game_views::{
    Halo1Game, Halo1View, Halo1ViewState, Halo2Game, Halo2View, Halo2ViewState, Halo3Game, Halo3View, Halo3ViewState, Halo4Game, Halo4View, Halo4ViewState,
    ReachGame, ReachView, ReachViewState,
};
use crate::render_methods::render_method_submit::{EntryName, MaterialSort};

const COUNTS: TargetRef = TargetRef::Frame(TargetId::FlareCounts);
const QUADS: EntryName = EntryName("quads");

/// A flare and the part of the view's quad list it draws.
#[derive(Debug, Clone)]
pub struct FlareDraw {
    pub key: PartKey,
    pub patches: [Option<FlarePatch>; 2],
    pub quads: Range<u32>,
    pub rule: FlareVisibilityRule,
    pace: Option<FlarePace>,
    reflected: Vec<(FlareCurveRead, Range<u32>)>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlareVisibilityRule {
    pub expected: ExpectedSamples,
    pub least: f32,
    pub test: FlareTest,
}

/// How a game counts the samples of a whole patch, the expected count the
/// samples that passed are shared out of.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExpectedSamples {
    /// The patch's area, at least 1. Campaign Evolved and Halo 5, which were
    /// not read in a Sapien.
    Area,
    /// Halo CE: the pixels of the whole-pixel rectangle the patch already is.
    Halo1,
    /// Halo 2: the area, cut to a whole number.
    Halo2,
    Halo3,
    /// ODST: the pixels of a rectangle whose edges are cut to whole pixels.
    Odst,
    /// Reach: the area with each half side capped at half the view's, cut to a
    /// whole number.
    Reach,
    Halo4,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FlareTest {
    None,
    Box,
    Shrinking,
}

impl FlareVisibilityRule {
    fn of(game: GameId, lens: &LensFlareDefinition) -> Self {
        // A flare draws only with a share over 0.05: ODST Sapien 0x1408C500D
        // (0.05 at 0x140DF8C14), Reach Sapien 0x140B94FB7 (0x1417DD620), Halo
        // 4 Sapien 0x140C2D8AA (0x141A5FB54), each just before the call that
        // draws it.
        let (expected, least) = match game {
            GameId::Halo3 => (ExpectedSamples::Halo3, 0.05),
            GameId::Halo3Odst => (ExpectedSamples::Odst, 0.05),
            GameId::HaloReach => (ExpectedSamples::Reach, 0.05),
            GameId::Halo4 | GameId::Halo2Amp => (ExpectedSamples::Halo4, 0.05),
            GameId::HaloCe => (ExpectedSamples::Halo1, 0.0),
            GameId::Halo2 => (ExpectedSamples::Halo2, 0.0),
            GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => (ExpectedSamples::Area, 0.0),
        };
        let test = if lens.flags.no_occlusion_test {
            FlareTest::None
        } else if lens.flags.simple_occlusion_box || lens.rules.occlusion_box.always_simple {
            FlareTest::Box
        } else {
            FlareTest::Shrinking
        };
        Self { expected, least, test }
    }

    fn samples(self, patch: &FlarePatch, view: &View) -> f32 {
        let Some([x, y]) = patch.half_sides(view.size) else { return 1.0 };
        let area = patch.area(view.size);
        match self.expected {
            ExpectedSamples::Area => area.max(1.0),
            // Halo CE Sapien 0x61C160 floors each edge (at least a pixel to
            // each side of the middle) and multiplies the whole sides, which
            // is the area of the patch `on_whole_pixels` made. Each half side
            // is at least 1.0 (0x61C1AC to 0x61C1D9), so a patch under a pixel
            // still counts 4; only an edge held at ±32767 gives the count of 0
            // that asks for no query (0x61C385), here the floor of 1.
            ExpectedSamples::Halo1 => area.round().max(1.0),
            // Halo 2 Sapien 0xA993E0 returns the area cut to a whole number
            // (0xA99B46), and 0xAA1B20 stores it as the expected count. A
            // patch under a pixel still draws its query (0xA99998 asks only
            // for an area over 0) and counts 0, which shares 0 ([`Self::share`]).
            ExpectedSamples::Halo2 => area.trunc(),
            // Halo 3 Sapien 0x140836330 caps each half side, not the
            // rectangle's intersection with the viewport, and cuts the count
            // to a whole number (0x140836C9F). The half sides are the radius
            // over the distance, without the projection's scale (0x1408362C1
            // hands that out apart), so a flare in the open counts more
            // samples than expected and shows whole.
            ExpectedSamples::Halo3 => {
                let [x, y] = unprojected([x, y], view);
                let x = x.min(view.size[0] as f32 * 0.5);
                let y = y.min(view.size[1] as f32 * 0.5);
                (10.0 * x * y * (0.3796_f32.tan() * view.projection[1][1].abs()).powi(2)).max(1.0).trunc()
            }
            // ODST Sapien 0x1408C3FAA to 0x1408C40A7: the middle in pixels
            // from the top row less half a pixel, each edge of the rectangle
            // cut to a whole number and kept in 16 bits, the sides multiplied,
            // at least 1.
            ExpectedSamples::Odst => {
                let Some([middle_x, middle_y]) = pixel_middle(patch, view.size) else { return 1.0 };
                let edge = |at: f32| truncated(at) as i16;
                let side = |middle: f32, half: f32| i32::from(edge(middle + half).wrapping_sub(edge(middle - half)));
                let from_top = view.size[1] as f32 - middle_y;
                (side(middle_x - 0.5, x) * side(from_top - 0.5, y)).max(1) as f32
            }
            // Reach Sapien 0x140B93F93 to 0x140B93FF6: each half side capped at
            // half the view's (a whole number), the full sides multiplied, at
            // least 1, cut to a whole number.
            ExpectedSamples::Reach => {
                let x = x.min((view.size[0] as i32 / 2) as f32);
                let y = y.min((view.size[1] as i32 / 2) as f32);
                (4.0 * x * y).max(1.0).trunc()
            }
            // Halo 4 Sapien 0x140C2C816 to 0x140C2C8C5: each half side cut
            // to half the view's, a whole number (0x140C2C819 and 0x140C2C848
            // halve the 16-bit sides as integers), then 5·x, doubled, times
            // y (0x140C2C861..0x140C2C86D): 2.5 samples a pixel, at least 1,
            // kept as a whole number. The floor of 10 is the share's
            // ([`Self::fewest`]).
            // The half sides are without the projection's scale, as Halo 3's
            // are (0x140C2B7C9).
            ExpectedSamples::Halo4 => {
                let [x, y] = unprojected([x, y], view);
                let x = x.min((view.size[0] as i32 / 2) as f32);
                let y = y.min((view.size[1] as i32 / 2) as f32);
                (10.0 * x * y).max(1.0).trunc()
            }
        }
    }

    /// The fewest samples a patch counts as, the passed and the expected
    /// alike: 10 from Reach on (Reach Sapien 0x140B94F72, Halo 4 Sapien
    /// 0x140C2D87D: a count of 1 to 9 is 10, and so is an expected count
    /// under 10).
    fn fewest(game: GameId) -> f32 {
        match game {
            GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => 10.0,
            GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => 1.0,
        }
    }

    /// What `passed` samples of `patch` show in `game`, as the count on the
    /// GPU works it out.
    pub fn share(&self, game: GameId, passed: u32, patch: &FlarePatch, view: &View) -> f32 {
        if self.test == FlareTest::None {
            return 1.0;
        }
        let expected = self.samples(patch, view);
        if expected <= 0.0 {
            return 0.0;
        }
        shown_share(passed as f32, expected, Self::fewest(game), self.least)
    }

    /// The least share and the pace a patch is counted by. Halo 2 Sapien
    /// 0xAA2760 sets the share of a patch whose expected count is 0 to 0 at
    /// once (0xAA299D to 0xAA2AE0), past its fade; a least share of 1 shows
    /// nothing, and no pace shows it as counted.
    fn counted_by(self, expected: f32, pace: Option<FlarePace>) -> (f32, Option<FlarePace>) {
        if expected <= 0.0 { (1.0, None) } else { (self.least, pace) }
    }
}

/// Half sides in pixels without the scale the projection gives each axis.
fn unprojected(half: [f32; 2], view: &View) -> [f32; 2] {
    std::array::from_fn(|axis| half[axis] / view.projection[axis][axis].abs().max(1e-6))
}

/// The middle of the patch's corners in pixels, as `FlarePatch::half_sides`
/// measures them; none behind the eye.
fn pixel_middle(patch: &FlarePatch, size: [u32; 2]) -> Option<[f32; 2]> {
    if patch.corners.iter().any(|corner| corner[3] <= 1e-6 || corner.iter().any(|value| !value.is_finite())) {
        return None;
    }
    let side = size.map(|side| side as f32);
    let sum = patch.corners.iter().fold([0.0; 2], |sum, &[x, y, _, w]| [sum[0] + (x / w + 1.0) * 0.5 * side[0], sum[1] + (y / w + 1.0) * 0.5 * side[1]]);
    Some(sum.map(|sum| sum * 0.25))
}

/// `cvttss2si`: cut toward zero; out of range or not a number, the lowest
/// value.
fn truncated(value: f32) -> i32 {
    if value.is_finite() && value > -2_147_483_648.0 && value < 2_147_483_648.0 { value as i32 } else { i32::MIN }
}

/// The renderer's admission test, including the portal planes of a light's
/// listing. The listing itself is built by blam-sim without a render view.
pub(crate) trait ListedFlare {
    fn listed(&self, view: &View, visible: &VisibleLevel, sky: Option<u16>) -> bool;
}

impl ListedFlare for FlareListing {
    fn listed(&self, view: &View, visible: &VisibleLevel, sky: Option<u16>) -> bool {
        let in_clusters = |clusters: &[blam_sim::structures::structure_bsp_constants::ClusterReference]| {
            clusters.iter().any(|cluster| visible.clusters.contains(cluster))
        };
        match self {
            Self::Always => true,
            Self::Clusters(clusters) => in_clusters(clusters),
            Self::Light(light) => light_listed(light, visible),
            Self::Sky(index) => sky == Some(*index),
            Self::Priority { sphere, priority, fade_out } => {
                let distance = distance(view.position, sphere.center);
                (*fade_out <= 0.0 || distance < *fade_out)
                    && priority.is_none_or(|(near, far)| {
                        LightPriority { near, far, power: 1.0 }.weight(distance * view.fov_scale, sphere.radius) > 0.0
                    })
                    && sphere_test(&view.frustum(), sphere) != SphereTest::Outside
            }
        }
    }
}

fn light_listed(light: &LightListing, visible: &VisibleLevel) -> bool {
    light.clusters.iter().any(|&cluster| cluster_listed(cluster, &light.bounds, visible))
}

fn cluster_listed(cluster: blam_sim::structures::structure_bsp_constants::ClusterReference, sphere: &BoundingSphere, visible: &VisibleLevel) -> bool {
    let [x, y, z] = sphere.center;
    visible.clusters.contains(&cluster)
        && visible.walk.as_ref().is_none_or(|walk| walk.region.test_sphere(cluster, RealPoint3d { x, y, z }, sphere.radius))
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    a.into_iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt()
}

/// Whether the view submits a flare that hangs from `light`; one that hangs from
/// none needs no place.
fn has_place(lights: Option<&CollectedLights>, light: Option<CollectedLight>) -> bool {
    lights.zip(light).is_none_or(|(lights, light)| lights.has(light))
}

enum LevelFlares {
    Ce(CeLevelFlares),
    H2(Halo2LevelFlares),
    Later(LaterLevelFlares),
}

impl LevelFlares {
    fn flares(&self) -> &[LevelFlare] {
        match self {
            Self::Ce(level) => &level.flares,
            Self::H2(level) => &level.flares,
            Self::Later(level) => &level.flares,
        }
    }

    fn input(&self, at: usize, view: &View, time: f64) -> Option<FlareInput> {
        match self {
            Self::Ce(level) => level.input(at, view.position, time),
            Self::H2(level) => level.input(at, view.position, time),
            Self::Later(level) => level.input(at, view, time),
        }
    }

    fn light_of(&self, at: usize) -> Option<LightSource> {
        match self {
            Self::Ce(_) | Self::H2(_) => None,
            Self::Later(level) => level.light_of(at),
        }
    }
}

/// The level's own placements and all the materials any live flare can use.
pub struct FlareFeature {
    game: GameId,
    level: Option<LevelFlares>,
    counter: FlareCounter,
    definitions: HashMap<usize, FlareMaterial>,
    // One instance per material, in first-use order.
    slots: Vec<(QuadKey, u32)>,
    /// The level's portals: the clusters an object's sphere reaches and the
    /// stored PVS that chooses effects.
    portals: Option<Arc<PortalGraph>>,
}

struct FlareMaterial {
    // The key is this definition's address; retain it across world edits.
    _definition: Arc<LensFlareDefinition>,
    reflections: Vec<Option<ReflectionMaterial>>,
}

struct ReflectionMaterial {
    key: QuadKey,
    curve_steps: u32,
}

/// Whether Halo 2 leaves an effect on `host` awake whatever the PVS. `owned`: its
/// cluster owns the sky the camera's cluster sees. The game asks whether the
/// effect has an object as well (0x701536 to 0x70153C).
fn kept_by_sky(host: Option<&EffectHost>, owned: bool) -> bool {
    owned && matches!(host, Some(EffectHost::Object(_)))
}

impl FlareFeature {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let game = cx.known_game()?;
        let mut notes = Vec::new();
        let level = cx.level.map(|level| match game {
            GameId::HaloCe => LevelFlares::Ce(CeLevelFlares::load(level, cx.tags, &mut notes)),
            GameId::Halo2 => LevelFlares::H2(Halo2LevelFlares::load(level, cx.tags, &mut notes)),
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {
                LevelFlares::Later(LaterLevelFlares::load(level, cx.tags))
            }
        });
        notes.into_iter().for_each(|note| cx.note(note));
        let mut program = QuadProgram::new();
        let mut definitions = HashMap::new();
        let mut slots = Vec::new();
        let build = cx.materials()?;
        let textures = build.textures;
        let mut shaders = QuadShaders::new(build);
        let level_definitions = level.iter().flat_map(|level| level.flares()).map(|flare| &flare.flare.definition);
        let runnable = cx.effects.runnable();
        for definition in level_definitions.chain(runnable.flares.iter()) {
            definitions.entry(Arc::as_ptr(definition) as usize).or_insert_with(|| {
                let reflections = definition.reflections.iter().enumerate().map(|(index, reflection)| {
                    let image = reflection.image?;
                    let tag = reflection.bitmap.as_ref().or(definition.bitmap.as_ref())?;
                    let tag = cx.tags.noted(cx.tags.key(tag))?;
                    let image = textures.get(cx.tags, &BitmapUse::Tag(tag), u32::from(image), TextureKind::D2, SamplerState::LINEAR_CLAMP)?;
                    let hidden = matches!(definition.rules.math, FlareMath::Halo2 | FlareMath::Speartest);
                    let depth_tested = hidden && reflection.flags.occluded_by_solid_objects;
                    let source = shaders.source(QuadLook::Flare { depth_tested }, image, None)?;
                    let key = program.key(sink, &source);
                    if !slots.iter().any(|&(known, _)| known == key) {
                        let material = program.material(key)?;
                        let mesh = sink.mesh(quad_mesh(material));
                        let slot = sink.instance(Instance {
                            mesh,
                            transform: IDENTITY_TRANSFORM,
                            lighting: InstanceLighting::default(),
                            cubemap: None,
                            fade: FadeRange::default(),
                            cluster: None,
                            tags: DrawableTags::FLARE,
                            pick: PickId::NONE,
                            object: None,
                            parts: PartChoice::default(),
                            layer: Layer::Flares,
                        });
                        slots.push((key, slot));
                    }
                    Some(ReflectionMaterial { key, curve_steps: transition_steps(definition, index) })
                }).collect();
                FlareMaterial { _definition: Arc::clone(definition), reflections }
            });
        }
        let portals = cx.level.map(|level| Arc::clone(&level.level.portals));
        Ok((!definitions.is_empty()).then_some(Self { game, level, counter: FlareCounter::for_game(game), definitions, slots, portals }))
    }

    /// `lights`: Halo 3 and ODST submit a light's flare from the lights the view
    /// collected and from no other.
    pub(crate) fn view_of(&self, cx: &ViewContext<'_>, sky: Option<u16>, sky_fade: f32, lights: Option<&CollectedLights>) -> FlaresView {
        let view = &cx.input.view;
        let mut draws = Vec::new();
        let mut quads = QuadList::default();
        let mut sprites = Vec::new();
        let mut next_texel = 0;
        let mut add = |flare: &RunningFlare, input: FlareInput| {
            let lens = &flare.definition;
            let Some(keys) = self.definitions.get(&(Arc::as_ptr(lens) as usize)) else { return };
            if flare.first_person_only || !lens.accepts(&input, view) {
                return;
            }
            sprites.clear();
            let functions = flare.object.filter(|_| flare.source == FlareSourceKind::Attachment)
                .map(|object| cx.world.objects.functions(object));
            flare.sprites_at_input(&input, functions, view, cx.time, [1.0; 2], &mut sprites);
            let patches = patches(lens, &input, view);
            let texels = patches.map(|patch| patch.map(|_| {
                let texel = next_texel;
                next_texel += 1;
                texel
            }));
            let first = quads.records.len() as u32;
            let sort = SortKey::new(view, &MaterialSort::default(), 0, input.position);
            let mut reflected: Vec<(FlareCurveRead, Range<u32>)> = Vec::new();
            for sprite in &sprites {
                if let Some(Some(material)) = keys.reflections.get(usize::from(sprite.reflection)) {
                    if let Some(patch) = texels[0].filter(|_| material.curve_steps != 0) {
                        let curve = FlareCurveRead { patch, function: lens.falloff, steps: material.curve_steps };
                        let at = quads.records.len() as u32;
                        match reflected.last_mut() {
                            Some((same, range)) if *same == curve => range.end = at + 1,
                            Some(_) | None => reflected.push((curve, at..at + 1)),
                        }
                    }
                    let record = QuadRecord::flare(sprite, lens, FlareTexels { texels });
                    quads.push(material.key, sort, record);
                }
            }
            // Keep queries for flares without a drawable reflection as well:
            // Halo 2's sun glow still asks for the count.
            let pace = lens.rules.easing.map(|easing| {
                let rise = if lens.flags.quick_fade_in { easing.quick_rise } else { easing.rise };
                let fall = if lens.flags.quick_fade_out { easing.quick_fall } else { easing.fall };
                FlarePace { rise, fall, out_at_once: easing.out_at_once }
            });
            draws.push(FlareDraw {
                key: flare.key, patches, quads: first..quads.records.len() as u32, rule: FlareVisibilityRule::of(self.game, lens), pace, reflected,
            });
        };
        if let (Some(visible), Some(level)) = (cx.visible, &self.level) {
            for (index, placed) in level.flares().iter().enumerate() {
                if has_place(lights, level.light_of(index).map(CollectedLight::Level))
                    && placed.listing.listed(view, visible, sky)
                    && let Some(mut input) = level.input(index, view, cx.time)
                {
                    if self.game == GameId::Halo2 && matches!(placed.listing, FlareListing::Sky(_)) {
                        input.age = sky_fade;
                    }
                    add(&placed.flare, input);
                }
            }
        }
        let effect_pvs = self.effect_pvs(cx, cx.sim.effects.flares.iter().any(|flare| flare.source == FlareSourceKind::Effect));
        for flare in cx.sim.effects.flares.iter() {
            let light = (flare.source == FlareSourceKind::Light).then_some(CollectedLight::Running(flare.key));
            if !has_place(lights, light) || !self.live_listed(cx, flare, sky, effect_pvs.as_deref()) {
                continue;
            }
            #[cfg(test)]
            crate::harness::drawn_parts::note(crate::harness::drawn_parts::DrawnKind::Flare, flare.key);
            add(flare, flare.input);
        }
        // Base shares are contiguous, including the ones Halo 2's sun glow asks for.
        // The subsequent texels are derived from those counts without drawing
        // another occlusion square for each reflection or its mirror.
        for (_, range) in draws.iter().flat_map(|draw| &draw.reflected) {
            for quad in range.clone() {
                quads.records[quad as usize].axis[0] = next_texel as f32;
            }
            next_texel += 1;
        }
        FlaresView { draws, quads: Arc::new(quads), watches: Vec::new() }
    }

    /// The stored PVS row that chooses which effects submit their flares, in
    /// the games where that is how they are chosen ([`Self::effect_seen`]).
    /// `None`: the walk decides, or there is no effect's flare to choose.
    fn effect_pvs(&self, cx: &ViewContext<'_>, any_effect: bool) -> Option<Arc<[ClusterReference]>> {
        if !any_effect || !matches!(
            self.game,
            GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp
        ) {
            return None;
        }
        let start = cx.visible?.start;
        match cx.world.assets.visibility.as_deref() {
            Some(level) => level.effect_pvs_row(start, cx.input.all_clusters),
            None => effect_pvs_row(self.portals.as_deref()?, start, cx.input.all_clusters),
        }
    }

    /// Whether an effect's flare is submitted, from Halo 2 to Halo 4 and in
    /// Halo 2 Anniversary. An effect is in no view's collection: `effect_update`
    /// marks it dormant when the cluster of its location is not in
    /// `game_globals->cluster_pvs`, the PVS row of the editor camera's
    /// cluster whichever way the camera looks ([`effect_pvs_row`]), and a
    /// dormant effect submits no flare (Halo 4 Sapien 0x140653A90 sets the
    /// bit, 0x140651740 skips its parts' flares at 0x14065199B; Reach Sapien
    /// 0x1405C49D0 sets it, 0x1405C37B0 skips the flares; Halo 3 Sapien
    /// 0x1404FB1C0 sets it, 0x1404FA290 skips them; ODST Sapien 0x140562DF0 and
    /// 0x140561EA0; Halo 2
    /// Anniversary 0x140651970; Halo 2 Sapien 0x7014C0 sets it, 0x701F00
    /// skips it at 0x701F45, the row by `game_get_cluster_pvs` 0x5E76B0 from
    /// the camera's cluster at 0x5E6528).
    ///
    /// From Halo 3 on, an effect on an object is located with the object's
    /// ultimate parent (Halo 3 0x1404F6DA0; Halo 4 0x14064CEC0 through
    /// 0x141210A60); one
    /// `through walls` is never dormant, and one without a location always
    /// is (0x14064E1D0).
    ///
    /// Halo 2 takes the location the same way: an effect on an object copies
    /// the location of the object's ultimate parent (0x700D70 walks the
    /// parents, 0x700DA6 copies its +0x28 location), or none while that
    /// parent is out of the map (0x700DB8); a world effect is located at its
    /// first location's point when it is made (0x6FC1C9). An effect without a
    /// location is dormant too (0x70151C jumps with the dormant answer set).
    /// Halo 2 has no `through walls` test there, but an effect on an object
    /// located in the cluster that owns the sky the camera's cluster sees is
    /// never dormant ([`Halo2LevelFlares::owns_visible_sky`], 0x81D870 at
    /// 0x70152C; the object at 0x701536 to 0x70153C). One on no object goes by
    /// the PVS there as anywhere.
    ///
    /// Not modelled, because they never differ in an editor that plays no
    /// cinematic: the second cluster set (Halo 4 definition flag bit 20 picks
    /// `+0x2CF84` at 0x140653B2D, otherwise `+0x2D384`; Halo 2 definition bit
    /// 2 picks `cluster_pvs` 0x5BE4D0 over `cluster_pvs_local` 0x5BE5D0):
    /// in the interactive editor both are built from the editor camera's
    /// cluster row with the scripted camera's row added (Halo 4 `0x14052A9A0`
    /// called twice by 0x1405321F0, its camera path at 0x14052AA5D; Halo 2
    /// 0x5E64E0 called twice by 0x5EA200, its camera path at 0x5E6528). And a
    /// running cinematic, which keeps every effect awake (Halo 4 0x140574140
    /// at 0x140653AF8; Halo 2 0x6081F0 at 0x701542).
    fn effect_seen(&self, cx: &ViewContext<'_>, flare: &RunningFlare, pvs: &[ClusterReference]) -> bool {
        let state = cx.world.objects;
        let run = cx.sim.effects.started.get(RunId(flare.key.run));
        let halo2 = self.game == GameId::Halo2;
        if !halo2 && run.is_some_and(|run| run.definition.flags.through_walls) {
            return true;
        }
        let location = match run.map(|run| &run.host) {
            Some(EffectHost::Object(host)) if !halo2 => match cx.sim.effects.started.location_on(host.object, state) {
                PartLocation::Cluster(cluster) => Some(cluster),
                PartLocation::Outside | PartLocation::Unknown => None,
            },
            Some(EffectHost::Object(host)) => {
                let root = state.objects().get(host.object).map_or(host.object, |row| row.root);
                state.objects().get(root).and_then(|_| state.row(root).cluster)
            }
            Some(EffectHost::World { cluster, .. }) if halo2 => (*cluster).or(flare.cluster),
            Some(EffectHost::World { .. } | EffectHost::Flight { .. }) | None => flare.cluster,
        };
        let camera = cx.visible.and_then(VisibleLevel::camera_cluster);
        let owned = matches!((&self.level, location), (Some(LevelFlares::H2(level)), Some(cluster)) if level.owns_visible_sky(cluster, camera));
        if kept_by_sky(run.map(|run| &run.host), owned) {
            return true;
        }
        location.is_some_and(|cluster| pvs.contains(&cluster))
    }

    fn live_listed(&self, cx: &ViewContext<'_>, flare: &RunningFlare, sky: Option<u16>, effect_pvs: Option<&[ClusterReference]>) -> bool {
        let state = cx.world.objects;
        if self.level.is_some()
            && matches!(self.game, GameId::Halo4 | GameId::Halo2Amp)
            && matches!(flare.source, FlareSourceKind::Effect | FlareSourceKind::Projectile)
        {
            // A nested or detached part can move away from its effect's
            // owner. A sky effect is listed with that sky, even outside the BSP.
            let owner = cx.sim.effects.started.get(RunId(flare.key.run)).and_then(|run| run.owner);
            let sky_origin = owner.into_iter().chain(flare.object).find_map(|object| {
                let ObjectOrigin::Sky { index } = state.objects().get(object)?.origin else { return None };
                Some(u16::from(index))
            });
            if let Some(index) = sky_origin {
                return sky == Some(index);
            }
        }
        // Its own placement counts, not the one that placement hangs on. Among only the
        // selected, a flare left out shows with any of its family.
        if flare.object.and_then(|object| Some((object, state.objects().get(object)?))).is_some_and(|(object, row)| {
            let root = row.root;
            !carrier_shown_by(Out::of(cx.input), false, state.objects(), object)
                && cx.input.only.as_ref().is_none_or(|slots| {
                    !slots.iter().copied().filter(|&slot| (slot as usize) < cx.world.instances.len()).any(|slot| {
                        cx.world.instance(slot).object.and_then(|object| state.objects().get(object)).is_some_and(|selected| selected.root == root)
                    })
                })
        }) {
            return false;
        }
        let Some(visible) = cx.visible.filter(|_| self.level.is_some()) else { return true };
        match flare.source {
            FlareSourceKind::Light => {
                let lights = &cx.sim.effects.lights;
                let Some(light) = lights.get(flare.key) else { return false };
                let view = &cx.input.view;
                let Some(listing) = light.listing.as_ref().filter(|listing| light_listed(listing, visible)) else { return false };
                let sphere = listing.bounds;
                let far = distance(view.position, sphere.center) * view.fov_scale;
                let uses_priority = matches!(self.game, GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp);
                let priority_visible = !uses_priority || light.policy.never_priority_cull
                    || light.policy.priority.is_none_or(|priority| priority.weight(far, sphere.radius) > 0.0);
                let shown = match (lights.definition(flare.key).map(Arc::as_ref), light.lit.as_ref()) {
                    (Some(LightDefinition::Halo3(definition)), Some(LitLight::Halo3(lit))) => {
                        let (_, distance_fade) = halo3_light_priority(definition.priority, &lit.size_sphere(), view);
                        !definition.first_person_only && halo3_gives_light(lit.color, distance_fade)
                    }
                    _ => lights.flare_fade(flare.key, view.position) > 1e-4,
                };
                priority_visible && shown
            }
            // Halo 2 queues those of an object it collected and of its children
            // (0x8210B0, 0x8208A0), wherever a child itself stands.
            FlareSourceKind::Attachment if self.game == GameId::Halo2 && visible.walk.is_some() => visible.collected_carrier(state, flare.object),
            FlareSourceKind::Attachment => flare.object.is_some_and(|object| {
                let root = state.objects().get(object).map_or(object, |row| row.root);
                let row = state.row(root);
                let classic = matches!(self.game, GameId::HaloCe | GameId::Halo2);
                let row = if classic { state.row(object) } else { row };
                let Some(start) = row.cluster else { return false };
                let partitioned = matches!(self.game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp);
                match self.portals.as_deref().filter(|_| partitioned) {
                    // Halo 3, ODST, Reach, Halo 4 and Halo 2 Anniversary submit
                    // the attachments of each object in the view's collection
                    // (H4 Sapien 0x140C9AF70 walks its objects, H2AMP
                    // 0x140C9E1F0, Reach 0x140BDC8B0; Halo 3
                    // `c_object_renderer::submit_attachments`, Ares
                    // render_objects.cpp:1748), and an object is collected
                    // through every cluster its attached sphere reaches, as
                    // `render_visibility`'s partition does (Halo 3
                    // `object_reconnect_to_map`, Ares objects.cpp:8462; ODST
                    // Sapien 0x1409ED25F passes the object's +0x2C center and
                    // +0x38 radius to `cluster_partition_reconnect`
                    // 0x140CEFD60, which walks them by
                    // `structure_clusters_in_sphere` 0x1406B5FA0). Reach
                    // connects it through the BSPs' super node trees instead,
                    // by three times its radius when it casts a lightmap
                    // shadow (`object_reconnect_to_map` 0x141087650 →
                    // 0x1409E5E60 → 0x1407984C0; `object_clusters_in_sphere`).
                    Some(portals) => {
                        let casts = casts_lightmap_shadow(state.objects(), root);
                        object_clusters_in_sphere(portals, start, state.attached_sphere(root), casts, MAXIMUM_CLUSTERS_PER_OBJECT)
                            .into_iter()
                            .any(|cluster| cluster_listed(cluster, &state.attached_sphere(root), visible))
                    }
                    None => cluster_listed(start, &row.sphere, visible),
                }
            }),
            FlareSourceKind::Effect => match effect_pvs {
                Some(pvs) => self.effect_seen(cx, flare, pvs),
                None => flare.cluster.is_some_and(|cluster| visible.clusters.contains(&cluster)),
            },
            FlareSourceKind::Projectile => flare.cluster.is_some_and(|cluster| visible.clusters.contains(&cluster)),
        }
    }

    fn targets_for<G: FeatureGame>(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        if let Some(view) = G::view_of(cx.game) {
            let flares = G::flares(view);
            let shares: usize = flares.draws.iter().map(|draw| draw.patches.iter().flatten().count() + draw.reflected.len()).sum();
            out.push(shares_target(shares));
        }
    }

    fn stages_for<G: FeatureGame>(&self, cx: &FrameContext<'_>, slot: G::Slot, out: &mut StageList<G>, warm: bool) {
        let Some(game_view) = G::view_of(cx.game) else { return };
        let flares = G::flares(game_view);
        let view = &cx.input.view;
        let mut queries = Vec::new();
        for draw in &flares.draws {
            for (index, patch) in draw.patches.iter().enumerate() {
                let Some(patch) = patch else { continue };
                let expected = draw.rule.samples(patch, view);
                let (least, pace) = draw.rule.counted_by(expected, draw.pace);
                queries.push(FlareQuery {
                    key: (draw.key, index as u8),
                    patch: *patch,
                    expected,
                    fewest: FlareVisibilityRule::fewest(self.game),
                    least,
                    pace,
                });
            }
        }
        // An empty count also drops this view's history for absent flares.
        let reflected = flares.draws.iter().flat_map(|draw| draw.reflected.iter().map(|(curve, _)| *curve)).collect();
        let mut count = StageDesc::hook(StageId::FlareCount, Arc::new(self.counter.of(queries).with_reflections(reflected).watching(flares.watches.clone())));
        count.targets.color.push(COUNTS);
        count.content = Content::Overwrite;
        count.reads.push((TargetRef::Depth, Read::Sample));
        out.push(slot, count);

        let color = match self.game {
            GameId::HaloCe | GameId::Halo2 | GameId::HaloCeSpeartest => TargetRef::Ldr,
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 => TargetRef::Hdr,
        };
        if let Some(stage) = self.draw_stage(flares, view, color, warm) {
            out.push(slot, StageDesc { reads: vec![(COUNTS, Read::Material)], ..stage });
        }
    }

    /// The stage that draws the quads of `flares` into `color`; `None` where
    /// there are none. `warm`: every look, whether it has a quad or not.
    pub(crate) fn draw_stage(&self, flares: &FlaresView, view: &View, color: TargetRef, warm: bool) -> Option<StageDesc> {
        let mut indices = ViewIndices::default();
        let mut instances = Vec::new();
        for &(key, slot) in &self.slots {
            let first = indices.indices.len() as u32;
            for batch in flares.quads.batches.iter().filter(|batch| batch.key == key) {
                indices.indices.extend(quad_indices(batch.first..batch.first + batch.count));
            }
            if warm && first == indices.indices.len() as u32 {
                let dummy = flares.quads.records.len() as u32;
                indices.indices.extend(quad_indices(dummy..dummy + 1));
            }
            let end = indices.indices.len() as u32;
            if first != end {
                indices.runs.push((slot, 0, first..end));
                instances.push((slot, 1.0));
            }
        }
        if instances.is_empty() {
            return None;
        }
        // Runs are searched by (instance, part), not by material order.
        indices.runs.sort_unstable_by_key(|&(slot, part, _)| (slot, part));
        let draw = DrawStage {
            select: Select { tags: DrawableTags::FLARE, pass: PassFilter::All },
            entry: QUADS,
            order: DrawOrder::StateSorted,
            indices: Some(Arc::new(indices)),
            ..DrawStage::default()
        };
        Some(StageDesc {
            targets: TargetSet { color: vec![color], depth: Some(TargetRef::Depth), ..TargetSet::default() },
            depth_read_only: true,
            view: Some(Arc::new(StageView { view: *view, visible: Some(VisibleSet::new(instances, Vec::new())), viewport: None })),
            ..StageDesc::draw(StageId::Flares, draw)
        })
    }
}

impl LayerOutput for FlareFeature {
    fn rebase(&mut self, at: SceneBase) {
        for (_, slot) in &mut self.slots {
            *slot += at.instance;
        }
    }
}

macro_rules! feature {
    ($game:ty, $view:ty, $state:ty, $slot:path, $sky_fade:expr, $lights:expr) => {
        impl FrameFeature<$game> for FlareFeature {
            fn view(&self, cx: &ViewContext<'_>, _state: &mut $state, out: &mut $view) {
                let flares = self.view_of(cx, out.sky, ($sky_fade)(&*out), ($lights)(&*out).as_ref());
                *<$game as FeatureGame>::flares_mut(out) = flares;
            }

            fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
                self.targets_for::<$game>(cx, out);
            }

            fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<$game>) {
                self.stages_for(cx, $slot, out, false);
            }

            fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<$game>) {
                self.stages_for(cx, $slot, out, true);
            }
        }
    };
}

feature!(Halo1Game, Halo1View, Halo1ViewState, Halo1Slot::LensFlares, |_| 0.0, |_| None);
feature!(Halo2Game, Halo2View, Halo2ViewState, Halo2Slot::LensFlares, |view: &Halo2View| view.fog.sky_alpha, |_| None);
feature!(Halo3Game, Halo3View, Halo3ViewState, Halo3Slot::LensFlares, |_| 0.0, |view: &Halo3View| view.lights.collected.clone());
feature!(ReachGame, ReachView, ReachViewState, ReachSlot::LensFlares, |_| 0.0, |_| None);
feature!(Halo4Game, Halo4View, Halo4ViewState, Halo4Slot::LensFlares, |_| 0.0, |_| None);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::rasterizer_occlusion_queries::count_patch;

    #[test]
    fn the_edge_hides_part_of_the_patch_in_every_view() {
        let view = View { size: [120, 80], ..View::default() };
        let patch = FlarePatch {
            corners: [[0.5, -0.5, 0.5, 1.0], [0.5, 0.5, 0.5, 1.0], [1.5, 0.5, 0.5, 1.0], [1.5, -0.5, 0.5, 1.0]],
            bias: 0.0,
        };
        let count = count_patch(|_| 0.0, view.size, &patch);
        let rule = FlareVisibilityRule { expected: ExpectedSamples::Odst, least: 0.05, test: FlareTest::Box };
        assert_eq!(count.passed, 1200);
        assert_eq!(rule.share(GameId::Halo3Odst, count.passed, &patch, &view), 0.5);
    }

    /// Reach and Halo 4 count a patch as 10 samples at least, seen and expected
    /// alike (Reach Sapien 0x140B94F72, Halo 4 Sapien 0x140C2D87D); ODST as 1.
    /// Halo 4 expects 2.5 samples a pixel, cut to a whole number (0x140C2C8C5);
    /// Reach a sample a pixel, cut alike (0x140B93FF6).
    #[test]
    fn reach_and_halo4_count_ten_samples_at_least() {
        let mut view = View { size: [128, 128], ..View::default() };
        (view.projection[0][0], view.projection[1][1]) = (1.0, 1.0);
        // 10 by 10.25 pixels.
        let patch = FlarePatch {
            corners: [[0.0, 0.0, 0.5, 1.0], [0.0, 0.16015625, 0.5, 1.0], [0.15625, 0.16015625, 0.5, 1.0], [0.15625, 0.0, 0.5, 1.0]],
            bias: 0.0,
        };
        let reach = FlareVisibilityRule { expected: ExpectedSamples::Reach, least: 0.05, test: FlareTest::Box };
        let odst = FlareVisibilityRule { expected: ExpectedSamples::Odst, ..reach };
        let halo4 = FlareVisibilityRule { expected: ExpectedSamples::Halo4, ..reach };
        assert_eq!(reach.samples(&patch, &view), 102.0);
        assert_eq!(odst.samples(&patch, &view), 100.0);
        assert_eq!(halo4.samples(&patch, &view), 256.0);
        // 3 samples count as 10: a share of about 0.1, over the least.
        assert!((reach.share(GameId::HaloReach, 3, &patch, &view) - 10.0 / 102.0).abs() < 1e-6);
        assert_eq!(odst.share(GameId::Halo3Odst, 3, &patch, &view), 0.0, "3 of 100 is under the least");
        assert_eq!(halo4.share(GameId::Halo4, 20, &patch, &view), 20.0 / 256.0);
        // The count on the GPU takes the same floor.
        assert_eq!(FlareVisibilityRule::fewest(GameId::HaloReach), 10.0);
        assert_eq!(FlareVisibilityRule::fewest(GameId::Halo3Odst), 1.0);
    }

    /// Halo 4 Sapien 0x140C2C819: half an odd view is cut to a whole pixel
    /// before it caps a half side; then 2.5 samples a pixel (0x140C2C861).
    /// Control: an even view caps at its exact half.
    #[test]
    fn halo4_caps_a_half_side_at_whole_pixels() {
        // Across the whole width, 10.25 pixels high.
        let patch = FlarePatch {
            corners: [[-1.0, 0.0, 0.5, 1.0], [-1.0, 0.16015625, 0.5, 1.0], [1.0, 0.16015625, 0.5, 1.0], [1.0, 0.0, 0.5, 1.0]],
            bias: 0.0,
        };
        let halo4 = FlareVisibilityRule { expected: ExpectedSamples::Halo4, least: 0.05, test: FlareTest::Box };
        let view = |width, focal| {
            let mut view = View { size: [width, 128], ..View::default() };
            (view.projection[0][0], view.projection[1][1]) = (focal, focal);
            view
        };
        assert_eq!(halo4.samples(&patch, &view(11, 1.0)), (10.0f32 * 5.0 * 5.125).trunc());
        assert_eq!(halo4.samples(&patch, &view(12, 1.0)), (10.0f32 * 6.0 * 5.125).trunc());
        // The projection's scale takes no part: the same pixels under twice the
        // scale are half as large a flare (0x140C2B7C9), here 3 by 2.5625.
        assert_eq!(halo4.samples(&patch, &view(12, 2.0)), (10.0f32 * 3.0 * 2.5625).trunc());
    }

    #[test]
    fn halo3_caps_expected_sides_but_does_not_clip_their_center() {
        let mut view = View { size: [120, 80], ..View::default() };
        view.projection[0][0] = 1.0;
        view.projection[1][1] = 1.0 / 0.3796_f32.tan();
        let patch = FlarePatch {
            corners: [[0.0, -0.5, 0.5, 1.0], [0.0, 0.5, 0.5, 1.0], [4.0, 0.5, 0.5, 1.0], [4.0, -0.5, 0.5, 1.0]],
            bias: 0.0,
        };
        let halo3 = FlareVisibilityRule { expected: ExpectedSamples::Halo3, least: 0.05, test: FlareTest::Box };
        let area = FlareVisibilityRule { expected: ExpectedSamples::Area, ..halo3 };
        let expected = halo3.samples(&patch, &view);
        // 60 across, capped, and 20 down without the projection's scale.
        assert!(expected == expected.trunc() && (expected - 10.0 * 60.0 * 20.0 * 0.3796_f32.tan()).abs() <= 1.0, "{expected}");
        assert_eq!(area.samples(&patch, &view), 9_600.0);
    }

    /// Halo 2 Sapien 0xA993E0 counts a patch under a pixel as 0 expected and
    /// 0xAA2760 shares it 0 at once (0xAA2AE0), past its fade. Halo CE floors
    /// its half sides at a pixel (0x61C1AC), so the same patch counts 4.
    #[test]
    fn a_halo2_patch_under_a_pixel_shares_nothing() {
        let view = View { size: [128, 128], ..View::default() };
        let ndc = |pixel: f32| pixel / 64.0 - 1.0;
        let at = |x: f32, y: f32| [ndc(x), ndc(y), 0.5, 1.0];
        // Half a pixel by half a pixel.
        let patch = FlarePatch { corners: [at(10.25, 30.25), at(10.25, 30.75), at(10.75, 30.75), at(10.75, 30.25)], bias: 0.0 };
        let halo2 = FlareVisibilityRule { expected: ExpectedSamples::Halo2, least: 0.0, test: FlareTest::Box };
        assert_eq!(halo2.samples(&patch, &view), 0.0);
        assert_eq!(halo2.share(GameId::Halo2, 1, &patch, &view), 0.0);
        let pace = Some(FlarePace { rise: 0.125, fall: 0.5, out_at_once: false });
        assert_eq!(halo2.counted_by(0.0, pace), (1.0, None));
        assert_eq!(halo2.counted_by(4.0, pace), (0.0, pace));
        // Control: a whole pixel counts and shows.
        let pixel = FlarePatch { corners: [at(10.0, 30.0), at(10.0, 31.0), at(11.0, 31.0), at(11.0, 30.0)], bias: 0.0 };
        assert_eq!(halo2.samples(&pixel, &view), 1.0);
        assert_eq!(halo2.share(GameId::Halo2, 1, &pixel, &view), 1.0);
        let halo1 = FlareVisibilityRule { expected: ExpectedSamples::Halo1, ..halo2 };
        assert_eq!(halo1.samples(&patch.on_whole_pixels(view.size), &view), 4.0);
    }

    /// Each game cuts its expected count to whole samples its own way: Halo CE
    /// counts its whole-pixel rectangle (Sapien 0x61C160), Halo 2 cuts the
    /// area (0xA99B46), Halo 3 cuts its scaled count (0x140836C9F), ODST cuts
    /// each edge of a rectangle about the pixel middle (0x1408C4061), Reach
    /// cuts the area (0x140B93FF6).
    #[test]
    fn each_game_cuts_its_expected_count_to_whole_samples() {
        let mut view = View { size: [128, 128], ..View::default() };
        view.projection[0][0] = 1.0;
        view.projection[1][1] = 1.0 / 0.3796_f32.tan();
        // Pixels 10.25 to 20.75 across, 30.125 to 40.875 up from the first row.
        let ndc = |pixel: f32| pixel / 64.0 - 1.0;
        let at = |x: f32, y: f32| [ndc(x), ndc(y), 0.5, 1.0];
        let patch = FlarePatch { corners: [at(10.25, 30.125), at(10.25, 40.875), at(20.75, 40.875), at(20.75, 30.125)], bias: 0.0 };
        let rule = |expected| FlareVisibilityRule { expected, least: 0.0, test: FlareTest::Box };
        assert_eq!(rule(ExpectedSamples::Area).samples(&patch, &view), 112.875);
        assert_eq!(rule(ExpectedSamples::Halo2).samples(&patch, &view), 112.0);
        assert_eq!(rule(ExpectedSamples::Reach).samples(&patch, &view), 112.0);
        assert_eq!(rule(ExpectedSamples::Halo3).samples(&patch, &view), 112.0);
        // Middle 15.0 and 92.0 from the top: edges 9 to 20 and 86 to 97.
        assert_eq!(rule(ExpectedSamples::Odst).samples(&patch, &view), 121.0);
        // CE's patch is first put on whole pixels: 10 to 20 and 30 to 40.
        let whole = patch.on_whole_pixels(view.size);
        assert_eq!(rule(ExpectedSamples::Halo1).samples(&whole, &view), 100.0);
        // Reach caps each half side at half the view's, a whole number.
        let wide = FlarePatch { corners: [at(-100.0, 30.125), at(-100.0, 40.875), at(300.0, 40.875), at(300.0, 30.125)], bias: 0.0 };
        assert_eq!(rule(ExpectedSamples::Reach).samples(&wide, &view), 1376.0);
    }

    use blam_sim::animations::clip_poses::ObjectClips;
    use blam_sim::effects::lens_flares::{FlareReflection, FlareRules};
    use blam_sim::objects::object_placement::{LevelObjects, ObjectIndex, test_placed_object};
    use blam_sim::objects::object_states::ObjectStates;
    use blam_sim::structures::structure_bsp_constants::ClusterReference;
    use blam_sim::tag_files::test_kits;
    use blam_tags::math::matrix_math::translation;

    use crate::render::render_layer_filter::LevelLayers;
    use crate::render::render_scene::Scene;
    use crate::render::render_world::{RenderWorld, WorldRef};
    use crate::render::views::render_view_frame::{ExposureValue, ViewInput};

    fn at(cluster: u16) -> ClusterReference {
        ClusterReference { bsp: 0, cluster }
    }

    /// Object 0 at x = 5 in cluster 0, object 1 at x = 14 in cluster 1 whose
    /// root is object 0, and object 2 at x = 30 in cluster 2. None has a model:
    /// no mesh of theirs is ever drawn.
    fn world_of(game: GameId) -> RenderWorld {
        let placed = |x: f32, cluster: u16, root: u32| {
            let mut object = test_placed_object(0, "", translation([x, 0.0, 0.0]));
            object.model = None;
            object.cluster = Some(at(cluster));
            object.root = ObjectIndex(root);
            object
        };
        let objects = LevelObjects { game, objects: vec![placed(5.0, 0, 0), placed(14.0, 1, 0), placed(30.0, 2, 2)], ..LevelObjects::default() };
        let tags = test_kits::documents(game, Vec::new()).tags();
        let mut world = RenderWorld::of_scene(game, Scene::default());
        world.objects = Arc::new(ObjectStates::new(Arc::new(objects), &ObjectClips::new(&tags)));
        world
    }

    /// A level's flares with no placed flare of its own and no material.
    fn level_feature(game: GameId) -> FlareFeature {
        FlareFeature {
            game,
            level: Some(LevelFlares::Later(LaterLevelFlares::default())),
            counter: FlareCounter::for_game(game),
            definitions: HashMap::new(),
            slots: Vec::new(),
            portals: None,
        }
    }

    fn running(source: FlareSourceKind, object: Option<u32>, cluster: Option<u16>) -> RunningFlare {
        RunningFlare {
            key: PartKey { run: 0, slot: 0 },
            definition: Arc::new(LensFlareDefinition::bare(&FlareRules::HALO4, vec![FlareReflection::bare()])),
            object: object.map(ObjectIndex),
            cluster: cluster.map(at),
            input: FlareInput { position: [0.0; 3], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], color: [1.0; 3], scale: 1.0, age: 0.0, light_scale: 1.0 },
            source,
            first_person_only: false,
        }
    }

    fn reached(clusters: &[u16]) -> VisibleLevel {
        VisibleLevel { clusters: clusters.iter().copied().map(at).collect(), ..VisibleLevel::default() }
    }

    /// Which of `flares` a view whose walk reached `clusters` lists.
    fn live_listed(game: GameId, flares: &[RunningFlare], clusters: &[u16]) -> Vec<bool> {
        listed_in(&world_of(game), &level_feature(game), flares, &reached(clusters))
    }

    /// Which of `flares` `feature` lists in `world` for a view that found
    /// `visible`.
    fn listed_in(world: &RenderWorld, feature: &FlareFeature, flares: &[RunningFlare], visible: &VisibleLevel) -> Vec<bool> {
        listed_by(world, feature, flares, visible, &input_leaving_out(&[]))
    }

    fn input_leaving_out(left_out: &[u32]) -> ViewInput {
        ViewInput {
            view: View::default(),
            layers: LevelLayers::ALL_ON,
            color: None,
            all_clusters: false,
            app_frame: 1,
            overlay: Arc::default(),
            labels: None,
            hidden: Arc::default(),
            left_out: left_out.iter().copied().map(ObjectIndex).collect(),
            only: None,
            studio: None,
        }
    }

    /// [`listed_in`] for a view with `input`.
    fn listed_by(world: &RenderWorld, feature: &FlareFeature, flares: &[RunningFlare], visible: &VisibleLevel, input: &ViewInput) -> Vec<bool> {
        let cx = ViewContext {
            grain_frame: 0,
            world: WorldRef { assets: &world.assets, instances: &world.instances, objects: &world.objects },
            sim: &world.sim,
            input,
            time: 0.0,
            dt: 0.0,
            visible: Some(visible),
            exposure: ExposureValue { value: 1.0, stops: 0.0, settled: true },
        };
        let effect_pvs = feature.effect_pvs(&cx, true);
        flares.iter().map(|flare| feature.live_listed(&cx, flare, None, effect_pvs.as_deref())).collect()
    }

    /// Halo 3 Sapien `0x140840B70` submits the flares of the collected lights.
    #[test]
    fn a_light_without_a_place_in_the_view_has_no_flare() {
        let placed = |index| CollectedLight::Level(LightSource::Scenario(index));
        let running = |slot| CollectedLight::Running(PartKey { run: 0, slot });
        let lights = CollectedLights::new((0..60).map(placed).chain([running(0)]));
        assert!(has_place(Some(&lights), Some(placed(59))) && has_place(Some(&lights), Some(running(0))), "however many there are");
        assert!(!has_place(Some(&lights), Some(running(1))), "one never collected");
        assert!(has_place(Some(&lights), None), "a flare of no light");
        assert!(has_place(None, Some(running(1))), "a view that collects no lights leaves none out");
    }

    /// Halo 2: a scenario light's flare follows the clusters its light is
    /// listed in, an object's attachment the cluster of that object itself
    /// (`light_submit_lens_flares` by the lights the view collected, M
    /// `0x9F9790` → `0x8131E0` → `0x9F7E00`; `render_submit_object_attachments`
    /// by its objects, `0x819EE0` → `0x813240` → `0x8208A0`). The child
    /// (object 1) is placed in cluster 1, but a child is located where its
    /// root is (`ObjectStates` gives every object of a family its root's
    /// cluster), so its flare follows its root's cluster 0.
    #[test]
    fn a_flare_is_submitted_with_the_light_or_object_it_hangs_on() {
        let light = FlareListing::Light(LightListing {
            bounds: BoundingSphere { center: [9.0, 0.0, 0.0], radius: 1.0 },
            clusters: Arc::from([at(0), at(1)].as_slice()),
        });
        let view = View::default();
        let lit = |clusters: &[u16]| light.listed(&view, &reached(clusters), None);
        assert_eq!([lit(&[0]), lit(&[1]), lit(&[2]), lit(&[])], [true, true, false, false]);

        let attachments = [running(FlareSourceKind::Attachment, Some(1), None), running(FlareSourceKind::Attachment, Some(2), None)];
        assert_eq!(live_listed(GameId::Halo2, &attachments, &[0]), [true, false], "by its root's cluster");
        assert_eq!(live_listed(GameId::Halo2, &attachments, &[1]), [false, false], "not by the cluster it was placed in");
        assert_eq!(live_listed(GameId::Halo2, &attachments, &[2]), [false, true]);
        assert_eq!(live_listed(GameId::Halo2, &attachments, &[]), [false, false]);
    }

    /// Halo 4: an attachment is submitted with its object's ultimate parent
    /// (H4 Sapien 0x140C9AF70, H2AMP Sapien 0x140C9E1F0), whatever mesh the
    /// object draws: none here. A light's flare goes by the clusters its own
    /// bounds are listed in, a sky's by the sky alone.
    #[test]
    fn owners_are_collected_by_their_clusters_not_their_meshes() {
        let attachments = [running(FlareSourceKind::Attachment, Some(1), None), running(FlareSourceKind::Attachment, Some(2), None)];
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            assert_eq!(live_listed(game, &attachments, &[0]), [true, false], "{game:?}: the child goes with its root");
            assert_eq!(live_listed(game, &attachments, &[2]), [false, true], "{game:?}");
            assert_eq!(live_listed(game, &attachments, &[]), [false, false], "{game:?}");
        }

        let view = View::default();
        let light = FlareListing::Light(LightListing {
            bounds: BoundingSphere { center: [9.0, 0.0, 0.0], radius: 2.0 },
            clusters: Arc::from([at(1)].as_slice()),
        });
        assert!(light.listed(&view, &reached(&[1]), None), "where its bounds are listed");
        assert!(!light.listed(&view, &reached(&[2]), None), "not where its object is");
        let sky = FlareListing::Sky(0);
        assert!(sky.listed(&view, &reached(&[]), Some(0)), "a sky's flare asks for no cluster");
        assert!(!sky.listed(&view, &reached(&[0, 1, 2]), Some(1)));
        assert!(!sky.listed(&view, &reached(&[0, 1, 2]), None));
        assert!(FlareListing::Always.listed(&view, &reached(&[]), None));
    }

    /// A placement can hang on another (Halo 3 on). Object 1 hangs on object 0:
    /// each one's flare goes with its own placement, as its geometry does.
    #[test]
    fn a_flare_is_left_out_with_its_own_placement() {
        let game = GameId::Halo3;
        let mut world = world_of(game);
        let mut objects = LevelObjects::clone(world.objects.objects());
        for (at, row) in objects.objects.iter_mut().enumerate() {
            row.origin = ObjectOrigin::Placed { created: at as u32, placement: at as u32 };
        }
        objects.objects[1].parent = Some(ObjectIndex(0));
        let tags = test_kits::documents(game, Vec::new()).tags();
        world.objects = Arc::new(ObjectStates::new(Arc::new(objects), &ObjectClips::new(&tags)));
        let flares = [0, 1, 2].map(|object| running(FlareSourceKind::Attachment, Some(object), None));
        let listed = |left_out: &[u32]| listed_by(&world, &level_feature(game), &flares, &reached(&[0, 1, 2]), &input_leaving_out(left_out));
        assert_eq!(listed(&[]), [true, true, true]);
        assert_eq!(listed(&[0]), [false, true, true], "the parent alone");
        assert_eq!(listed(&[1]), [true, false, true], "the child alone");
        assert_eq!(listed(&[0, 1]), [false, false, true]);
    }

    /// An effect's flare is listed by the cluster of the effect itself, not by
    /// the object it runs on. Object 2 is in cluster 2; its effect stands in
    /// cluster 0. The control: the same object's attachment goes by the object.
    #[test]
    fn an_effect_is_seen_by_its_location_not_by_its_object() {
        let flares = [running(FlareSourceKind::Effect, Some(2), Some(0)), running(FlareSourceKind::Attachment, Some(2), None)];
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            assert_eq!(live_listed(game, &flares, &[0]), [true, false], "{game:?}");
            assert_eq!(live_listed(game, &flares, &[2]), [false, true], "{game:?}");
        }
        let lost = [running(FlareSourceKind::Effect, Some(2), None)];
        assert_eq!(live_listed(GameId::Halo4, &lost, &[0, 1, 2]), [false], "an effect in no cluster");
    }

    /// Three clusters along x, joined by square portals at x = 10 and x = 20.
    /// The stored PVS of cluster 0 holds clusters 0 and 2, not 1.
    fn three_rooms() -> PortalGraph {
        use blam_sim::scenario::scenario_pvs::ZoneSetPvs;
        use blam_sim::visibility::visibility_collection::{BspPortals, ClusterPortals, Portal, PortalFlags};
        use blam_tags::math::RealPlane3d;
        let mut bsp = BspPortals { index: 0, clusters: vec![ClusterPortals::default(); 3], ..BspPortals::default() };
        for i in 0..2_u16 {
            let x = 10.0 * f32::from(i + 1);
            let corner = |y: f32, z: f32| RealPoint3d { x, y, z };
            bsp.portals.push(Portal {
                back: i,
                front: i + 1,
                plane: RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: x },
                vertices: vec![corner(-5.0, -5.0), corner(5.0, -5.0), corner(5.0, 5.0), corner(-5.0, 5.0)],
                flags: PortalFlags::default(),
                centroid: corner(0.0, 0.0),
                radius: 50f32.sqrt(),
            });
            bsp.clusters[usize::from(i)].portals.push(i);
            bsp.clusters[usize::from(i) + 1].portals.push(i);
        }
        let mut pvs = ZoneSetPvs::of_clusters(&[(0, 3)]);
        for (from, to) in [(0, 0), (0, 2), (1, 1), (2, 2), (2, 0)] {
            pvs.set_visible(at(from), at(to), true);
        }
        PortalGraph { bsps: vec![bsp], zone_set_pvs: Some(Arc::new(pvs)), ..PortalGraph::default() }
    }

    fn three_rooms_feature(game: GameId) -> FlareFeature {
        FlareFeature { portals: Some(Arc::new(three_rooms())), ..level_feature(game) }
    }

    /// [`three_rooms`] as a Reach level: each room 10 across in x, and one
    /// supernode whose root lists both portals when `listed`, none
    /// otherwise.
    fn three_rooms_reach(listed: bool) -> PortalGraph {
        use blam_sim::physics::bsp3d::KdSupernode;
        use blam_sim::structures::structure_super_nodes_reach::{StructureSuperNodes, SuperNodeMapping, SuperNodeTraversalGeometry};
        use blam_tags::game::GameFamily;
        use blam_tags::math::RealBounds;
        let mut g = three_rooms();
        let span = |lower: f32, upper: f32| RealBounds { lower, upper };
        for (i, cluster) in g.bsps[0].clusters.iter_mut().enumerate() {
            let x = 10.0 * i as f32;
            cluster.bounds = Some([span(x, x + 10.0), span(-5.0, 5.0), span(-5.0, 5.0)]);
        }
        let portal_indices = if listed { vec![0, 1] } else { Vec::new() };
        g.bsps[0].super_nodes = Some(Arc::new(StructureSuperNodes {
            super_nodes: vec![KdSupernode::default()],
            mappings: vec![SuperNodeMapping { has_traversal_geometry_mask: 1, first_traversal_geometry_index: 0 }],
            traversal_geometry: vec![SuperNodeTraversalGeometry { portal_indices, seam_indices: Vec::new() }],
        }));
        PortalGraph { family: Some(GameFamily::Reach), ..g }
    }

    /// Halo 2 0x701536 to 0x70153C: in the cluster that owns the visible sky it is
    /// the effect with an object that stays awake.
    #[test]
    fn the_sky_keeps_only_an_effect_on_an_object_awake() {
        use blam_sim::objects::object_markers::{Follow, MarkerAt};
        let on_object = EffectHost::Object(MarkerAt { object: ObjectIndex(0), marker: None, node: 0, local: IDENTITY_TRANSFORM, follow: Follow::Node });
        let on_none = EffectHost::World { frame: IDENTITY_TRANSFORM, cluster: Some(at(1)) };
        assert!(kept_by_sky(Some(&on_object), true));
        assert!(!kept_by_sky(Some(&on_object), false));
        assert!(!kept_by_sky(Some(&on_none), true));
        assert!(!kept_by_sky(None, true));
    }

    /// Every game from Halo 2 to Halo 4 submits an effect's flare while
    /// the cluster of its location is in the stored PVS row of the camera's
    /// cluster, whatever the portal walk reached (`effect_update`: H2 Sapien
    /// 0x7014C0, H3 Sapien 0x1404FB1C0, ODST Sapien 0x140562DF0, Reach Sapien 0x1405C49D0, H4 Sapien 0x140653A90, H2AMP Sapien 0x140651970). The camera
    /// stands in cluster 0; the walk reached clusters 0 and 1.
    #[test]
    fn an_effects_flare_follows_the_cameras_pvs_not_the_walk() {
        let flares = [
            running(FlareSourceKind::Effect, None, Some(2)),
            running(FlareSourceKind::Effect, None, Some(1)),
            running(FlareSourceKind::Effect, None, Some(0)),
            running(FlareSourceKind::Effect, None, None),
        ];
        let walked = VisibleLevel { start: Some(at(0)), ..reached(&[0, 1]) };
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            let listed = listed_in(&world_of(game), &three_rooms_feature(game), &flares, &walked);
            assert_eq!(listed, [true, false, true, false], "{game:?}: an effect without a location is dormant");
        }
        let listed = listed_in(&world_of(GameId::Halo2), &three_rooms_feature(GameId::Halo2), &flares, &walked);
        assert_eq!(listed, [true, false, true, false], "Halo 2: an effect without a location is dormant too");

        // A camera that was never in a cluster has an empty row.
        let nowhere = VisibleLevel { start: None, ..reached(&[0, 1]) };
        let listed = listed_in(&world_of(GameId::Halo4), &three_rooms_feature(GameId::Halo4), &flares, &nowhere);
        assert_eq!(listed, [false; 4]);
    }

    /// Halo 3, ODST, Reach, Halo 4 and Halo 2 Anniversary collect an object,
    /// and so submit its attachments' flares, through every cluster its
    /// sphere reaches from the one that holds it (H4 Sapien 0x140C9AF70 over
    /// the collection's objects; ODST Sapien 0x1409ED25F connects an object
    /// by its sphere; Reach Sapien 0x141087650 through the BSP's super node
    /// tree, 0x1407984C0). Object 0 stands in cluster 0 at x = 8, 3 across:
    /// its sphere reaches over the portal at x = 10 into cluster 1. Object 1
    /// stands alone in cluster 2.
    #[test]
    fn an_attachment_is_seen_from_every_cluster_its_object_reaches() {
        let world = |game: GameId| {
            let placed = |x: f32, radius: f32, cluster: u16, index: u32| {
                let mut object = test_placed_object(0, "", translation([x, 0.0, 0.0]));
                object.model = None;
                object.sphere = BoundingSphere { center: [x, 0.0, 0.0], radius };
                object.cluster = Some(at(cluster));
                object.root = ObjectIndex(index);
                object
            };
            let objects = LevelObjects { game, objects: vec![placed(8.0, 3.0, 0, 0), placed(30.0, 1.0, 2, 1)], ..LevelObjects::default() };
            let tags = test_kits::documents(game, Vec::new()).tags();
            let mut world = RenderWorld::of_scene(game, Scene::default());
            world.objects = Arc::new(ObjectStates::new(Arc::new(objects), &ObjectClips::new(&tags)));
            world
        };
        let flares = [running(FlareSourceKind::Attachment, Some(0), None), running(FlareSourceKind::Attachment, Some(1), None)];
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::Halo4, GameId::Halo2Amp] {
            let listed = |clusters: &[u16]| listed_in(&world(game), &three_rooms_feature(game), &flares, &reached(clusters));
            assert_eq!(listed(&[1]), [true, false], "{game:?}: from the cluster its sphere reaches");
            assert_eq!(listed(&[0]), [true, false], "{game:?}");
            assert_eq!(listed(&[2]), [false, true], "{game:?}");
        }
        // Reach crosses the portal only where its super node tree lists it.
        for (listed, seen) in [(true, [true, false]), (false, [false, false])] {
            let feature = FlareFeature { portals: Some(Arc::new(three_rooms_reach(listed))), ..level_feature(GameId::HaloReach) };
            assert_eq!(listed_in(&world(GameId::HaloReach), &feature, &flares, &reached(&[1])), seen, "Reach, portals listed: {listed}");
        }
        // The control: Halo 2 goes by the object's own cluster.
        let listed = listed_in(&world(GameId::Halo2), &three_rooms_feature(GameId::Halo2), &flares, &reached(&[1]));
        assert_eq!(listed, [false, false], "Halo 2");
    }

    /// Halo 2 queues the flares of the objects that the view collected (0x8210B0
    /// goes through the children, 0x8208A0 queues), whatever clusters it
    /// reached.
    #[test]
    fn a_halo2_attachment_is_seen_with_the_root_of_its_object() {
        use crate::render::render_visibility::Walk;
        use blam_sim::visibility::visibility_projections_and_volumes::VisibilityProjection;
        use blam_tags::math::RealVector3d;
        let mut child = test_placed_object(0, "", translation([90.0, 0.0, 0.0]));
        child.parent = Some(ObjectIndex(0));
        let other = blam_sim::objects::object_placement::LevelObject { root: ObjectIndex(2), ..test_placed_object(0, "", translation([0.0; 3])) };
        let objects = vec![test_placed_object(0, "", translation([0.0; 3])), child, other];
        let tags = test_kits::documents(GameId::Halo2, Vec::new()).tags();
        let mut world = RenderWorld::of_scene(GameId::Halo2, Scene::default());
        world.objects = Arc::new(ObjectStates::new(Arc::new(LevelObjects { game: GameId::Halo2, objects, ..LevelObjects::default() }), &ObjectClips::new(&tags)));
        let walk = Walk {
            region: Default::default(),
            projection: VisibilityProjection {
                position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
                forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
                up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
                tan_half: [1.0; 2],
                z_near: 0.1,
                z_far: None,
            },
            far: None,
            roots: vec![ObjectIndex(0)],
            casters: Vec::new(),
            listed: Vec::new(),
        };
        let visible = VisibleLevel { walk: Some(Arc::new(walk)), ..reached(&[0]) };
        let flares = [0, 1, 2].map(|object| running(FlareSourceKind::Attachment, Some(object), None));
        assert_eq!(listed_in(&world, &three_rooms_feature(GameId::Halo2), &flares, &visible), [true, true, false]);
    }

    /// ODST, Reach and Halo 4 draw a flare only with a share over 0.05.
    #[test]
    fn a_share_of_a_twentieth_or_less_draws_nothing() {
        let view = View { size: [100, 100], ..View::default() };
        // 20 by 20 pixels.
        let patch = FlarePatch { corners: [[0.0, 0.0, 0.5, 1.0], [0.0, 0.4, 0.5, 1.0], [0.4, 0.4, 0.5, 1.0], [0.4, 0.0, 0.5, 1.0]], bias: 0.0 };
        for (game, rules) in [(GameId::Halo3Odst, &FlareRules::ODST), (GameId::HaloReach, &FlareRules::REACH), (GameId::Halo4, &FlareRules::HALO4)] {
            let rule = FlareVisibilityRule::of(game, &LensFlareDefinition::bare(rules, vec![FlareReflection::bare()]));
            assert_eq!(rule.least, 0.05, "{game:?}");
            let expected = rule.samples(&patch, &view);
            let at_least = (expected * 0.05).floor() as u32;
            assert_eq!(rule.share(game, at_least, &patch, &view), 0.0, "{game:?}: {at_least} of {expected}");
            assert!(rule.share(game, at_least + 2, &patch, &view) > 0.05, "{game:?}");
        }
    }
}
