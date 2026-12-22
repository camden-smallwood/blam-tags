//! Lens flare collection and drawing, shared by levels and object previews.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::effects::effect_world::PartKey;
use blam_sim::effects::effects::started::RunId;
use blam_sim::effects::flare_world::{FlareSourceKind, RunningFlare};
use blam_sim::effects::lens_flares::{FlareInput, FlareMath, LensFlareDefinition};
use blam_sim::objects::light_definitions::{LightDefinition, LitLight};
use blam_sim::objects::light_locations::LightListing;
use blam_sim::objects::light_priority::LightPriority;
use blam_sim::objects::object_placement::ObjectOrigin;
use blam_sim::render::camera_fx_settings::{ExposureStops, SelfIllum, WHITE_POINT_SCALE};
use blam_sim::render::render_lens_flares::{FlareListing, LaterLevelFlares, LevelFlare};
use blam_sim::render::render_lens_flares_halo2::Halo2LevelFlares;
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::{BoundingSphere, SphereTest, sphere_test};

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
use crate::render::render_quad_batches::{FlareTexels, QuadKey, QuadList, QuadLook, QuadProgram, QuadRecord, QuadSource, quad_indices, quad_mesh};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_sort::SortKey;
use crate::render::render_stages::{
    Content, DrawOrder, DrawStage, PassFilter, Read, Select, StageDesc, StageView, TargetDesc, TargetRef, TargetSet, ViewIndices,
};
use crate::render::render_view_features::{FeatureGame, FlaresView};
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExpectedSamples {
    Area,
    Halo3,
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
        let (expected, least) = match game {
            GameId::Halo3 => (ExpectedSamples::Halo3, 0.05),
            GameId::Halo3Odst | GameId::HaloReach => (ExpectedSamples::Area, 0.05),
            GameId::Halo4 | GameId::Halo2Amp => (ExpectedSamples::Halo4, 0.05),
            GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 => (ExpectedSamples::Area, 0.0),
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
            // Halo 3 Sapien 0x140836330 caps each half side, not the
            // rectangle's intersection with the viewport.
            ExpectedSamples::Halo3 => {
                let x = x.min(view.size[0] as f32 * 0.5);
                let y = y.min(view.size[1] as f32 * 0.5);
                (10.0 * x * y * (0.3796_f32.tan() * view.projection[1][1].abs()).powi(2)).max(1.0)
            }
            ExpectedSamples::Halo4 => (2.5 * area).max(10.0),
        }
    }

    fn fewest(game: GameId) -> f32 {
        match game {
            GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => 10.0,
            GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 => 1.0,
        }
    }

    pub fn share(&self, passed: u32, patch: &FlarePatch, view: &View) -> f32 {
        if self.test == FlareTest::None {
            return 1.0;
        }
        let fewest = if self.expected == ExpectedSamples::Halo4 { 10.0 } else { 1.0 };
        shown_share(passed as f32, self.samples(patch, view), fewest, self.least)
    }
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
}

/// The level's own placements and all the materials any live flare can use.
pub struct FlareFeature {
    game: GameId,
    level: Option<LevelFlares>,
    counter: FlareCounter,
    definitions: HashMap<usize, FlareMaterial>,
    // One instance per material, in first-use order.
    slots: Vec<(QuadKey, u32)>,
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

impl FlareFeature {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let game = cx.known_game()?;
        let mut notes = Vec::new();
        let level = cx.level.map(|level| match game {
            GameId::HaloCe => LevelFlares::Ce(CeLevelFlares::load(level, cx.tags, &mut notes)),
            GameId::Halo2 => LevelFlares::H2(Halo2LevelFlares::load(level, cx.tags, &mut notes)),
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 => {
                LevelFlares::Later(LaterLevelFlares::load(level, cx.tags))
            }
        });
        notes.into_iter().for_each(|note| cx.note(note));
        let mut program = QuadProgram::new();
        let mut definitions = HashMap::new();
        let mut slots = Vec::new();
        let textures = &cx.materials()?.textures;
        let level_definitions = level.iter().flat_map(|level| level.flares()).map(|flare| &flare.flare.definition);
        let runnable = cx.effects.runnable();
        for definition in level_definitions.chain(runnable.flares.iter()) {
            definitions.entry(Arc::as_ptr(definition) as usize).or_insert_with(|| {
                let reflections = definition.reflections.iter().enumerate().map(|(index, reflection)| {
                    let image = reflection.image?;
                    let tag = reflection.bitmap.as_ref().or(definition.bitmap.as_ref())?;
                    let tag = cx.tags.noted(cx.tags.key(tag))?;
                    let image = textures.get(cx.tags, &BitmapUse::Tag(tag), u32::from(image), TextureKind::D2, SamplerState::LINEAR_CLAMP)?;
                    let depth_tested = definition.rules.math == FlareMath::Halo2 && reflection.flags.occluded_by_solid_objects;
                    let source = QuadSource { look: QuadLook::Flare { depth_tested }, image, second: None };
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
        Ok((!definitions.is_empty()).then_some(Self { game, level, counter: FlareCounter::for_game(game == GameId::HaloCe), definitions, slots }))
    }

    fn view_of<G: FeatureGame>(&self, cx: &ViewContext<'_>, out: &G::View, sky: Option<u16>, sky_fade: f32) -> FlaresView {
        let view = &cx.input.view;
        let exposure = self.exposure::<G>(cx, out);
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
                    let mut record = QuadRecord::flare(sprite, lens, FlareTexels { texels, expected: [1.0; 2] });
                    // ILLUM_EXPOSURE multiplies the whole flare, including
                    // the hot center, without saturating its alpha first.
                    for channel in record.color[..3].iter_mut().chain(&mut record.tint[..3]) {
                        *channel *= exposure;
                    }
                    quads.push(material.key, sort, record);
                }
            }
            // Keep queries for flares without a drawable reflection as well:
            // their sun glow can still read the count.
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
                if placed.listing.listed(view, visible, sky)
                    && let Some(mut input) = level.input(index, view, cx.time)
                {
                    if self.game == GameId::Halo2 && matches!(placed.listing, FlareListing::Sky(_)) {
                        input.age = sky_fade;
                    }
                    add(&placed.flare, input);
                }
            }
        }
        for flare in cx.sim.effects.flares.iter().filter(|flare| self.live_listed(cx, flare, sky)) {
            add(flare, flare.input);
        }
        // Base shares are contiguous, including the ones the sun glow uses.
        // The subsequent texels are derived from those counts without drawing
        // another occlusion square for each reflection or its mirror.
        for (_, range) in draws.iter().flat_map(|draw| &draw.reflected) {
            for quad in range.clone() {
                quads.records[quad as usize].axis[0] = next_texel as f32;
            }
            next_texel += 1;
        }
        FlaresView { draws, quads: Arc::new(quads) }
    }

    fn exposure<G: FeatureGame>(&self, cx: &ViewContext<'_>, out: &G::View) -> f32 {
        let Some(fx) = G::camera_effects(out) else { return 1.0 };
        let illum = SelfIllum { preferred: fx.self_illum_preferred, scale: fx.self_illum_scale };
        let stops = cx.exposure.stops;
        let boosted = ExposureStops { stops: stops + G::screen(out).sample.settings.stops(), illum };
        match self.game {
            GameId::Halo3 | GameId::Halo3Odst => ExposureStops { stops, illum }.alt_exposure()[0] * boosted.stops.exp2() * WHITE_POINT_SCALE,
            GameId::HaloReach => boosted.alt_exposure()[1],
            GameId::Halo4 | GameId::Halo2Amp => boosted.alt_exposure()[1] * WHITE_POINT_SCALE,
            GameId::HaloCe | GameId::Halo2 | GameId::Halo5 | GameId::CampaignEvolved => 1.0,
        }
    }

    fn live_listed(&self, cx: &ViewContext<'_>, flare: &RunningFlare, sky: Option<u16>) -> bool {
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
        if flare.object.and_then(|object| state.objects().get(object)).is_some_and(|object| {
            let root = object.root;
            state.objects().get(root).is_some_and(|root_row| cx.input.hidden.contains(&root_row.kind))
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
                let in_fade = match (lights.definition(flare.key).map(Arc::as_ref), light.lit.as_ref()) {
                    (Some(LightDefinition::Halo2(definition)), Some(LitLight::Halo2(lit))) => definition.fade(lit, view.position) > 1e-4,
                    _ => lights.camera_fade(flare.key, distance(view.position, flare.input.position)) > 1e-4,
                };
                priority_visible && in_fade
            }
            FlareSourceKind::Attachment => flare.object.is_some_and(|object| {
                let root = state.objects().get(object).map_or(object, |row| row.root);
                let row = state.row(root);
                let classic = matches!(self.game, GameId::HaloCe | GameId::Halo2);
                let row = if classic { state.row(object) } else { row };
                row.cluster.is_some_and(|cluster| cluster_listed(cluster, &row.sphere, visible))
            }),
            FlareSourceKind::Effect | FlareSourceKind::Projectile => flare.cluster.is_some_and(|cluster| visible.clusters.contains(&cluster)),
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
                queries.push(FlareQuery {
                    key: (draw.key, index as u8),
                    patch: *patch,
                    expected: draw.rule.samples(patch, view),
                    fewest: FlareVisibilityRule::fewest(self.game),
                    least: draw.rule.least,
                    pace: draw.pace,
                });
            }
        }
        // An empty count also drops this view's history for absent flares.
        let reflected = flares.draws.iter().flat_map(|draw| draw.reflected.iter().map(|(curve, _)| *curve)).collect();
        let mut count = StageDesc::hook(StageId::FlareCount, Arc::new(self.counter.of(queries).with_reflections(reflected)));
        count.targets.color.push(COUNTS);
        count.content = Content::Overwrite;
        count.reads.push((TargetRef::Depth, Read::Sample));
        out.push(slot, count);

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
            return;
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
        let color = match self.game {
            GameId::HaloCe | GameId::Halo2 => TargetRef::Ldr,
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 => TargetRef::Hdr,
        };
        out.push(slot, StageDesc {
            targets: TargetSet { color: vec![color], depth: Some(TargetRef::Depth), ..TargetSet::default() },
            reads: vec![(COUNTS, Read::Material)],
            depth_read_only: true,
            view: Some(Arc::new(StageView { view: *view, visible: Some(VisibleSet::new(instances, Vec::new())), viewport: None })),
            ..StageDesc::draw(StageId::Flares, draw)
        });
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
    ($game:ty, $view:ty, $state:ty, $slot:path, $sky_fade:expr) => {
        impl FrameFeature<$game> for FlareFeature {
            fn view(&self, cx: &ViewContext<'_>, _state: &mut $state, out: &mut $view) {
                let flares = self.view_of::<$game>(cx, out, out.sky, ($sky_fade)(&*out));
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

feature!(Halo1Game, Halo1View, Halo1ViewState, Halo1Slot::LensFlares, |_| 0.0);
feature!(Halo2Game, Halo2View, Halo2ViewState, Halo2Slot::LensFlares, |view: &Halo2View| view.fog.sky_alpha);
feature!(Halo3Game, Halo3View, Halo3ViewState, Halo3Slot::LensFlares, |_| 0.0);
feature!(ReachGame, ReachView, ReachViewState, ReachSlot::LensFlares, |_| 0.0);
feature!(Halo4Game, Halo4View, Halo4ViewState, Halo4Slot::LensFlares, |_| 0.0);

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
        let rule = FlareVisibilityRule { expected: ExpectedSamples::Area, least: 0.05, test: FlareTest::Box };
        assert_eq!(count.passed, 1200);
        assert_eq!(rule.share(count.passed, &patch, &view), 0.5);
    }

    #[test]
    fn halo3_caps_expected_sides_but_does_not_clip_their_center() {
        let mut view = View { size: [120, 80], ..View::default() };
        view.projection[1][1] = 1.0 / 0.3796_f32.tan();
        let patch = FlarePatch {
            corners: [[0.0, -0.5, 0.5, 1.0], [0.0, 0.5, 0.5, 1.0], [4.0, 0.5, 0.5, 1.0], [4.0, -0.5, 0.5, 1.0]],
            bias: 0.0,
        };
        let halo3 = FlareVisibilityRule { expected: ExpectedSamples::Halo3, least: 0.05, test: FlareTest::Box };
        let odst = FlareVisibilityRule { expected: ExpectedSamples::Area, ..halo3 };
        assert!((halo3.samples(&patch, &view) - 12_000.0).abs() < 0.01);
        assert_eq!(odst.samples(&patch, &view), 9_600.0);
    }
}
