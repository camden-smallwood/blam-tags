//! Instanced foliage. One packed placement stream belongs to each BSP/set,
//! while its indexed plant geometry and materials are shared between BSPs.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::camera::camera_rules::CameraRules;
use blam_sim::camera::orbiting_camera::PERSPECTIVE_FOV_Y;
use blam_sim::decorators::decorator_bake::{BspDecoratorSet, PlacedDecorators};
use blam_sim::decorators::decorator_draw::decorator_cull_distance;
use blam_sim::decorators::decorator_draw_halo4::{DecoratorLods, block_culled, decorator_lod, decorator_sun_term, lod_scale};
use blam_sim::decorators::decorator_rules::{DecoratorLodRule, InstanceEncoding};
use blam_sim::decorators::decorator_tag_definitions::{Decimation, DecoratorSetDefinition};
use blam_sim::render::render_view::View;
use blam_sim::scenario::level_wind::{LevelWind, Wind, WindClock};
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use blam_sim::tag_files::TagLoadError;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::RealPoint3d;
use blam_tags::math::real_math::{Aabb, BoundingSphere, plane_distance};
use blam_tags::render_geometry::{GeometryMeshes, GeometryParams, GeometryPiece, IndexRange, RenderGeometry, VertexRange};

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_stencil_modes::fade_reference;
use crate::rasterizer::rasterizer_vertex_definitions::StreamStep;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId, pick_kind};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshPart, StreamDesc};
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOverrides, DrawStage, OverrideValue, StageDesc, StageKind, StageView, StippleDraw, StippleMode, TextureSlot};
use crate::render::render_visibility::VisibleSet;
use crate::render::views::game_views::{Halo3Game, Halo3View, Halo3ViewState, Halo4Game, Halo4View, Halo4ViewState, ReachGame, ReachView, ReachViewState, SunLight, WindView};
use crate::render_methods::material_build::{MaterialBuild, guarded_material};
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId, MaterialTexture};

use super::decorator_instances::{instance_layout, mesh_layout, placement_ranges, write_vertex};
pub(crate) use super::decorator_instances::PlacementSpace;
use super::decorator_wind::DecoratorWind;
use super::decorators::Halo3DecoratorPass;
use super::decorators_halo4::H4DecoratorPass;
use super::decorators_reach::{ReachDecoratorPass, cloud, wetness};

pub trait DecoratorPass: Send + Sync + 'static {
    fn game(&self) -> GameId;
    fn encoding(&self) -> InstanceEncoding;
    fn lod_rule(&self) -> DecoratorLodRule;
    fn material(&self, cx: &MaterialBuild<'_>, set: &DecoratorSetDefinition, level: usize) -> Option<MaterialEntry>;
    fn stage(&self) -> StageDesc;
}

#[derive(Debug, Clone)]
pub struct DecoratorSetBuffers {
    pub bsp: BspIndex,
    pub set: u16,
    pub slots: Range<u32>,
    pub spheres: Vec<BoundingSphere>,
    pub clusters: Vec<Vec<ClusterReference>>,
    definition: Option<Arc<DecoratorSetDefinition>>,
    blocks: Vec<Block>,
}

impl DecoratorSetBuffers {
    pub(crate) fn empty(bsp: BspIndex, set: u16, at: u32) -> Self {
        Self { bsp, set, slots: at..at, spheres: Vec::new(), clusters: Vec::new(), definition: None, blocks: Vec::new() }
    }
}

#[derive(Debug, Clone)]
struct Block {
    offset: [f32; 4],
    scale: [f32; 4],
    draws: Vec<PlantDraw>,
}

#[derive(Debug, Clone)]
struct PlantDraw {
    level: usize,
    /// Relative to the owning set's first slot, including after an edit
    /// prepared against an earlier base is applied.
    slot: u32,
    count: u32,
    /// List index count after each strip place. Absent for a whole plant.
    prefix: Option<Arc<[u32]>>,
}

pub type ClusterSuns = BTreeMap<(BspIndex, u16), SunLight>;
type BspSuns = BTreeMap<BspIndex, ([f32; 4], [f32; 4])>;

/// Halo 3's and ODST's skies and what each cluster sees, for the sun the
/// decorators take as the frame walks its clusters ([`decorator_suns`]).
#[derive(Default)]
struct SkySuns {
    /// Each scenario sky's sun, `None` for a sky without `sky lights`.
    skies: Vec<Option<SunLight>>,
    /// The sky index each cluster sees, as the zone set stores it.
    clusters: BTreeMap<(BspIndex, u16), i16>,
}

pub struct DecoratorLayer<P: DecoratorPass> {
    pub sets: Vec<DecoratorSetBuffers>,
    builder: Arc<SetBuilder<P>>,
    throttle: f32,
    wind: DecoratorWind,
    level_wind: Option<Arc<LevelWind>>,
    preview_wind: Option<Arc<Wind>>,
    skies: SkySuns,
    bsp_suns: BspSuns,
}

pub trait DecoratorSets: Send + Sync {
    fn rebuild(&self, sink: &mut SceneSink, cx: &MaterialBuild<'_>, placed: &PlacedDecorators, bsp: BspIndex, set: u16) -> Result<DecoratorSetBuffers, TagLoadError>;
}

struct SetBuilder<P> {
    pass: P,
    prepared: Vec<Option<PreparedSet>>,
}

struct PreparedSet {
    definition: Arc<DecoratorSetDefinition>,
    levels: Vec<Option<PreparedLevel>>,
}

struct PreparedLevel {
    material: MaterialId,
    plants: Vec<Option<Plant>>,
}

#[derive(Clone)]
struct Plant {
    vertices: VertexRange,
    indices: IndexRange,
    count: u32,
    prefix: Option<Arc<[u32]>>,
}

impl<P: DecoratorPass> DecoratorLayer<P> {
    pub fn build(cx: &LoadCx<'_>, sink: &mut SceneSink, pass: P, placed: &PlacedDecorators) -> Result<Self, LoadError> {
        let materials = cx.materials()?;
        let rules = cx.tags.rules().decorators;
        let allowed = cx.level.is_none() || crate::render::render_rules::RenderRules::of(Some(pass.game())).decorators.placed;
        let prepared = if allowed {
            let used: BTreeSet<_> = placed.bsps.iter().flat_map(|bsp| &bsp.sets).filter(|set| !set.blocks.is_empty()).map(|set| set.set).collect();
            let requests: Vec<_> = placed.sets.iter().enumerate().map(|(index, input)| {
                u16::try_from(index).ok().filter(|index| used.contains(index)).and(input.definition.as_ref())
            }).collect();
            cx.map(&requests, |input| {
                input.map(|definition| prepare(&pass, materials, definition)).transpose().map_err(LoadError::from)
            })?.into_iter().map(|set| set.map(|set| put(sink, set))).collect()
        } else {
            Vec::new()
        };
        let builder = Arc::new(SetBuilder { pass, prepared });
        let mut sets = Vec::new();
        if allowed {
            for bsp in &placed.bsps {
                for baked in &bsp.sets {
                    cx.cancel.check()?;
                    sets.push(builder.bake(sink, bsp.bsp, baked, builder.prepared.get(usize::from(baked.set)).and_then(Option::as_ref)));
                }
            }
        }
        let level_wind = cx.level.map(|level| level.wind.clone());
        let (wind, preview_wind) = match &level_wind {
            Some(wind) => (DecoratorWind::load(cx, wind, rules.wind_rule), None),
            None => DecoratorWind::preview(cx, rules.wind_rule),
        };
        let (skies, bsp_suns) = suns(cx);
        let throttle = cx.level.and_then(|level| level.throttles.set.decorator_fade_scale).unwrap_or(1.0);
        Ok(Self { sets, builder, throttle, wind, level_wind, preview_wind, skies, bsp_suns })
    }

    pub fn sets_builder(&self) -> Arc<dyn DecoratorSets> {
        self.builder.clone()
    }

    fn edited(&mut self, edit: &EditReport) {
        for changed in &edit.decorators {
            match self.sets.iter_mut().find(|set| (set.bsp, set.set) == (changed.bsp, changed.set)) {
                Some(current) => *current = changed.clone(),
                None => self.sets.push(changed.clone()),
            }
        }
        if !edit.decorators.is_empty() {
            self.sets.sort_by_key(|set| (set.bsp, set.set));
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, warm: bool, game: ViewLook<'_>) -> impl Iterator<Item = StageDesc> {
        let mut batches = [Batch::default(), Batch::default()];
        let mut warming = BTreeSet::new();
        let page = cx.input.studio.as_ref().map(|studio| studio.decorators);
        let view = &cx.input.view;
        let eye = view.position;
        let planes = view.frustum();
        let tan = view.projection[1][1].abs().max(1e-6).recip();
        let h4_scale = lod_scale(self.throttle, tan);
        let pixel_scale = (tan * 1.718_672_9).max(0.001);
        let halo3_range = self.throttle / view.fov_scale.max(0.001) * match game {
            // A page shows a set by its own distances.
            ViewLook::Halo3(view) if page.is_none() => halo3_picture_scale(view.picture),
            _ => 1.0,
        };
        let rule = self.builder.pass.lod_rule();
        let reach_lod = if rule == DecoratorLodRule::ReachEdge { reach_lod_scales(view, self.throttle) } else { None };
        let draw_decorators = match rule {
            DecoratorLodRule::ReachEdge => reach_lod.is_some(),
            _ => self.throttle > 0.0,
        };
        let (reach_projection, reach_scale) = reach_lod.unwrap_or((1.0, 0.0));
        let lit = page.is_some();
        let mode = move |inverted| match rule {
            DecoratorLodRule::Halo3Fade => None,
            DecoratorLodRule::ReachEdge => Some(StippleMode::Reach { inverted }),
            DecoratorLodRule::Halo4Center => Some(StippleMode::Halo4 { inverted }),
        };
        for batch in &mut batches {
            game.overrides(&mut batch.overrides, page.map_or(1.0, |page| page.sway));
        }
        let clusters: BTreeSet<_> = cx.visible.clusters.iter().map(|cluster| (cluster.bsp, cluster.cluster)).collect();
        let cluster_suns = if matches!(game, ViewLook::Halo3(_)) && !lit && (warm || draw_decorators) {
            let drawn: BTreeSet<_> = self.sets.iter().flat_map(|set| &set.clusters).filter_map(|listed| listed.first()).map(|cluster| (cluster.bsp, cluster.cluster)).collect();
            decorator_suns(&cx.visible.clusters, &drawn, &self.skies.clusters, &self.skies.skies)
        } else {
            ClusterSuns::new()
        };
        if warm || draw_decorators {
            for set in &self.sets {
                let Some(definition) = &set.definition else { continue };
                let lods = DecoratorLods::of(definition);
                for ((block, sphere), listed) in set.blocks.iter().zip(&set.spheres).zip(&set.clusters) {
                    if !warm && !lit && !block_seen(cx, sphere, listed, &planes, &clusters) {
                        continue;
                    }
                    let distance = (0..3).map(|axis| (sphere.center[axis] - eye[axis]).powi(2)).sum::<f32>().sqrt();
                    let reach_x = (distance - sphere.radius).max(0.0) * reach_scale;
                    let lod_view = LodView { halo3_range, h4_scale, reach_x };
                    let selected = page.and_then(|page| page.level).map(|level| usize::from(level).min(definition.levels.len().saturating_sub(1)));
                    // A page with the fade on asks for no level: Halo 3 and
                    // ODST then fade by the set's distances as the game does.
                    let choice = selected.map_or_else(
                        || choose(rule, definition, &lods, distance, sphere.radius, lod_view),
                        |level| Some((level, 1.0, false)),
                    );
                    let shares = match definition.decimation {
                        Some(Decimation::Reach { scale, offset }) => reach_decimation_shares(scale, offset, reach_x, reach_projection),
                        Some(Decimation::Halo4 { speed, start_distance, floor }) => halo4_decimation_shares(speed, start_distance, floor, distance, h4_scale, pixel_scale),
                        None => (1.0, 1.0),
                    };
                    let sun = self.sun(set.bsp, listed.first().copied(), &cluster_suns, game, lit);
                    for draw in &block.draws {
                        let slot = set.slots.start + draw.slot;
                        let choices = if warm {
                            [(true, 1.0), (mode(true).is_some() && draw.level > 0, 0.5)]
                        } else {
                            let Some((level, fade, next)) = choice else { continue };
                            let fade = fade * page.map_or(1.0, |page| page.fade.clamp(0.0, 1.0));
                            [(draw.level == level, fade), (next && draw.level == level + 1, fade)]
                        };
                        let Some(thinned) = decimated_draw(draw.count, if warm || draw.prefix.is_none() || selected.is_some() { (1.0, 1.0) } else { shares }) else { continue };
                        let indices = draw.prefix.as_ref().map(|prefix| prefix[thinned.vertices as usize]);
                        if indices == Some(0) {
                            continue;
                        }
                        for (inverted, (batch, (show, fade))) in batches.iter_mut().zip(choices).enumerate() {
                            if !show {
                                continue;
                            }
                            if warm {
                                let mesh = cx.world.mesh(cx.world.instance(slot).mesh);
                                let Some(part) = mesh.desc.parts.first() else { continue };
                                if !warming.insert((part.material.0, inverted)) {
                                    continue;
                                }
                            }
                            let byte = (fade * 255.0) as u8;
                            if mode(inverted != 0).map_or(fade <= 0.0, |mode| fade_reference(mode, byte, 0xA0).is_none()) {
                                continue;
                            }
                            batch.instances.push((slot, fade.max(1.0 / 255.0)));
                            batch.bytes.push((slot, byte));
                            batch.overrides.values.extend([
                                row(slot, "instance_compression_offset", block.offset),
                                row(slot, "instance_compression_scale", block.scale),
                                row(slot, "instance_data", thinned.data),
                            ]);
                            match rule {
                                DecoratorLodRule::Halo3Fade => {
                                    let lod = definition.levels[0].lod;
                                    let whole = (warm || selected.is_some()).then_some(fade);
                                    let fade = halo3_lod_constants(lod.start, lod.end, halo3_range, whole);
                                    batch.overrides.values.extend([
                                        row(slot, "sun_direction", sun.0), row(slot, "sun_color", sun.1), row(slot, "LOD_constants", fade),
                                    ]);
                                }
                                DecoratorLodRule::ReachEdge | DecoratorLodRule::Halo4Center => batch.overrides.values.extend([
                                    row(slot, "v_analytical_light_direction", sun.0), row(slot, "v_analytical_light_intensity", sun.1),
                                    row(slot, "vs_analytical_light_direction", sun.0), row(slot, "vs_analytical_light_intensity", sun.1),
                                ]),
                            }
                            if let Some(indices) = indices {
                                batch.overrides.indices.push((slot, 0, 0..indices));
                            }
                        }
                    }
                }
            }
        }
        batches.into_iter().enumerate().filter_map(move |(inverted, mut batch)| {
            if batch.instances.is_empty() {
                return None;
            }
            batch.bytes.sort_unstable_by_key(|&(slot, _)| slot);
            batch.overrides.values.sort_by_key(|&(slot, _, _)| slot);
            batch.overrides.indices.sort_unstable_by_key(|&(slot, part, _)| (slot, part));
            let mut stage = self.builder.pass.stage();
            if let StageKind::Draw(DrawStage { overrides, stipple, .. }) = &mut stage.kind {
                *overrides = Some(Arc::new(batch.overrides));
                *stipple = mode(inverted != 0).map(|mode| StippleDraw { mode, bytes: batch.bytes.into() });
            }
            stage.view = Some(Arc::new(StageView { view: *view, visible: Some(VisibleSet::new(batch.instances, Vec::new())), viewport: None }));
            Some(stage)
        })
    }

    fn sun(&self, bsp: BspIndex, cluster: Option<ClusterReference>, suns: &ClusterSuns, game: ViewLook<'_>, page: bool) -> ([f32; 4], [f32; 4]) {
        if page {
            return ([0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0]);
        }
        let sun = match game {
            ViewLook::Halo3(_) => cluster.and_then(|cluster| suns.get(&(cluster.bsp, cluster.cluster))).copied().unwrap_or(FRAME_START_SUN),
            ViewLook::Reach(view) => {
                let (direction, mut intensity) = self.bsp_suns.get(&bsp).copied().unwrap_or(([0.0, 0.0, 1.0, 1.0], [0.0; 4]));
                for channel in &mut intensity[..3] {
                    *channel *= view.wetness.dim_point_light;
                }
                return (direction, intensity);
            }
            ViewLook::Halo4(_) => return self.bsp_suns.get(&bsp).copied().unwrap_or_else(|| decorator_sun_term(None)),
        };
        (vec4(sun.toward), vec4(sun.intensity))
    }

    fn wind(&self, cx: &ViewContext<'_>, clock: &mut WindClock) -> WindView {
        let bsp = cx.visible.filter(|visible| !visible.outside).and_then(|visible| visible.start).map(|cluster| cluster.bsp);
        if let Some(wind) = &self.level_wind {
            return self.wind.view(wind, bsp, cx.time, clock);
        }
        let mut constants = clock.step(self.preview_wind.as_deref(), cx.time, self.wind.rule);
        if self.preview_wind.is_none() {
            // Wavy preview shaders still use their own clock without gusts.
            constants[1][3] = cx.time as f32;
        }
        WindView { constants, texture: self.wind.gusts.first().map(|(_, texture)| texture.clone()) }
    }
}

impl<P: DecoratorPass> LayerOutput for DecoratorLayer<P> {
    fn rebase(&mut self, at: SceneBase) {
        for set in &mut self.sets {
            set.slots = set.slots.start + at.instance..set.slots.end + at.instance;
        }
        // The driver rebases before finish hands the editor its shared handle.
        if let Some(builder) = Arc::get_mut(&mut self.builder) {
            for level in builder.prepared.iter_mut().flatten().flat_map(|set| set.levels.iter_mut().flatten()) {
                level.material.0 += at.material;
            }
        }
    }
}

macro_rules! feature {
    ($pass:ty, $game:ty, $view:ty, $state:ty, $arm:ident, $slot:path) => {
        impl FrameFeature<$game> for DecoratorLayer<$pass> {
            fn view(&self, cx: &ViewContext<'_>, state: &mut $state, out: &mut $view) {
                out.wind = self.wind(cx, &mut state.wind);
            }

            fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<$game>) {
                if let crate::render::views::render_view_frame::GameView::$arm(view) = cx.game {
                    for stage in self.stages(cx, false, ViewLook::$arm(view)) {
                        out.push($slot, stage);
                    }
                }
            }

            fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<$game>) {
                if let crate::render::views::render_view_frame::GameView::$arm(view) = cx.game {
                    for stage in self.stages(cx, true, ViewLook::$arm(view)) {
                        out.push($slot, stage);
                    }
                }
            }

            fn images(&self, _cx: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
                for (_, gust) in &self.wind.gusts {
                    visit(gust.clone(), TextureKind::D2);
                }
            }

            fn edited(&mut self, _cx: &StepContext<'_>, edit: &EditReport) {
                self.edited(edit);
            }
        }
    };
}

use crate::render::render_frame_slots::{Halo3Slot, Halo4Slot, ReachSlot};
feature!(Halo3DecoratorPass, Halo3Game, Halo3View, Halo3ViewState, Halo3, Halo3Slot::Decorators);
feature!(ReachDecoratorPass, ReachGame, ReachView, ReachViewState, Reach, ReachSlot::Decorators);
feature!(H4DecoratorPass, Halo4Game, Halo4View, Halo4ViewState, Halo4, Halo4Slot::Decorators);

#[derive(Default)]
struct Batch {
    instances: Vec<(u32, f32)>,
    bytes: Vec<(u32, u8)>,
    overrides: DrawOverrides,
}

#[derive(Clone, Copy)]
enum ViewLook<'a> {
    Halo3(&'a Halo3View),
    Reach(&'a ReachView),
    Halo4(&'a Halo4View),
}

impl ViewLook<'_> {
    fn overrides(self, out: &mut DrawOverrides, sway: f32) {
        let wind = match self {
            Self::Halo3(view) => {
                // The view's simple lights go to the decorators' own block just
                // before they draw (Halo 3 Sapien 0x1407EB7E0); its count is a
                // float4.
                let simple = &view.lights.simple;
                out.values.extend([
                    (None, "v_simple_light_count", OverrideValue::Vec4([simple.count as f32, 0.0, 0.0, 0.0])),
                    (None, "v_simple_lights", OverrideValue::Rows(Arc::from(simple.rows))),
                ]);
                &view.wind
            }
            Self::Reach(view) => {
                cloud(view, out);
                wetness(view, out);
                // DecoratorsVS uses the view's inline list: five vec4s per
                // light, with a signed light count in the Draw block.
                let simple = &view.lights.simple;
                out.values.extend([
                    (None, "v_simple_light_count", OverrideValue::Int(simple.count as i32)),
                    (None, "v_simple_lights", OverrideValue::Rows(Arc::from(simple.rows))),
                ]);
                &view.wind
            }
            Self::Halo4(view) => &view.wind,
        };
        let [gust, mut bend] = wind.constants;
        for component in &mut bend[..3] {
            *component *= sway;
        }
        if sway == 0.0 {
            bend[3] = 0.0;
        }
        out.values.extend([
            (None, "wind_data", OverrideValue::Vec4(gust)),
            (None, "wind_data2", OverrideValue::Vec4(bend)),
        ]);
        let (position, scale, offset, uv) = match self {
            Self::Halo3(_) => ("Position_Compression_Scale", [2.0, 2.0, 2.0, 0.0], "Position_Compression_Offset", "UV_Compression_Scale_Offset"),
            Self::Reach(_) => ("Position_Compression_Scale", [2.0, 2.0, 2.0, 1.0], "Position_Compression_Offset", "UV_Compression_Scale_Offset"),
            Self::Halo4(_) => ("vs_mesh_position_compression_scale", [5.0, 5.0, 5.0, 1.0], "vs_mesh_position_compression_offset", "vs_mesh_uv_compression_scale_offset"),
        };
        out.values.extend([
            (None, position, OverrideValue::Vec4(scale)),
            (None, offset, OverrideValue::Vec4([0.0; 4])),
            (None, uv, OverrideValue::Vec4([1.0, 1.0, 0.0, 0.0])),
        ]);
        if let Some(texture) = &wind.texture {
            for name in ["wind_texture", "wind_texture_texture"] {
                out.textures.push((None, TextureSlot::Name(name), texture.clone()));
            }
        }
    }
}

fn row(slot: u32, name: &'static str, value: [f32; 4]) -> (Option<u32>, &'static str, OverrideValue) {
    (Some(slot), name, OverrideValue::Vec4(value))
}

fn vec4([x, y, z]: [f32; 3]) -> [f32; 4] {
    [x, y, z, 0.0]
}

fn block_seen(cx: &FrameContext<'_>, sphere: &BoundingSphere, listed: &[ClusterReference], frustum: &[[f32; 4]], clusters: &BTreeSet<(BspIndex, u16)>) -> bool {
    if let Some(walk) = &cx.visible.walk {
        return listed.iter().any(|cluster| {
            let [x, y, z] = sphere.center;
            clusters.contains(&(cluster.bsp, cluster.cluster)) && walk.region.test_sphere(*cluster, RealPoint3d { x, y, z }, sphere.radius)
        });
    }
    frustum.iter().all(|plane| plane_distance(plane, sphere.center) <= sphere.radius)
}

#[derive(Clone, Copy)]
struct LodView {
    /// What Halo 3's and ODST's distances are multiplied by.
    halo3_range: f32,
    h4_scale: f32,
    reach_x: f32,
}

fn choose(
    rule: DecoratorLodRule,
    set: &DecoratorSetDefinition,
    lods: &DecoratorLods,
    distance: f32,
    radius: f32,
    LodView { halo3_range, h4_scale, reach_x }: LodView,
) -> Option<(usize, f32, bool)> {
    let last = set.levels.last()?.lod;
    match rule {
        DecoratorLodRule::Halo3Fade => (last.end <= 0.0 || distance <= decorator_cull_distance(last.end, radius, set.early_cull, halo3_range))
            .then_some((0, 1.0, false)),
        DecoratorLodRule::ReachEdge => {
            set.levels.iter().enumerate().find_map(|(index, level)| {
                let fade = (reach_x * level.lod.scale + level.lod.offset).min(1.0);
                (fade > 0.0).then_some((index, fade, fade < 1.0 && index + 1 < set.levels.len()))
            })
        }
        DecoratorLodRule::Halo4Center => {
            if block_culled(lods, radius, distance, h4_scale) {
                return None;
            }
            decorator_lod(lods, distance, h4_scale).filter(|&(index, _, _)| index < set.levels.len())
        }
    }
}

/// Reach 0x140B1D450 and 0x140B52D00: the full-pane projection factor
/// and its multiplier for distance from the block's sphere surface.
fn reach_lod_scales(view: &View, throttle: f32) -> Option<(f32, f32)> {
    if throttle == 0.0 {
        return None;
    }
    let projection = &view.projection;
    let tan = match view.projection_lod.zip(CameraRules::REACH.lod_reference) {
        Some((lod, reference)) => (lod * reference * 0.5).tan(),
        // The flying camera's depth axis is Z; the orbit camera's is Y.
        None if projection[2][3] != 0.0 => (projection[2][3] / projection[1][1]).abs(),
        None if projection[1][3] != 0.0 => (projection[1][3] / projection[2][1]).abs(),
        // Orthographic previews have no angular lens; use the orbit lens.
        None => (PERSPECTIVE_FOV_Y * 0.5).tan(),
    };
    let projection_scale = tan.max(0.001);
    Some((projection_scale, projection_scale * 1.718_672_9 / throttle))
}

fn suns(cx: &LoadCx<'_>) -> (SkySuns, BspSuns) {
    let Some(level) = cx.level else { return Default::default() };
    let skies = level.assembly.skies.iter().map(|sky| sky.sun.map(|(intensity, toward)| SunLight { intensity, toward })).collect();
    let mut clusters = BTreeMap::new();
    let mut bsps = BTreeMap::new();
    for bsp in &level.assembly.bsps {
        if let Some(portals) = level.portals.bsp(bsp.index) {
            for (index, _) in portals.clusters.iter().enumerate() {
                let Ok(cluster) = u16::try_from(index) else { break };
                let cluster = ClusterReference { bsp: bsp.index, cluster };
                if let Some(sky) = level.portals.visible_sky(cluster) {
                    clusters.insert((cluster.bsp, cluster.cluster), sky);
                }
            }
        }
        let sun = if let Some(reach) = level.assembly.reach() {
            // Reach Sapien 0x140B1D450 calls 0x140B601C0 with sky 0. It
            // reads the render model's sun directly (+548, +560). The
            // atmosphere's sky-light list includes a separate solid-angle scale.
            let (toward, intensity) = reach.skies.first().and_then(|sky| sky.sun)
                .unwrap_or(([0.0, 0.0, 1.0], [1.0; 3]));
            let [x, y, z] = toward;
            ([x, y, z, z.max(0.001).recip()], vec4(intensity))
        } else {
            // The assembly exposes the direction toward the sun; Halo 4's
            // term takes the stored lightmap ray, which goes the other way.
            decorator_sun_term(bsp.sun.map(|(toward, color)| (toward.map(|axis| -axis), color)))
        };
        bsps.insert(bsp.index, sun);
    }
    (SkySuns { skies, clusters }, bsps)
}

/// The sun each frame starts its decorators with: Halo 3 Sapien 0x1407F43B4
/// stores `(0, 0, 1)` and white (0x14100EFA0, 0x140E97B60) before the walk.
pub const FRAME_START_SUN: SunLight = SunLight { intensity: [1.0; 3], toward: [0.0, 0.0, 1.0] };

/// The sun of a sky without `sky lights`, or of an index past the skies:
/// Halo 3 0x14068DB70 (ODST 0x1406C8E90) writes white and `(0, 0, -1)`
/// (0x140E46B64) before it looks for the sky's last light.
pub const UNLIT_SKY_SUN: SunLight = SunLight { intensity: [1.0; 3], toward: [0.0, 0.0, -1.0] };

/// The sun of each cluster's decorators in one frame. Halo 3 0x1407F4250
/// (ODST 0x14087E2C0) walks the visible clusters in order; a cluster with
/// decorators (`drawn`) asks for its visible sky (`cluster_skies`). An index
/// of -1, or none, keeps the sun bound before, from the cluster drawn before
/// it; another sky than the last asked for binds that sky's sun, white straight
/// down where it has no light ([`UNLIT_SKY_SUN`]).
pub fn decorator_suns(
    order: &[ClusterReference],
    drawn: &BTreeSet<(BspIndex, u16)>,
    cluster_skies: &BTreeMap<(BspIndex, u16), i16>,
    skies: &[Option<SunLight>],
) -> ClusterSuns {
    let mut out = ClusterSuns::new();
    let (mut sun, mut last) = (FRAME_START_SUN, None);
    for cluster in order {
        let key = (cluster.bsp, cluster.cluster);
        if !drawn.contains(&key) {
            continue;
        }
        if let Some(sky) = cluster_skies.get(&key).copied().filter(|&sky| sky != -1)
            && last != Some(sky)
        {
            sun = usize::try_from(sky).ok().and_then(|sky| skies.get(sky).copied().flatten()).unwrap_or(UNLIT_SKY_SUN);
            last = Some(sky);
        }
        out.entry(key).or_insert(sun);
    }
    out
}

/// Halo 3's and ODST's decorators reach farther in a larger picture, by its
/// size over 1280 x 720 (Halo 3 Sapien 0x1407F4673, ODST 0x14087E6C3).
fn halo3_picture_scale([width, height]: [u32; 2]) -> f32 {
    (width as f32 / 1280.0).max(height as f32 / 720.0)
}

/// Halo 3's and ODST's `LOD_constants` as `(slope, offset)`: `whole` holds
/// the level at that fade; otherwise the set fades from `start` to `end`,
/// scaled by the throttle over the lens, times the picture's scale (`scale`).
fn halo3_lod_constants(start: f32, end: f32, scale: f32, whole: Option<f32>) -> [f32; 4] {
    if let Some(fade) = whole {
        return [0.0, fade, 0.0, 0.0];
    }
    let slope = 0.7 / (scale * (start - end)).min(-1e-4);
    [slope, 1.0 - scale * start * slope, 0.0, 0.0]
}

impl<P: DecoratorPass> DecoratorSets for SetBuilder<P> {
    fn rebuild(&self, sink: &mut SceneSink, cx: &MaterialBuild<'_>, placed: &PlacedDecorators, bsp: BspIndex, set: u16) -> Result<DecoratorSetBuffers, TagLoadError> {
        let start = sink.base.instance + sink.scene.instances.len() as u32;
        let baked = placed.bsps.iter().find(|baked| baked.bsp == bsp).and_then(|bsp| bsp.sets.iter().find(|baked| baked.set == set));
        let definition = placed.sets.get(usize::from(set)).and_then(|set| set.definition.as_ref());
        let (Some(baked), Some(definition)) = (baked.filter(|baked| !baked.blocks.is_empty()), definition) else {
            return Ok(DecoratorSetBuffers::empty(bsp, set, start));
        };
        let known = self.prepared.get(usize::from(set)).and_then(Option::as_ref).filter(|known| Arc::ptr_eq(&known.definition, definition));
        if let Some(known) = known {
            return Ok(self.bake(sink, bsp, baked, Some(known)));
        }
        let prepared = put(sink, prepare(&self.pass, cx, definition)?);
        Ok(self.bake(sink, bsp, baked, Some(&prepared)))
    }
}

impl<P: DecoratorPass> SetBuilder<P> {
    fn bake(&self, sink: &mut SceneSink, bsp: BspIndex, baked: &BspDecoratorSet, prepared: Option<&PreparedSet>) -> DecoratorSetBuffers {
        let start = sink.base.instance + sink.scene.instances.len() as u32;
        let mut out = DecoratorSetBuffers::empty(bsp, baked.set, start);
        let Some(prepared) = prepared else { return out };
        let encoding = self.pass.encoding();
        let (bytes, ranges) = placement_ranges(encoding, baked);
        let stream = StreamDesc::own(instance_layout(encoding), Some(bytes), StreamStep::Instance);
        let layout = mesh_layout(encoding);
        let pick = PickId::new(pick_kind::DECORATOR, u32::from(bsp) << 16 | u32::from(baked.set));
        out.definition = Some(prepared.definition.clone());
        for (block, ranges) in baked.blocks.iter().zip(ranges) {
            let stream = StreamDesc {
                decorator: Some(PlacementSpace { encoding, min: block.bounds_min, size: block.bounds_size }),
                ..stream.clone()
            };
            let sphere = block.sphere;
            // This box is only for consumers of scene bounds; the draw uses
            // the baked sphere itself, including for portal visibility.
            let bounds = Aabb { min: sphere.center.map(|x| x - sphere.radius), max: sphere.center.map(|x| x + sphere.radius) };
            let mut draws = Vec::new();
            for (level, prepared) in prepared.levels.iter().enumerate() {
                let Some(prepared) = prepared else { continue };
                for (kind, range) in &ranges {
                    let Some(plant) = prepared.plants.get(usize::from(*kind)).and_then(Option::as_ref) else { continue };
                    let mut part = MeshPart::new(0, plant.indices.count, prepared.material);
                    part.instances = Some(range.clone());
                    let mesh = sink.mesh(MeshDesc::new(layout.clone(), plant.vertices.clone(), plant.indices.clone(), vec![part], bounds)
                        .with_streams(vec![stream.clone()]));
                    let slot = sink.instance(Instance {
                        mesh, transform: IDENTITY_TRANSFORM, lighting: InstanceLighting::None, cubemap: None, fade: Default::default(),
                        cluster: block.clusters.first().map(|cluster| (cluster.bsp, cluster.cluster)),
                        tags: DrawableTags::DECORATOR, pick, object: None, parts: PartChoice::All, layer: Layer::Decorators,
                    });
                    draws.push(PlantDraw { level, slot: slot - start, count: plant.count, prefix: plant.prefix.clone() });
                    out.slots.end = slot + 1;
                }
            }
            if !draws.is_empty() {
                sink.scene.bounds = sink.scene.bounds.union(bounds);
                out.spheres.push(sphere);
                out.clusters.push(block.clusters.clone());
                let scale = if matches!(encoding, InstanceEncoding::Halo3 | InstanceEncoding::Odst) {
                    block.bounds_size.map(|axis| axis / 65535.0)
                } else {
                    block.bounds_size
                };
                out.blocks.push(Block { offset: vec4(block.bounds_min), scale: vec4(scale), draws });
            }
        }
        out
    }
}

type BuiltLevel = (MaterialEntry, Vec<Option<Plant>>);

fn prepare(pass: &impl DecoratorPass, cx: &MaterialBuild<'_>, set: &Arc<DecoratorSetDefinition>) -> Result<(Arc<DecoratorSetDefinition>, Vec<Option<BuiltLevel>>), TagLoadError> {
    let params = GeometryParams { meshes: GeometryMeshes::Of(Arc::from([0u16])), node_slots: u8::MAX, unweighted_slot: false };
    let mut levels = Vec::new();
    for (index, level) in set.levels.iter().enumerate() {
        let built = (|| {
            let Some(model) = set.level_model(level) else { return Ok(None) };
            let geometry = cx.tags.runtime::<RenderGeometry>(model, &params)?;
            let Some(piece) = geometry.mesh(0).and_then(|mesh| mesh.pieces.first()) else { return Ok(None) };
            // Reach 0x140B1DD44 only thins LOD 0 of a set with render flag 4
            // (decoded as Decimation::Reach), including during a cross-fade.
            let strips = if index == 0 && set.decimation.is_some() { Some(cx.tags.runtime::<DecoratorStrips>(model, &())?) } else { None };
            let mut plants = Vec::new();
            let mut by_subpart = BTreeMap::new();
            // Placement byte 7 is the nearest model's mesh ordinal, not
            // a decorator type or the ordinal in another LOD's model.
            for mesh in 0..set.instance_placements.len().min(256) {
                let subpart = mesh_for_level(set, index, mesh);
                let plant = subpart.and_then(|subpart| {
                    by_subpart.entry(subpart).or_insert_with(|| plant(piece, strips.as_deref(), subpart, pass.encoding())).clone()
                });
                plants.push(plant);
            }
            let named = cx.tags.key(model).ok();
            Ok(guarded_material(cx.tags, named.as_ref(), || pass.material(cx, set, index)).map(|material| (material, plants)))
        })();
        match built {
            Ok(level) => levels.push(level),
            Err(TagLoadError::Cancelled) => return Err(TagLoadError::Cancelled),
            Err(error) => {
                cx.tags.note(error.to_string());
                levels.push(None);
            }
        }
    }
    Ok((Arc::clone(set), levels))
}

fn mesh_for_level(set: &DecoratorSetDefinition, level: usize, mesh: usize) -> Option<usize> {
    if level == 0 {
        return Some(mesh);
    }
    (0..set.types.len()).find(|&kind| set.mesh(0, kind) == Some(mesh)).and_then(|kind| set.mesh(level, kind))
}

fn put(sink: &mut SceneSink, (definition, levels): (Arc<DecoratorSetDefinition>, Vec<Option<BuiltLevel>>)) -> PreparedSet {
    let levels = levels.into_iter().map(|level| level.map(|(material, plants)| PreparedLevel { material: sink.material(material), plants })).collect();
    PreparedSet { definition, levels }
}

fn plant(piece: &GeometryPiece, strips: Option<&DecoratorStrips>, subpart: usize, encoding: InstanceEncoding) -> Option<Plant> {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let part = piece.subparts.get(subpart)?;
    let view = piece.view();
    let (count, prefix) = if let Some(strips) = strips {
        let strip = strips.subparts.get(subpart)?;
        let mut mapped = vec![0; strip.len()];
        let mut vertex = 0;
        for (place, &index) in strip.iter().enumerate() {
            if index >= piece.vertex_count {
                continue;
            }
            mapped[place] = vertex;
            vertex += 1;
            write_vertex(&mut vertices, encoding, view, index, place as u32);
        }
        let (triangles, prefix) = strip_prefix(strip, piece.vertex_count);
        for triangle in triangles {
            indices.extend(triangle.map(|place| mapped[place]));
        }
        (strip.len() as u32, Some(Arc::from(prefix)))
    } else {
        let mut joins = BTreeMap::new();
        for start in (part.index_start..part.index_start.checked_add(part.index_count)?).step_by(3) {
            let [Some(a), Some(b), Some(c)] = [0, 1, 2].map(|index| piece.indices.get(start + index)) else { break };
            if a.max(b).max(c) >= piece.vertex_count {
                continue;
            }
            for index in [a, b, c] {
                let next = joins.len() as u32;
                indices.push(*joins.entry(index).or_insert_with(|| {
                    write_vertex(&mut vertices, encoding, view, index, 0);
                    next
                }));
            }
        }
        (part.index_count, None)
    };
    if indices.is_empty() {
        return None;
    }
    let indices = if let Ok(narrow) = indices.iter().copied().map(u16::try_from).collect::<Result<Vec<_>, _>>() {
        IndexRange::from(narrow)
    } else {
        IndexRange::from(indices)
    };
    Some(Plant { vertices: vertices.into(), indices, count, prefix })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecoratorDraw {
    pub vertices: u32,
    pub data: [f32; 4],
}

/// Reach 0x140B1E240 / Halo 4 0x140BED450. Keep the fractional difference
/// for the alpha ramp, although the index count uses only whole strip places.
pub fn decimated_draw(strip: u32, (share, share2): (f32, f32)) -> Option<DecoratorDraw> {
    let total = strip as f32;
    let first = total * share.clamp(0.0, 1.0);
    let second = (total * share2.clamp(0.0, 1.0)).min(first);
    let vertices = (first as u32).min(strip);
    (vertices > 2).then_some(DecoratorDraw { vertices, data: [total, vertices as f32, second.min(vertices as f32), 0.5 / (first - second).max(1.0)] })
}

/// Reach 0x140B1DD4E: square the ramp twice. The second sample is three
/// units farther in the same scaled distance used for the LOD fade.
pub fn reach_decimation_shares(scale: f32, offset: f32, x: f32, projection_scale: f32) -> (f32, f32) {
    let weight = projection_scale.max(0.001).sqrt().recip();
    let share = |x: f32| {
        let ramp = (x * scale + offset).max(0.0);
        let squared = ramp * ramp;
        (squared * weight) * squared
    };
    let first = share(x).min(1.0);
    (first, share(x + 3.0).min(first))
}

/// Halo 4 0x140BEDE2E: distance is measured from the center, and the floor
/// holds the draw's length without flattening its trailing alpha ramp.
pub fn halo4_decimation_shares(speed: f32, start_distance: f32, floor: f32, distance: f32, detail_scale: f32, pixel_scale: f32) -> (f32, f32) {
    if speed == 0.0 {
        return (1.0, 1.0);
    }
    let x = distance - detail_scale * start_distance;
    let share = |x: f32| (x.max(1e-10).powf(-0.667 * speed) / pixel_scale.max(0.001).sqrt()).min(1.0);
    let first = share(x).max(floor).min(1.0);
    (first, share(x + 10.0).min(first))
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecoratorStrips {
    pub subparts: Vec<Box<[u32]>>,
}

impl RuntimeTag for DecoratorStrips {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let Some(geometry) = root.descend("render geometry") else { return Ok(Self { subparts: Vec::new() }) };
        let temporary = geometry.elements("per mesh temporary");
        let meshes = geometry.elements("meshes");
        let (Some(raw), Some(mesh)) = (temporary.first(), meshes.first()) else { return Ok(Self { subparts: Vec::new() }) };
        let narrow = raw.elements("raw indices");
        let indices: Vec<u32> = if narrow.is_empty() {
            raw.elements("raw indices32").iter().map(|row| row.read_int_any("dword").map_or(u32::MAX, |index| index as u32)).collect()
        } else {
            narrow.iter().map(|row| match row.read_int_any("word").map_or(u16::MAX, |index| index as u16) {
                u16::MAX => u32::MAX,
                index => u32::from(index),
            }).collect()
        };
        let field = |value: i128| if value < 0 { value as u16 as usize } else { value as usize };
        let subparts = mesh.elements("subparts").iter().map(|subpart| {
            let start = field(subpart.read_int_any("index start").unwrap_or(0));
            let end = start.saturating_add(field(subpart.read_int_any("index count").unwrap_or(0))).min(indices.len());
            Box::from(indices.get(start..end).unwrap_or_default())
        }).collect();
        Ok(Self { subparts })
    }

    fn heap_bytes(&self) -> usize {
        self.subparts.capacity() * size_of::<Box<[u32]>>() + self.subparts.iter().map(|part| size_of_val(&**part)).sum::<usize>()
    }
}

impl DecoratorStrips {
    pub fn indices_before(&self, subpart: usize, vertices: u32) -> u32 {
        let Some(strip) = self.subparts.get(subpart) else { return 0 };
        strip_prefix(&strip[..strip.len().min(vertices as usize)], u32::MAX).1.last().copied().unwrap_or(0)
    }
}

/// Each valid window produces one triangle, with parity local to its strip.
/// A discarded index still occupies a strip place in the shader.
fn strip_prefix(strip: &[u32], limit: u32) -> (Vec<[usize; 3]>, Vec<u32>) {
    let mut prefix = Vec::with_capacity(strip.len() + 1);
    let mut triangles = Vec::new();
    let mut start = 0;
    prefix.push(0);
    for (place, &c) in strip.iter().enumerate() {
        if c >= limit {
            start = place + 1;
        } else if place >= start + 2 {
            let [a, b] = [strip[place - 2], strip[place - 1]];
            if a != b && a != c && b != c {
                let ends = if (place - start).is_multiple_of(2) { [place - 1, place] } else { [place, place - 1] };
                triangles.push([place - 2, ends[0], ends[1]]);
            }
        }
        prefix.push(triangles.len() as u32 * 3);
    }
    (triangles, prefix)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reach_decorators_bind_the_views_inline_lights_to_draw() {
        use blam_sim::render::render_lights_reach::simple_light_rows;

        use crate::render::render_lights_screen::InlineLights;

        let first = simple_light_rows([2.0, 3.0, 4.0], [0.0, 0.0, 1.0], [3.0, 1.5, 0.5], [0.5, 2.0, 1.0], [8.0, 4.0]);
        let second = simple_light_rows([5.0, 6.0, 7.0], [1.0, 0.0, 0.0], [1.0, 2.0, 3.0], [0.25, 4.0, 2.0], [6.0, 2.0]);
        let mut view = ReachView::default();
        view.lights.simple.count = 2;
        view.lights.simple.rows[..5].copy_from_slice(&first);
        view.lights.simple.rows[5..10].copy_from_slice(&second);
        // Receiver records may include lights outside the decorator list.
        view.lights.inline = Arc::new(InlineLights { rows: vec![second], by_slot: vec![(0, 0, 1)] });

        let overrides = |view: &ReachView| {
            let mut out = DrawOverrides::default();
            ViewLook::Reach(view).overrides(&mut out, 1.0);
            out.values
        };
        let lit = overrides(&view);
        assert!(lit.contains(&(None, "v_simple_light_count", OverrideValue::Int(2))));
        let Some((None, _, OverrideValue::Rows(rows))) = lit.iter().find(|(_, name, _)| *name == "v_simple_lights") else {
            panic!("missing shared Reach decorator light rows");
        };
        assert_eq!(rows.len(), 40);
        assert_eq!(rows[..5], first);
        assert_eq!(rows[5..10], second);
        assert_eq!(rows[10..], [[0.0; 4]; 30]);

        view.lights.simple = Default::default();
        let unlit = overrides(&view);
        assert!(unlit.contains(&(None, "v_simple_light_count", OverrideValue::Int(0))));
        assert!(unlit.contains(&(None, "v_simple_lights", OverrideValue::Rows(Arc::from([[0.0; 4]; 40])))));
    }

    /// Halo 3 Sapien 0x140840C90 gives the decorator shader the count as a
    /// float4 (150028h) and the view's 8 lights of 5 rows (150000h).
    #[test]
    fn halo3_decorators_take_the_views_simple_lights() {
        let row = [3.0, 1.5, 0.5, 1.0];
        let mut view = Halo3View::default();
        view.lights.simple.count = 1;
        view.lights.simple.rows[2] = row;
        let mut out = DrawOverrides::default();
        ViewLook::Halo3(&view).overrides(&mut out, 1.0);
        assert!(out.values.contains(&(None, "v_simple_light_count", OverrideValue::Vec4([1.0, 0.0, 0.0, 0.0]))));
        let Some((None, _, OverrideValue::Rows(rows))) = out.values.iter().find(|(_, name, _)| *name == "v_simple_lights") else {
            panic!("no light rows for the decorators");
        };
        assert_eq!((rows.len(), rows[2]), (40, row));
    }

    #[test]
    fn strip_restarts_and_degenerates_keep_their_places() {
        let strip = DecoratorStrips { subparts: vec![Box::from([7, 8, 9, 9, 6, u32::MAX, 4, 5, 6, 7])] };
        assert_eq!((0..=10).map(|n| strip.indices_before(0, n)).collect::<Vec<_>>(), [0, 0, 0, 3, 3, 3, 3, 3, 3, 6, 9]);
        let (triangles, _) = strip_prefix(&strip.subparts[0], u32::MAX);
        assert_eq!(triangles, [[0, 1, 2], [6, 7, 8], [7, 9, 8]]);
    }

    #[test]
    fn thinning_keeps_the_fractional_fade_but_not_a_partial_triangle() {
        let draw = decimated_draw(10, (0.55, 0.25)).expect("five vertices");
        assert_eq!(draw.vertices, 5);
        assert_eq!(draw.data, [10.0, 5.0, 2.5, 0.5 / 3.0]);
        assert_eq!(decimated_draw(10, (0.29, 0.25)), None);
        assert_eq!(decimated_draw(10, (1.0, 1.0)).map(|draw| draw.data), Some([10.0, 10.0, 10.0, 0.5]));
        assert_eq!(halo4_decimation_shares(0.0, 20.0, 0.0, 500.0, 1.0, 2.0), (1.0, 1.0));
        let (first, next) = halo4_decimation_shares(1.0, 20.0, 0.6, 500.0, 1.0, 2.0);
        assert_eq!(first, 0.6);
        assert!(next < first);
    }

    #[test]
    fn reach_lod_uses_full_pane_vertical_fov_and_throttle() {
        use blam_sim::render::render_view::reversed_projection;

        let vertical_fov = 2.0 * 0.5_f32.atan();
        let mut view = View {
            projection: reversed_projection(vertical_fov, 16.0 / 9.0, 0.01, None),
            fov_scale: 1.7,
            ..View::default()
        };
        assert_eq!(reach_lod_scales(&view, 0.0), None);
        let (projection, scale) = reach_lod_scales(&view, 2.0).unwrap();
        assert!((projection - 0.5).abs() < 1e-6);
        assert!((scale - 1.718_672_9 * 0.25).abs() < 1e-6);

        view.projection_lod = Some(vertical_fov / 0.86);
        view.projection[1][1] *= 4.0; // A tile narrows the frustum, not the LOD lens.
        let (tiled_projection, tiled_scale) = reach_lod_scales(&view, 2.0).unwrap();
        assert!((tiled_projection - projection).abs() < 1e-6);
        assert!((tiled_scale - scale).abs() < 1e-6);

        view.projection_lod = Some(0.001);
        assert_eq!(reach_lod_scales(&view, 1.0).unwrap().0, 0.001);
    }

    #[test]
    fn reach_standalone_lod_uses_the_orbit_lens() {
        use blam_sim::camera::orbiting_camera::OrbitProjection;

        let mut camera = OrbitProjection {
            center: [0.0; 3],
            scale: 1.0,
            yaw: 0.0,
            pitch: 0.0,
            clip_scale: [0.5, 0.75],
            clip_offset: [0.0, 0.25],
            depth_scale: 1.0,
            depth_map: [0.0, 0.5],
            perspective: 0.375,
        };
        let view = View::of_orbit(&camera, [960, 640]);
        assert_eq!(reach_lod_scales(&view, 1.0).unwrap().0, 0.5);

        camera.perspective = 0.0;
        let view = View::of_orbit(&camera, [960, 640]);
        assert_eq!(reach_lod_scales(&view, 1.0).unwrap().0, (PERSPECTIVE_FOV_Y * 0.5).tan());
    }

    #[test]
    fn reach_decimation_samples_the_fourth_power_at_scaled_distance_plus_three() {
        // The two ramps are 1/2 and 1/8, and the projection weight is 2.
        assert_eq!(reach_decimation_shares(-0.125, 1.0, 4.0, 0.25), (0.125, 0.000_488_281_25));
        assert_eq!(reach_decimation_shares(-0.125, 1.0, 9.0, 0.25), (0.0, 0.0));
        assert_eq!(reach_decimation_shares(0.125, 0.0, 4.0, 0.25), (0.125, 0.125));
        assert_eq!(reach_decimation_shares(0.125, 0.0, 8.0, 0.25), (1.0, 1.0));
    }

    /// Halo 3 0x1407F4250 and 0x14068DB70: a cluster that sees a sky without
    /// lights gets white straight down, not the sun of the cluster before it;
    /// a cluster that sees none (-1) keeps the sun bound before it in the
    /// walk; the frame starts white straight up. The control: a lit sky gives
    /// its own light.
    #[test]
    fn a_sky_without_lights_gives_the_games_white_sun_straight_down() {
        let lit = SunLight { toward: [0.3, 0.4, 0.866], intensity: [0.5, 0.4, 0.3] };
        let skies = [Some(lit), None];
        let cluster = |cluster| ClusterReference { bsp: 0, cluster };
        let order = [cluster(4), cluster(1), cluster(2), cluster(3), cluster(5), cluster(6)];
        let drawn: BTreeSet<_> = [1, 2, 3, 4, 5].map(|cluster| (0, cluster)).into_iter().collect();
        let seen = BTreeMap::from([((0, 1), 0), ((0, 2), 1), ((0, 3), -1), ((0, 5), 9)]);
        let suns = decorator_suns(&order, &drawn, &seen, &skies);
        assert_eq!(suns[&(0, 4)], FRAME_START_SUN, "no sky before any: the frame's start");
        assert_eq!(suns[&(0, 1)], lit, "control: a lit sky gives its light");
        assert_eq!(suns[&(0, 2)], UNLIT_SKY_SUN, "an unlit sky: white, straight down");
        assert_eq!(suns[&(0, 3)], UNLIT_SKY_SUN, "no sky keeps the sun of the cluster drawn before");
        assert_eq!(suns[&(0, 5)], UNLIT_SKY_SUN, "a sky index past the skies");
        assert!(!suns.contains_key(&(0, 6)), "a cluster without decorators asks nothing");
        assert_eq!(UNLIT_SKY_SUN, SunLight { intensity: [1.0; 3], toward: [0.0, 0.0, -1.0] });
    }

    /// The Distance card's fade on asks for no level: Halo 3's constants then
    /// fade from the set's start to its end; held, the level draws whole.
    #[test]
    fn halo3_fade_runs_from_start_to_end_unless_a_level_is_held() {
        let [slope, offset, ..] = halo3_lod_constants(10.0, 20.0, 1.0, None);
        assert!((10.0 * slope + offset - 1.0).abs() < 1e-5, "whole at the start");
        assert!((20.0 * slope + offset - 0.3).abs() < 1e-5, "0.7 gone at the end");
        assert_eq!(halo3_lod_constants(10.0, 20.0, 1.0, Some(1.0)), [0.0, 1.0, 0.0, 0.0], "control: a held level is whole");
    }

    #[test]
    fn a_larger_halo3_picture_draws_decorators_farther() {
        assert_eq!(halo3_picture_scale([1280, 720]), 1.0);
        assert_eq!(halo3_picture_scale([1920, 720]), 1.5);
        assert_eq!(halo3_picture_scale([1280, 1440]), 2.0);
    }

    /// The decorators draw in the wind of the frame: its gusts as they are,
    /// its bend scaled by the page's Sway, and its time while anything sways.
    /// Sway off holds the wind still, its time at 0.
    #[test]
    fn the_wind_of_the_frame_follows_the_pages_sway() {
        let mut view = Halo3View::default();
        view.wind.constants = [[0.25, 0.5, 0.125, 0.0], [0.5, -1.0, 2.0, 2.5]];
        let wind = |sway| {
            let mut out = DrawOverrides::default();
            ViewLook::Halo3(&view).overrides(&mut out, sway);
            let value = |name| out.values.iter().find(|(slot, held, _)| slot.is_none() && *held == name).map(|(_, _, value)| value.clone());
            (value("wind_data"), value("wind_data2"))
        };
        assert_eq!(wind(1.0), (Some(OverrideValue::Vec4([0.25, 0.5, 0.125, 0.0])), Some(OverrideValue::Vec4([0.5, -1.0, 2.0, 2.5]))));
        assert_eq!(wind(0.5).1, Some(OverrideValue::Vec4([0.25, -0.5, 1.0, 2.5])), "half the bend, the same time");
        assert_eq!(wind(0.0), (Some(OverrideValue::Vec4([0.25, 0.5, 0.125, 0.0])), Some(OverrideValue::Vec4([0.0; 4]))), "Sway off holds it");
    }
}
