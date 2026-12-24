//! Visible effect parts and the records their vertex programs draw.

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::effects::{effect_world::{PartKey, PartLocation}, sort_bias::SortBias};
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::objects::object_states::ObjectStates;
use blam_sim::render::camera_fx_settings::ExposureStops;
use blam_sim::render::render_view::View;
use blam_sim::sky_atm::{atmosphere::AtmosphereConstants, atmosphere_fog_halo4::FogTables};
use blam_sim::structures::cluster_partitions::engine_point;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::visibility::visibility_collection::PortalGraph;
use blam_tags::game::GameId;
use blam_tags::math::real_math::{BoundingSphere, SphereTest, sphere_test};

use crate::gpu_particle::particle_emitter_gpu_halo4::NativeEffectDraw;
use crate::main::preview_load::{LayerOutput, SceneBase};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::{Halo1Slot, Halo2Slot, Halo3Slot, Halo4Slot, ReachSlot};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_lights_reach::carrier_shown;
use crate::render::render_quad_batches::{QuadProgram, QuadSource, QuadsNow, quad_indices, quad_mesh};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_mesh::SortPlane;
use crate::render::render_sort::{SortKey, back_to_front, back_to_front_split};
use crate::render::render_stages::{CopyBefore, CopyWhen, DrawOrder, DrawStage, Read, Select, StageDesc, StageKind, TargetRef, TargetSet};
use crate::render::render_transparents::{TRANSPARENT_ENTRY, transparents_stage};
use crate::render::render_view_features::FeatureGame;
use crate::render::render_world::SimWorld;
use crate::render::views::render_view_frame::{GameView, ViewInput};
use crate::render::views::game_views::{Halo1Game, Halo2Game, Halo3Game, Halo4Game, ReachGame};
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialPasses, MaterialSort, MaterialTexture, SortLayer, StorageData};

use super::particle_emitter::{ParticleViewConstants, SOLID_PARTICLE_ENTRY};
use super::particle_emitter_material::ParticleMaterial;
use super::effects::packed_storage_with_details;

pub use super::particle_emitter::ReachParticleFog;

pub trait EffectFeed: Send + Sync {
    fn parts(&self, _sim: &SimWorld, _out: &mut Vec<FeedPart>) {}

    fn records(&self, _part: &FeedPart, _view: &EffectView<'_>, _out: &mut EffectRecords) -> u32 {
        0
    }

    fn gather(&self, view: &EffectView<'_>, seen: &dyn Fn(&FeedPart) -> bool, out: &mut EffectRecords) {
        let mut parts = Vec::new();
        self.parts(view.sim, &mut parts);
        for part in parts.into_iter().filter(seen) {
            let particles = out.particles.len();
            let corners = out.corners.len();
            let count = self.records(&part, view, out);
            let (kind, base) = match (out.particles.len() - particles, out.corners.len() - corners) {
                (added, 0) if added != 0 && added == count as usize => (RecordKind::Particles, particles),
                (0, added) if added != 0 && added == count as usize => (RecordKind::Corners, corners),
                _ => {
                    out.particles.truncate(particles);
                    out.corners.truncate(corners);
                    continue;
                }
            };
            let Ok(base) = u32::try_from(base) else { break };
            out.draws.push(EffectDraw { look: part.look.clone(), element: part.element, kind, base, count, sort: Some(part.sort(view.view)) });
        }
    }
}

pub struct FeedPart {
    pub key: PartKey,
    /// Where it stands, for the view's PVS
    /// ([`RunningPart::pvs_location`](blam_sim::effects::effect_world::RunningPart::pvs_location)).
    pub location: PartLocation,
    /// The object it hangs on: it goes with a hidden type of it.
    pub object: Option<ObjectIndex>,
    pub look: DefinitionId,
    pub element: u16,
    pub bounds: Option<BoundingSphere>,
    pub layer: SortLayer,
    pub center: [f32; 3],
    pub offset: f32,
    pub bias: SortBias,
}

/// Whether a view draws what `object` carries. An effect part of an object of
/// a hidden type goes with it, as do its lights ([`ViewInput::hidden`]); one
/// on no object always shows.
pub(crate) fn carried_shown(input: &ViewInput, objects: &ObjectStates, object: Option<ObjectIndex>) -> bool {
    object.is_none_or(|object| carrier_shown(input, objects.objects(), object))
}

/// Whether the stored PVS of the view keeps a part that stands at
/// `location`; `None` where it has none (Halo CE, Halo 2, a view without a
/// stored row), and the walk decides. Sapien's `effect_update` hides an effect
/// whose location's cluster is not in the PVS, not by the portals (Halo 3
/// 0x1404FB1C0, ODST 0x140562DF0, Reach 0x1405C49D0, Halo 4
/// 0x140653A90, Halo 2 Anniversary 0x140651970), and one whose location is
/// outside every BSP ([`PartLocation::Outside`]); each emitter is then tested
/// against the view's frustum alone (`emitter_in_view` has the addresses). A part with nothing to test
/// ([`RunningPart::pvs_location`](blam_sim::effects::effect_world::RunningPart::pvs_location)
/// unknown, one seen through walls among them) is kept.
///
/// Light volumes, beams, contrails and tracers go with their effect, a looping
/// one too. Their submits draw whatever is marked to draw, and that mark comes
/// from the effect's event status, which reads that the effect was stopped or
/// deleted and never that it is hidden (Halo 3 0x1404F6B20, Halo 4
/// 0x14064CD50). An effect that does not loop is deleted when it is hidden. A
/// looping one on an object is stopped by the object: its root object is active
/// only while its cluster is in `cluster_activation`, which is filled from the
/// same PVS row (Halo 3 0x140427C40, Halo 4 0x1405321F0, Halo 2 Anniversary
/// 0x140530790), and `effect_update_object` stops the effect of an inactive one
/// (Halo 3 0x1404FC917, ODST 0x140564587, Reach 0x1405C5B94, Halo 4
/// 0x14065309F, Halo 2 Anniversary 0x140650F7F).
///
/// Not modeled: profiles a contrail or trailing tracer already left fade out
/// in the game after the row loses them, and here go at once; the clusters
/// that AI and scripts add to `cluster_activation`; and Halo 4's and Halo 2
/// Anniversary's `play even on hidden objects`, whose effects are not stopped
/// (0x140653151, 0x140651031), so what they made while visible stays.
pub(crate) fn in_stored_pvs(cx: &FrameContext<'_>, location: PartLocation) -> Option<bool> {
    kept_by_stored_pvs(cx.game, location)
}

/// [`in_stored_pvs`] of the view `game`.
pub(crate) fn kept_by_stored_pvs(game: &GameView, location: PartLocation) -> Option<bool> {
    Some(pvs_keeps(effect_pvs(game)?, location))
}

/// The view's stored PVS row for effects ([`effect_pvs_row`]).
fn effect_pvs(game: &GameView) -> Option<&[ClusterReference]> {
    match game {
        GameView::Halo3(view) => view.effect_pvs.as_deref(),
        GameView::Reach(view) => view.effect_pvs.as_deref(),
        GameView::Halo4(view) => view.effect_pvs.as_deref(),
        GameView::Halo1(_) | GameView::Halo2(_) => None,
    }
}

fn pvs_keeps(row: &[ClusterReference], location: PartLocation) -> bool {
    match location {
        PartLocation::Unknown => true,
        PartLocation::Outside => false,
        PartLocation::Cluster(cluster) => row.contains(&cluster),
    }
}

/// The stored PVS row that chooses a view's effects: Sapien's
/// `game_globals->cluster_pvs`, which an editor that draws fills from the
/// doors-open row of its camera's cluster alone (Halo 3 0x140422150, ODST
/// 0x140432670, Reach 0x1404B9BA0, Halo 4 0x14052A9A0, Halo 2 Anniversary
/// 0x140528FC0, each through the zone set's `cluster pvs`, not `cluster pvs
/// doors closed`). The doors-open and doors-closed rows of the players'
/// clusters are mixed by portal activation only when the game runs without
/// drawing (`SAPIEN_NO_RENDER`; Reach 0x1404AD860 through 0x1404986E0).
/// Empty when the camera was never in a cluster, as Sapien's is; `None` with
/// every cluster shown or no stored PVS, and the walk then decides.
pub(crate) fn effect_pvs_row(portals: &PortalGraph, start: Option<ClusterReference>, all_clusters: bool) -> Option<Arc<[ClusterReference]>> {
    if all_clusters {
        return None;
    }
    match start {
        Some(camera) => portals.pvs_row(camera).map(Arc::from),
        None => Some(Arc::from(Vec::new())),
    }
}

impl FeedPart {
    pub fn sort(&self, view: &View) -> SortKey {
        SortKey::new(view, &MaterialSort { layer: self.layer, offset: self.offset + self.bias.offset() }, 0, self.center)
    }
}

pub struct EffectView<'a> {
    pub view: &'a View,
    pub time: f32,
    pub terms: &'a EffectViewTerms,
    pub sim: &'a SimWorld,
    pub objects: &'a ObjectStates,
}

#[derive(Default, Clone)]
pub struct EffectViewTerms {
    pub exposure: ExposureStops,
    pub fog: ParticleFog,
    pub scale: f32,
    /// On an object page whose light is set (Light Follows Camera, or off):
    /// the lighting constants a lit particle with no sample of its own takes
    /// (`studio_particle_lighting`). `None` keeps the default probe.
    pub studio_lighting: Option<[[f32; 4]; 10]>,
}

#[derive(Default, Clone)]
pub enum ParticleFog {
    #[default]
    None,
    Halo2([[f32; 4]; 4]),
    Halo3(AtmosphereConstants),
    Reach(ReachParticleFog),
    Halo4(Arc<FogTables>),
}

#[derive(Default)]
pub struct EffectRecords {
    pub particles: Vec<ParticleRecord>,
    pub corners: Vec<CornerRecord>,
    pub draws: Vec<EffectDraw>,
    pub(super) corner_details: Vec<ParticleCornerDetail>,
    particle_draws: Vec<(usize, ParticleDrawProperties)>,
}

impl EffectRecords {
    pub(crate) fn push_particle_draw(&mut self, draw: EffectDraw, properties: ParticleDrawProperties) {
        self.particle_draws.push((self.draws.len(), properties));
        self.draws.push(draw);
    }

    pub(super) fn particle_storage(&self) -> Option<(u32, u32, StorageData)> {
        packed_storage_with_details(&self.corners, &self.particles, &self.corner_details)
    }

    pub(super) fn particle_properties(&self, ordinal: usize) -> Option<&ParticleDrawProperties> {
        let at = self.particle_draws.binary_search_by_key(&ordinal, |&(at, _)| at).ok()?;
        Some(&self.particle_draws[at].1)
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct ParticleDrawProperties {
    pub center: Option<[f32; 3]>,
    pub bucketed: bool,
    pub scroll: [f32; 2],
    pub lighting: Option<[[f32; 4]; 10]>,
    /// At gather: first detail record and the matching corner index. At
    /// submission: first detail word in storage and the matching corner.
    pub details: Option<[u32; 2]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordKind {
    Particles,
    Corners,
}

pub struct EffectDraw {
    pub look: DefinitionId,
    pub element: u16,
    pub kind: RecordKind,
    pub base: u32,
    pub count: u32,
    pub sort: Option<SortKey>,
}

/// Offsets are in 32-bit words; the vertex program reads a scalar array.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ParticleRecord {
    pub center: [f32; 3],       // 0
    pub rotation: f32,          // 3, radians
    pub axis: [f32; 3],         // 4
    pub size: f32,              // 7
    pub aspect: f32,            // 8
    pub frames: u32,            // 9: frame, next frame, blend and mirrors
    pub near: [f32; 2],         // 10: inverse range and cutoff
    pub color: [f32; 4],        // 12
    pub registration: [f32; 2], // 16
    pub black_point: f32,       // 18
    pub palette: f32,           // 19
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CornerRecord {
    pub position: [f32; 3], // 0
    pub uv: [f32; 2],       // 3
    pub color: [f32; 4],    // 5
    pub black_point: f32,  // 9
    pub fade: f32,         // 10
    pub palette: f32,      // 11
}

/// Only free particle geometry needs these interpolants. The common 48-byte
/// corner still belongs to sprites, widgets and trail feeds as well.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ParticleCornerDetail {
    pub next_sprite: [f32; 2], // 0
    pub billboard: [f32; 2],   // 2
    pub lean: [[f32; 3]; 2],   // 4
    pub normal: [f32; 3],      // 10
    pub add: [f32; 3],         // 13
    pub frame_blend: f32,      // 16
}

/// A running part and its load-time material share this allocation.
#[derive(Clone)]
pub struct DefinitionId(Arc<dyn Any + Send + Sync>);

impl std::fmt::Debug for DefinitionId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("DefinitionId").field(&Arc::as_ptr(&self.0).cast::<()>()).finish()
    }
}

impl DefinitionId {
    pub fn of<D: Any + Send + Sync>(definition: &Arc<D>) -> Self {
        Self(Arc::clone(definition) as Arc<dyn Any + Send + Sync>)
    }
}

impl PartialEq for DefinitionId {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for DefinitionId {}

impl Hash for DefinitionId {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.0).cast::<()>().hash(state);
    }
}

#[derive(Clone)]
pub enum EffectMaterial {
    Particles(Arc<ParticleMaterial>),
    Quads(Arc<QuadSource>),
    Halo2Beam(Arc<crate::gpu_particle::contrail_gpu::H2BeamMaterial>),
}

#[derive(Debug, Clone)]
pub struct EffectStageDraw {
    pub instance: u32,
    pub indices: Range<u32>,
    pub sort: Option<SortKey>,
    pub native: Option<NativeEffectDraw>,
    pub(crate) particle: ParticleDrawProperties,
}

impl EffectStageDraw {
    pub fn new(instance: u32, indices: Range<u32>, sort: Option<SortKey>) -> Self {
        Self { instance, indices, sort, native: None, particle: ParticleDrawProperties::default() }
    }

    pub fn with_native(mut self, native: NativeEffectDraw) -> Self {
        self.native = Some(native);
        self
    }

    pub(super) fn with_particle(mut self, properties: &ParticleDrawProperties, detail_base: u32) -> Self {
        self.particle = properties.clone();
        if let Some([first, corner]) = properties.details {
            let stride = (size_of::<ParticleCornerDetail>() / 4) as u32;
            self.particle.details = first.checked_mul(stride)
                .and_then(|offset| detail_base.checked_add(offset)).map(|word| [word, corner]);
        }
        self
    }

    pub(crate) fn sort_center(&self) -> Option<[f32; 3]> {
        self.particle.center
    }

    pub(crate) fn reach_bucketed(&self) -> bool {
        self.particle.bucketed
    }
}

/// The stage keeps this allocation alive until the packet has been recorded.
/// All draw ranges of the stage refer to the same index list and storage.
#[derive(Debug, Clone)]
pub struct EffectStage {
    pub draws: Vec<EffectStageDraw>,
    pub indices: Vec<u32>,
    pub storage: StorageData,
    pub terms: Arc<EffectViewTerms>,
    pub(crate) view: Arc<ParticleViewConstants>,
    pub(crate) distortion_depth_test: bool,
}

impl EffectStage {
    pub fn new(draws: Vec<EffectStageDraw>, indices: Vec<u32>, storage: StorageData, terms: Arc<EffectViewTerms>, view: &View) -> Self {
        Self { draws, indices, storage, terms, view: Arc::new(ParticleViewConstants::new(view)), distortion_depth_test: false }
    }
}

impl std::fmt::Debug for EffectViewTerms {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EffectViewTerms").field("scale", &self.scale).finish_non_exhaustive()
    }
}

#[derive(Clone)]
struct Look {
    material: EffectMaterial,
    instance: u32,
    slot: DrawSlot,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DrawSlot {
    Transparent,
    Solid,
    Distortion,
}

#[derive(Clone)]
pub struct EffectLayer {
    feeds: Vec<Arc<dyn EffectFeed>>,
    looks: HashMap<DefinitionId, Vec<Look>>,
    /// One stable traversal for preload and for rebasing.
    order: Vec<(DefinitionId, usize)>,
}

impl EffectLayer {
    pub fn new(sink: &mut SceneSink, feeds: Vec<Box<dyn EffectFeed>>, looks: Vec<(DefinitionId, EffectMaterial)>) -> Self {
        let mut layer = Self { feeds: feeds.into_iter().map(Arc::from).collect(), looks: HashMap::new(), order: Vec::new() };
        let mut quads = QuadProgram::reading_corners(Arc::new(|draw, _| {
            draw.effect.map(|effect| QuadsNow { quads: effect.storage.clone(), weight: 1.0 })
        }));
        let mut particle_materials = HashMap::new();
        let mut instances = HashMap::new();
        for (key, material) in looks {
            let (id, slot) = match &material {
                EffectMaterial::Particles(passes) => (
                    *particle_materials.entry(Arc::as_ptr(passes)).or_insert_with(|| {
                        sink.material(MaterialEntry { passes: passes.clone(), origin: None, wants_scope_camera: false })
                    }),
                    passes.slot(),
                ),
                EffectMaterial::Quads(source) => {
                    let key = quads.key(sink, source);
                    let Some(id) = quads.material(key) else { continue };
                    (id, DrawSlot::Transparent)
                }
                EffectMaterial::Halo2Beam(passes) => (
                    sink.material(MaterialEntry { passes: passes.clone(), origin: None, wants_scope_camera: false }),
                    DrawSlot::Transparent,
                ),
            };
            let instance = *instances.entry(id).or_insert_with(|| {
                let mesh = sink.mesh(quad_mesh(id));
                sink.instance(Instance {
                    mesh,
                    transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
                    lighting: InstanceLighting::None,
                    cubemap: None,
                    fade: Default::default(),
                    cluster: None,
                    tags: DrawableTags::PARTICLES,
                    pick: PickId::NONE,
                    object: None,
                    parts: PartChoice::None,
                    layer: Layer::Particles,
                })
            });
            let elements = layer.looks.entry(key.clone()).or_default();
            layer.order.push((key, elements.len()));
            elements.push(Look { material, instance, slot });
        }
        layer
    }

    fn look(&self, draw: &EffectDraw) -> Option<&Look> {
        self.looks.get(&draw.look)?.get(usize::from(draw.element))
    }

    fn gather<G: FeatureGame>(&self, cx: &FrameContext<'_>, slot: impl Fn(DrawSlot) -> bool) -> (EffectRecords, Arc<EffectViewTerms>) {
        let terms = Arc::new(G::effect_terms(cx));
        let view = EffectView { view: &cx.input.view, time: cx.time, terms: &terms, sim: cx.sim, objects: cx.world.objects };
        let frustum = view.view.frustum();
        let seen = |part: &FeedPart| {
            if !self.looks.get(&part.look).is_some_and(|looks| looks.iter().any(|look| slot(look.slot))) {
                return false;
            }
            if !carried_shown(cx.input, cx.world.objects, part.object) {
                return false;
            }
            // A contrail's origin can be outside while the strip is still in view.
            if part.bounds.is_some_and(|bounds| sphere_test(&frustum, &bounds) == SphereTest::Outside) {
                return false;
            }
            if let Some(kept) = in_stored_pvs(cx, part.location) {
                return kept;
            }
            if let (Some(walk), Some(bounds), Some(_)) = (&cx.visible.walk, part.bounds, part.location.cluster()) {
                // A sphere can cross a portal even if its own cluster is absent.
                return cx.visible.clusters.iter().any(|cluster| walk.region.test_sphere(*cluster, engine_point(bounds.center), bounds.radius));
            }
            true
        };
        let mut records = EffectRecords::default();
        for feed in &self.feeds {
            feed.gather(&view, &seen, &mut records);
        }
        // Keep draw ordinals: the particle sidecar is keyed by the original
        // draw index. Pack filters the draws for the requested slots.
        (records, terms)
    }

    fn pack<'a>(&'a self, gathered: EffectRecords, terms: Arc<EffectViewTerms>, view: &View) -> impl Iterator<Item = (DrawSlot, Arc<EffectStage>)> + use<'a> {
        let EffectRecords { corners, particles, draws, particle_draws, corner_details } = gathered;
        let storage = packed_storage_with_details(&corners, &particles, &corner_details);
        let view = Arc::new(ParticleViewConstants::new(view));
        [DrawSlot::Transparent, DrawSlot::Solid, DrawSlot::Distortion].into_iter().filter_map(move |slot| {
            let (particle_base, detail_base, storage) = storage.as_ref()?;
            let mut submissions = Vec::new();
            let mut indices = Vec::new();
            let mut particle_draws = particle_draws.iter().peekable();
            for (ordinal, draw) in draws.iter().enumerate() {
                let properties = particle_draws.next_if(|(at, _)| *at == ordinal).map(|(_, properties)| properties);
                let Some(look) = self.look(draw).filter(|look| look.slot == slot) else { continue };
                let Some(end) = draw.base.checked_add(draw.count) else { continue };
                if draw.count == 0 {
                    continue;
                }
                let range = draw.base..end;
                let Ok(start) = u32::try_from(indices.len()) else { break };
                match (&look.material, draw.kind) {
                    (EffectMaterial::Quads(_) | EffectMaterial::Halo2Beam(_), RecordKind::Corners)
                        if end as usize <= corners.len() && draw.count.is_multiple_of(4) =>
                    {
                        indices.extend(quad_indices(0..draw.count / 4).map(|index| index + draw.base));
                    }
                    (EffectMaterial::Particles(_), RecordKind::Corners) if end as usize <= corners.len() => indices.extend(range),
                    (EffectMaterial::Particles(_), RecordKind::Particles) if end as usize <= particles.len() => {
                        let (Some(first), Some(last)) = (particle_base.checked_add(range.start), particle_base.checked_add(range.end)) else { continue };
                        if last > u32::MAX / 4 {
                            continue;
                        }
                        indices.extend(quad_indices(first..last));
                    }
                    (EffectMaterial::Particles(_) | EffectMaterial::Quads(_) | EffectMaterial::Halo2Beam(_), RecordKind::Particles | RecordKind::Corners) => continue,
                }
                let Ok(end) = u32::try_from(indices.len()) else { break };
                if matches!(&look.material, EffectMaterial::Halo2Beam(_)) {
                    // Every turn of a beam's shader draws the same quad.
                    submissions.extend(self.looks[&draw.look].iter().map(|turn| {
                        let mut submission = EffectStageDraw::new(turn.instance, start..end, draw.sort);
                        if let Some(properties) = properties {
                            submission.particle = properties.clone();
                        }
                        submission
                    }));
                    continue;
                }
                let submission = EffectStageDraw::new(look.instance, start..end, draw.sort);
                let submission = match properties {
                    Some(properties) => submission.with_particle(properties, *detail_base),
                    None => submission,
                };
                submissions.push(submission);
            }
            (!submissions.is_empty()).then(|| (slot, Arc::new(EffectStage {
                draws: submissions,
                indices,
                storage: storage.clone(),
                terms: terms.clone(),
                view: view.clone(),
                distortion_depth_test: false,
            })))
        })
    }

    pub(crate) fn distortion<G: FeatureGame>(&self, cx: &FrameContext<'_>) -> Option<Arc<EffectStage>> {
        let (records, terms) = self.gather::<G>(cx, |slot| slot == DrawSlot::Distortion);
        self.pack(records, terms, &cx.input.view).find_map(|(slot, stage)| (slot == DrawSlot::Distortion).then_some(stage))
    }

    fn stages<G: FeatureGame>(
        &self,
        cx: &FrameContext<'_>,
        out: &mut StageList<G>,
        solid: G::Slot,
        mut more: impl FnMut(&Arc<EffectStage>, &mut StageList<G>),
    ) {
        let (records, terms) = self.gather::<G>(cx, |slot| slot != DrawSlot::Distortion);
        if records.draws.is_empty() {
            return;
        }
        for (slot, effects) in self.pack(records, terms, &cx.input.view) {
            more(&effects, out);
            if slot == DrawSlot::Distortion {
                continue;
            }
            out.push(if slot == DrawSlot::Solid { solid } else { G::TRANSPARENTS }, color_stage(cx.world.assets.game, slot, effects));
        }
    }

    fn instances_in(&self, slot: DrawSlot) -> impl Iterator<Item = u32> + '_ {
        self.order.iter().filter_map(move |(key, element)| {
            let look = &self.looks[key][*element];
            (look.slot == slot).then_some(look.instance)
        })
    }

    fn images(&self, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        for (key, element) in &self.order {
            match &self.looks[key][*element].material {
                EffectMaterial::Particles(material) => material.visit_images(visit),
                EffectMaterial::Quads(quad) => {
                    visit(quad.image.clone(), TextureKind::D2);
                    if let Some(second) = &quad.second {
                        visit(second.clone(), TextureKind::D2);
                    }
                }
                EffectMaterial::Halo2Beam(material) => material.images(&mut |texture, kind| visit(texture.clone(), kind)),
            }
        }
    }
}

fn color_stage(game: Option<GameId>, slot: DrawSlot, effects: Arc<EffectStage>) -> StageDesc {
    let color = match game {
        Some(GameId::Halo3 | GameId::Halo3Odst) => vec![TargetRef::Hdr, TargetRef::Frame(TargetId::Dark)],
        Some(GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp) => vec![TargetRef::Hdr],
        Some(GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5) | None => vec![TargetRef::Ldr],
    };
    let targets = TargetSet { color, depth: Some(TargetRef::Depth), inputs: Vec::new() };
    let stage = if slot == DrawSlot::Solid {
        StageDesc {
            targets,
            ..StageDesc::draw(StageId::SolidParticles, DrawStage { entry: SOLID_PARTICLE_ENTRY, order: DrawOrder::FrontToBack, ..DrawStage::default() })
        }
    } else if game == Some(GameId::Halo2) {
        // Halo 2 effects test depth in the sorted queue. Their distortion
        // shaders sample the picture copy, with no scene-depth lookup.
        StageDesc {
            targets,
            ..StageDesc::draw(StageId::Transparents, DrawStage { entry: TRANSPARENT_ENTRY, ..DrawStage::default() })
        }
    } else {
        transparents_stage(StageId::Transparents, targets, TRANSPARENT_ENTRY)
    };
    let fog_table = matches!(&effects.terms.fog, ParticleFog::Reach(_));
    let mut stage = stage_with_effects(stage, effects);
    if fog_table {
        stage.reads.push((TargetRef::Frame(TargetId::FogTable), Read::Sample));
    }
    if game == Some(GameId::Halo2)
        && let StageKind::Draw(draw) = &mut stage.kind
    {
        let copy = TargetRef::Frame(TargetId::Behind);
        draw.order = DrawOrder::Halo2Transparents;
        draw.copy_before.push(CopyBefore { from: TargetRef::Ldr, to: copy, when: CopyWhen::EachDraw });
        stage.reads.push((copy, Read::Material));
    }
    stage
}

/// Warming resolves and binds the real passes without recording draws.
/// Every loaded instance can share one triangle and one buffer big enough
/// for either the corner or the billboard program.
pub(crate) fn warm_effect_batch(
    view: &View,
    terms: Arc<EffectViewTerms>,
    instances: impl IntoIterator<Item = u32>,
) -> Option<Arc<EffectStage>> {
    let mut seen = HashSet::new();
    let draws: Vec<_> = instances.into_iter().filter(|&instance| seen.insert(instance))
        .map(|instance| EffectStageDraw::new(instance, 0..3, None)).collect();
    if draws.is_empty() {
        return None;
    }
    let storage = StorageData::new(Arc::from([0u8; 3 * size_of::<CornerRecord>()]));
    Some(Arc::new(EffectStage::new(draws, vec![0, 1, 2], storage, terms, view)))
}

/// Reach Sapien 0x140BB51C0 and 0x140BB72B0. Particle candidates enter a
/// separate 256-entry queue. At most four are reinserted individually, in
/// reverse submission order; more are sorted and placed in four buckets.
/// The main transparency sort sees a bucket's first point; only after the
/// plane/point sort are its members expanded (0x140BB4FA0, 0x140BB6550).
pub(crate) fn reach_transparent_order(
    view: &View,
    keys: &[SortKey],
    centers: &[[f32; 3]],
    planes: &[Option<SortPlane>],
    bucketed: &[bool],
) -> Vec<usize> {
    const LIMIT: usize = 256;
    enum Element {
        Draw(usize),
        Bucket(Range<usize>),
    }
    let mut candidates = Vec::new();
    let mut elements = Vec::with_capacity(keys.len());
    for (at, &marked) in bucketed.iter().enumerate() {
        if !marked {
            elements.push(Element::Draw(at));
        } else if candidates.len() < LIMIT {
            candidates.push(at);
        }
    }
    if candidates.len() <= 4 {
        elements.extend(candidates.iter().rev().copied().map(Element::Draw));
    } else {
        let candidate_keys: Vec<_> = candidates.iter().map(|&at| keys[at]).collect();
        candidates = back_to_front(&candidate_keys).into_iter().map(|at| candidates[at]).collect();
        let cuts = reach_bucket_cuts(candidates.windows(2).map(|pair| (keys[pair[1]].z_sort - keys[pair[0]].z_sort).abs()));
        let mut start = 0;
        for end in cuts.into_iter().chain([candidates.len()]) {
            elements.push(Element::Bucket(start..end));
            start = end;
        }
    }
    let representative = |element: &Element| match element {
        Element::Draw(at) => *at,
        Element::Bucket(range) => candidates[range.start],
    };
    let main_keys: Vec<_> = elements.iter().map(|element| keys[representative(element)]).collect();
    let main_centers: Vec<_> = elements.iter().map(|element| centers[representative(element)]).collect();
    let main_planes: Vec<_> = elements.iter().map(|element| planes[representative(element)]).collect();
    let mut order = Vec::with_capacity(keys.len());
    for at in back_to_front_split(view, &main_keys, &main_centers, &main_planes) {
        match &elements[at] {
            Element::Draw(at) => order.push(*at),
            Element::Bucket(range) => order.extend_from_slice(&candidates[range.clone()]),
        }
    }
    order
}

/// The three widest gaps, with Reach's strict replacement and right-child
/// tie in the three-entry min heap (0x140BB72B0).
fn reach_bucket_cuts(distances: impl IntoIterator<Item = f32>) -> [usize; 3] {
    let mut heap = [(0.0, 0); 3];
    for (at, distance) in distances.into_iter().enumerate() {
        let entry = (distance, at + 1);
        if at < 3 {
            let mut index = at;
            while index > 0 && heap[(index - 1) / 2].0 > distance {
                let parent = (index - 1) / 2;
                heap[index] = heap[parent];
                index = parent;
            }
            heap[index] = entry;
        } else if distance > heap[0].0 {
            let child = if heap[1].0 < heap[2].0 { 1 } else { 2 };
            if distance > heap[child].0 {
                heap[0] = heap[child];
                heap[child] = entry;
            } else {
                heap[0] = entry;
            }
        }
    }
    let mut cuts = heap.map(|(_, at)| at);
    cuts.sort_unstable();
    cuts
}

pub(crate) fn stage_with_effects(mut stage: StageDesc, effects: Arc<EffectStage>) -> StageDesc {
    if let StageKind::Draw(draw) = &mut stage.kind {
        draw.select = Select::default();
        draw.effects.push(effects);
    }
    stage
}

impl LayerOutput for EffectLayer {
    fn rebase(&mut self, at: SceneBase) {
        for (key, element) in &self.order {
            if let Some(look) = self.looks.get_mut(key).and_then(|elements| elements.get_mut(*element)) {
                look.instance += at.instance;
            }
        }
    }
}

macro_rules! feature {
    ($($game:ty => $solid:expr),+ $(,)?) => {$(
        impl FrameFeature<$game> for EffectLayer {
            fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<$game>) {
                self.stages::<$game>(cx, out, $solid, |_, _| {});
            }

            fn images(&self, _cx: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
                self.images(visit);
            }
        }
    )+};
}

feature!(
    Halo1Game => Halo1Slot::EffectScenery,
    ReachGame => ReachSlot::SolidParticles,
    Halo4Game => Halo4Slot::SolidParticles,
);

impl FrameFeature<Halo3Game> for EffectLayer {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        self.stages::<Halo3Game>(cx, out, Halo3Slot::SolidParticles, |_, _| {});
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        let terms = Arc::new(Halo3Game::effect_terms(cx));
        for (route, slot) in [(DrawSlot::Solid, Halo3Slot::SolidParticles), (DrawSlot::Transparent, Halo3Slot::Transparents)] {
            if let Some(batch) = warm_effect_batch(&cx.input.view, terms.clone(), self.instances_in(route)) {
                out.push(slot, color_stage(cx.world.assets.game, route, batch));
            }
        }
    }

    fn images(&self, _cx: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        self.images(visit);
    }
}

impl FrameFeature<Halo2Game> for EffectLayer {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        self.stages::<Halo2Game>(cx, out, Halo2Slot::Particles, |batch, out| {
            crate::gpu_particle::contrail_gpu::halo2_beam_static_stages(cx, batch, out);
        });
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        // An emitter outside the opening view may have no live particles
        // until the camera approaches it. Include every loaded material.
        let terms = Arc::new(Halo2Game::effect_terms(cx));
        for (route, slot) in [(DrawSlot::Solid, Halo2Slot::Particles), (DrawSlot::Transparent, Halo2Slot::Transparents)] {
            if let Some(batch) = warm_effect_batch(&cx.input.view, terms.clone(), self.instances_in(route)) {
                crate::gpu_particle::contrail_gpu::halo2_beam_static_stages(cx, &batch, out);
                out.push(slot, color_stage(cx.world.assets.game, route, batch));
            }
        }
    }

    fn images(&self, _cx: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        self.images(visit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::effects::particles::SpriteShader;
    use blam_tags::render_method::AlphaBlendMode;
    use super::super::particle_emitter_material::ParticleReads;

    #[test]
    fn warm_halo3_batches_use_loaded_looks_without_live_parts() {
        let mut sink = SceneSink::default();
        let plane = |blend, distortion| {
            let shader = Arc::new(SpriteShader { distortion, ..SpriteShader::plain(blend) });
            let passes = ParticleMaterial::of(&shader, None, GameId::Halo3, ParticleReads::default()).expect("particle material");
            (DefinitionId::of(&shader), EffectMaterial::Particles(Arc::new(passes)))
        };
        let layer = EffectLayer::new(&mut sink, Vec::new(), vec![
            plane(AlphaBlendMode::AlphaBlend, None),
            plane(AlphaBlendMode::Opaque, None),
            plane(AlphaBlendMode::Additive, Some(1.0)),
        ]);
        assert!(layer.feeds.is_empty());
        for (route, expected_instance, expected_stage) in [
            (DrawSlot::Transparent, 0, StageId::Transparents),
            (DrawSlot::Solid, 1, StageId::SolidParticles),
        ] {
            let batch = warm_effect_batch(&View::default(), Arc::default(), layer.instances_in(route)).expect("loaded look");
            assert_eq!(batch.draws.len(), 1);
            assert_eq!(batch.draws[0].instance, expected_instance);
            assert_eq!(batch.draws[0].indices, 0..3);
            let stage = color_stage(Some(GameId::Halo3), route, batch);
            assert_eq!(stage.id, expected_stage);
            assert_eq!(stage.targets.color, [TargetRef::Hdr, TargetRef::Frame(TargetId::Dark)]);
            assert_eq!(stage.depth_read_only, route == DrawSlot::Transparent);
        }
        assert_eq!(layer.instances_in(DrawSlot::Distortion).collect::<Vec<_>>(), [2]);
    }

    #[test]
    fn definition_identity_is_the_shared_allocation() {
        let look = Arc::new(7u32);
        assert_eq!(DefinitionId::of(&look), DefinitionId::of(&look.clone()));
        assert_ne!(DefinitionId::of(&look), DefinitionId::of(&Arc::new(7u32)));
    }

    #[test]
    fn shader_records_are_tightly_packed() {
        assert_eq!(size_of::<ParticleRecord>(), 80);
        assert_eq!(std::mem::offset_of!(ParticleRecord, color), 48);
        assert_eq!(size_of::<CornerRecord>(), 48);
        assert_eq!(std::mem::offset_of!(CornerRecord, fade), 40);
    }

    #[test]
    fn part_sort_adds_the_bias_to_the_current_view_distance_once() {
        let view = View { position: [1.0, 0.0, 0.0], forward: [1.0, 0.0, 0.0], ..View::default() };
        let part = FeedPart {
            key: PartKey { run: 0, slot: 0 },
            location: PartLocation::Unknown,
            object: None,
            look: DefinitionId::of(&Arc::new(())),
            element: 0,
            bounds: None,
            layer: SortLayer::NORMAL,
            center: [5.0, 0.0, 0.0],
            offset: 1.0,
            bias: SortBias::steps(5),
        };
        assert_eq!(part.sort(&view).z_sort, -5.25);
        let turned = View { forward: [-1.0, 0.0, 0.0], ..view };
        assert_eq!(part.sort(&turned).z_sort, 2.75);
    }

    #[test]
    fn reach_buckets_are_indivisible_in_the_surface_sort() {
        let depths = [-20.0, -19.0, -17.0, -10.0, -6.0, -5.0, -1.0, -18.0, -7.0];
        let keys = depths.map(|z_sort| SortKey { layer: SortLayer::NORMAL, region: 0, z_sort });
        let order = reach_transparent_order(
            &View::default(),
            &keys,
            &[[0.0; 3]; 9],
            &[None; 9],
            &[true, true, true, true, true, true, true, false, false],
        );
        assert_eq!(order, [0, 1, 2, 7, 3, 8, 4, 5, 6]);
    }

    #[test]
    fn reach_keeps_small_queues_individual_and_discards_bucket_overflow() {
        let key = SortKey { layer: SortLayer::NORMAL, region: 0, z_sort: 0.0 };
        let view = View::default();
        let small = reach_transparent_order(&view, &[key; 4], &[[0.0; 3]; 4], &[None; 4], &[true, false, true, true]);
        assert_eq!(small, [1, 3, 2, 0], "equal-depth candidates are appended in reverse submission order");
        let full = reach_transparent_order(&view, &[key; 257], &[[0.0; 3]; 257], &[None; 257], &[true; 257]);
        assert_eq!(full, (0..256).collect::<Vec<_>>());
    }

    fn cluster(cluster: u16) -> ClusterReference {
        ClusterReference { bsp: 0, cluster }
    }

    /// Three clusters: 0 sees 1 with the doors open but not with them closed.
    fn doored_graph() -> PortalGraph {
        use blam_sim::visibility::visibility_collection::{BspPortals, ClusterPortals, ClusterPvs};
        let pvs = ClusterPvs { cluster_count: 3, rows: vec![0b011, 0b110, 0b100], doors_closed: Some(vec![0b001, 0b010, 0b100]) };
        let bsp = BspPortals { index: 0, clusters: vec![ClusterPortals::default(); 3], pvs: Some(pvs), ..BspPortals::default() };
        PortalGraph { bsps: vec![bsp], ..PortalGraph::default() }
    }

    /// The PVS that chooses effects is the doors-open row of the camera's
    /// cluster: an editor that draws fills it that way, from the zone set's
    /// `cluster pvs` and not `cluster pvs doors closed` (the last argument 0
    /// to the row lookup: Reach Sapien 0x1404B9C80, Halo 3 0x14042221F, ODST
    /// 0x14043273F, Halo 4 0x14052AA88).
    /// Outside the map it is empty; with every cluster shown, or no stored
    /// PVS, there is none.
    #[test]
    fn effects_are_chosen_by_the_camera_clusters_doors_open_row() {
        let graph = doored_graph();
        assert_eq!(effect_pvs_row(&graph, Some(cluster(0)), false).as_deref(), Some(&[cluster(0), cluster(1)][..]), "doors open");
        assert_eq!(effect_pvs_row(&graph, Some(cluster(2)), false).as_deref(), Some(&[cluster(2)][..]));
        assert_eq!(effect_pvs_row(&graph, None, false).as_deref(), Some(&[][..]), "never in a cluster");
        assert!(effect_pvs_row(&graph, Some(cluster(0)), true).is_none(), "every cluster shown");
        let mut bare = doored_graph();
        bare.bsps[0].pvs = None;
        assert!(effect_pvs_row(&bare, Some(cluster(0)), false).is_none(), "no stored PVS");
    }

    /// Halo 3, ODST (the Halo 3 view), Reach, Halo 4 and Halo 2 Anniversary
    /// (the Halo 4 view) keep an effect part by the stored row; Halo CE and
    /// Halo 2 have none, and a view without a level neither. A part with no
    /// cluster to test, one seen through walls, is kept; one outside every
    /// BSP is not (Reach Sapien 0x1405C4B35).
    #[test]
    fn halo3_reach_and_halo4_views_keep_effects_by_the_stored_row() {
        use crate::render::views::game_views::{Halo3View, Halo4View, ReachView};
        let row: Option<Arc<[ClusterReference]>> = Some(Arc::from(vec![cluster(1)]));
        let views = [
            GameView::Halo3(Box::new(Halo3View { effect_pvs: row.clone(), ..Halo3View::default() })),
            GameView::Reach(Box::new(ReachView { effect_pvs: row.clone(), ..ReachView::default() })),
            GameView::Halo4(Box::new(Halo4View { effect_pvs: row, ..Halo4View::default() })),
        ];
        for view in &views {
            let row = effect_pvs(view).expect("a stored row");
            assert!(pvs_keeps(row, PartLocation::Cluster(cluster(1))));
            assert!(!pvs_keeps(row, PartLocation::Cluster(cluster(2))));
            assert!(pvs_keeps(row, PartLocation::Unknown), "seen through walls");
            assert!(!pvs_keeps(row, PartLocation::Outside), "outside every BSP");
        }
        assert!(effect_pvs(&GameView::Halo1(Box::default())).is_none());
        assert!(effect_pvs(&GameView::Halo2(Box::default())).is_none());
        assert!(effect_pvs(&GameView::Halo3(Box::default())).is_none(), "no level");
        assert!(effect_pvs(&GameView::Halo4(Box::default())).is_none(), "no level");
    }

    /// With the Halo 3, ODST, Halo 4 and Halo 2 Anniversary kits (each passes
    /// over without its own or a GPU): a level's view carries the camera
    /// cluster's stored row, which keeps what stands in that cluster; outside
    /// every cluster the row is empty.
    #[test]
    fn kit_levels_store_the_camera_clusters_effect_row() {
        use crate::harness::world_shot::WorldShot;
        use blam_sim::camera::camera_rules::CameraRules;
        for (game, scenario, rules) in [
            (GameId::Halo3, r"levels\multi\riverworld\riverworld", CameraRules::HALO3),
            (GameId::Halo3Odst, r"levels\atlas\sc110\sc110", CameraRules::ODST),
            (GameId::Halo4, r"levels\multi\z11_valhalla\z11_valhalla", CameraRules::HALO4),
            (GameId::Halo2Amp, r"levels\sway\ca_zanzibar\ca_zanzibar", CameraRules::H2A),
        ] {
            let Some(mut shot) = WorldShot::level(game, scenario, None) else { continue };
            let input = shot.input(shot.opening_camera().view(&rules, [800, 500]));
            let frame = shot.frame(&input);
            let row = effect_pvs(&frame.game).unwrap_or_else(|| panic!("{scenario}: no stored row"));
            match frame.visible.start {
                Some(start) => assert!(pvs_keeps(row, PartLocation::Cluster(start)), "{scenario}: the camera's cluster {start:?} is not in its row"),
                None => assert!(row.is_empty(), "{scenario}: outside every cluster"),
            }
        }
    }
}
