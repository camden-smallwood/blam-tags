//! Put an active BSP's drawable pieces, baked lighting and source rows into the scene.

use std::collections::HashMap;
use std::sync::Arc;

use blam_shade::engine_constants::EngineConstant;
use blam_shade::interface::TextureKind;
use blam_sim::camera::camera_rules::CameraRules;
use blam_sim::camera::flying_camera::FlyingCamera;
use blam_sim::cubemaps::cubemap::{instance_cubemap, structure_part_cubemap};
use blam_sim::objects::object_placement::ObjectOrigin;
use blam_sim::physics::collisions::LeafLocator;
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_sim::scenario::scenario::PlayerStart;
use blam_sim::scenario::scenario_constants::{BspIndex, BspMask};
use blam_sim::scenario::scenario_lightmap::{
    BakedLight, LightmapBsp, LightmapKind, LightmapRecordKind, cluster_light, cluster_part_lighting, halo3_vertex_light, instance_lighting,
    structure_instance_light,
};
use blam_sim::scenario::scenario_lightmap_halo4::{Halo4Entry, SUN_ANALYTICAL_LIGHT, uvs_of};
use blam_sim::scenario::scenario_lightmap_reach::ReachBspLighting;
use blam_sim::scenario::scenario_zone_state::{BspLightingInfo, LoadedBsp, LoadedLevel};
use blam_sim::structures::instance_collector::CollectorRules;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structure_lighting_info_halo4::{Halo4GoboTile, analytic_light_info};
use blam_sim::structures::structure_instance_imposters_reach::POLICY_NEVER_OR_RAINBOW;
use blam_sim::structures::structures::{ImposterPolicy, InstanceInfo, StructureBspModel};
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::{RealMatrix4x3, RealPoint3d};
use blam_tags::render_geometry::{BufferId, GeometryMesh, GeometryPiece, VertexRange, VertexStream};
use blam_tags::render_model::{GeometryPartType, RenderMeshPart};
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshId, MeshPart, PartKind, SortPlane, SortPoint, StreamDesc};
use crate::render::render_object_model::PrtKind;
use crate::render::render_scene::Scene;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_surface_library::{SurfaceKey, SurfaceLibrary};
use crate::render_methods::engine_rows::{ExternTexture, Halo4BspLight, Halo4PieceLight, PieceLight, PieceLights, SkyFollow};
use crate::render_methods::material_build::{LightmapPages, MaterialBuild, SurfaceInputs, guarded_material};
use crate::render_methods::material_pass_rules::Gen3Rules;
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialId, StorageData};

use super::render_structure_halo2::{H2StructureRules, halo2_lightmap_pages, halo2_sort_point};
use super::render_structure_reach::{reach_cluster_light, reach_instance_light};
pub use super::render_structure_halo3::{ClusterParts, Halo3StructureRules};
/// The tag row a scene slot came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstanceOrigin {
    /// A cluster's own mesh.
    Cluster { bsp: BspIndex, cluster: u16 },
    /// A placed instance of an instance definition (`instances[index]`).
    Instance { bsp: BspIndex, index: u16 },
    /// A drawable another layer added.
    Layer { layer: u16, pick: PickId },
}

/// Where a scene mesh came from: its BSP and its index in that BSP's
/// `LevelGeometry.meshes`, or for a layer's mesh (`layer` set) its index
/// among that layer's meshes (`bsp` 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshOrigin {
    pub bsp: BspIndex,
    pub mesh: u16,
    pub layer: Option<u16>,
}

/// The tag part and mesh-local box of one draw range.
#[derive(Debug, Clone, Copy)]
pub struct StructurePart {
    pub number: u16,
    pub bounds: Option<Aabb>,
}

/// Part metadata, by scene mesh and then draw part.
#[derive(Debug, Clone, Default)]
pub struct StructureParts(Vec<Box<[StructurePart]>>);

impl StructureParts {
    pub(super) fn new(meshes: Vec<Box<[StructurePart]>>) -> Self {
        Self(meshes)
    }
}

/// Backreferences used by picking, coloring, edits and per-part visibility.
#[derive(Debug, Clone, Default)]
pub struct SceneOrigins {
    pub instances: Vec<InstanceOrigin>,
    pub meshes: Vec<MeshOrigin>,
    pub materials: Vec<Option<(BspIndex, u16)>>,
    pub cluster_counts: Vec<(BspIndex, usize)>,
    pub layers: Vec<&'static str>,
    pub parts: Arc<StructureParts>,
}

impl SceneOrigins {
    pub fn part(&self, mesh: MeshId, part: usize) -> Option<&StructurePart> {
        self.parts.0.get(mesh.0 as usize)?.get(part)
    }

    /// The authored owner number used by the level's material function clock.
    pub fn animation_owner(&self, game: GameId, slot: u32, mesh: MeshId, part: u16) -> Option<u32> {
        match *self.instances.get(slot as usize)? {
            InstanceOrigin::Instance { index, .. } => Some(u32::from(index)),
            InstanceOrigin::Cluster { bsp, cluster } => match game {
                // Halo 3 0x1407F3C00; ODST passes only the cluster number.
                GameId::Halo3 => {
                    let number = self.part(mesh, usize::from(part)).map_or(part, |source| source.number);
                    Some(16 * (u32::from(bsp) + 16 * u32::from(cluster)) + 255 * u32::from(number))
                }
                GameId::Halo3Odst => Some(u32::from(cluster)),
                GameId::HaloCe | GameId::Halo2 | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp
                | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
            },
            InstanceOrigin::Layer { .. } => None,
        }
    }
}

#[derive(Default)]
pub struct StructureLayer {
    pub origins: SceneOrigins,
    pub clusters: Vec<StructureCluster>,
    pub cluster_parts: Option<ClusterParts>,
}

impl LayerOutput for StructureLayer {
    fn rebase(&mut self, _at: SceneBase) {
        // Structure is built before any other layer. Its slots are already final.
    }
}

#[derive(Debug, Clone)]
pub struct StructureCluster {
    pub cluster: ClusterReference,
    pub parts: Vec<u32>,
    pub instances: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LightKind {
    None,
    PerPixel,
    PerVertex,
    Probe,
}

impl LightKind {
    fn of(light: BakedLight<'_>) -> Self {
        match light {
            BakedLight::None => Self::None,
            BakedLight::PerPixel { .. } => Self::PerPixel,
            BakedLight::PerVertex { .. } => Self::PerVertex,
            BakedLight::Probe { .. } => Self::Probe,
        }
    }
}

pub struct StructureMaterialRequest<'a> {
    pub bsp: BspIndex,
    pub index: u16,
    pub shader: &'a TagReference,
    pub light: LightKind,
    pub instanced: bool,
    pub halo4_entry: Option<Halo4Entry>,
    pub halo3_stream: Option<VertexStream>,
    pub(super) halo3_prt: PrtKind,
}

pub struct StructurePiece<'a> {
    pub bsp: BspIndex,
    pub model: &'a StructureBspModel,
    pub geometry: &'a GeometryPiece,
    pub cluster: Option<u16>,
    pub instance: Option<u16>,
    pub mesh: u16,
    pub light: BakedLight<'a>,
    pub lightmap: Option<&'a LightmapBsp>,
    pub halo4_entry: Option<Halo4Entry>,
    light_kind: LightKind,
    pub(super) halo3_light: Option<&'a (VertexStream, VertexRange)>,
    pub(super) halo3_prt: PrtKind,
}

pub trait StructureRules: Sync {
    fn request(&self, request: &StructureMaterialRequest<'_>) -> Option<SurfaceKey>;
    fn material(&self, cx: &MaterialBuild<'_>, key: &SurfaceKey, inputs: SurfaceInputs) -> Option<MaterialEntry>;
    fn streams(&self, piece: &StructurePiece<'_>) -> Vec<StreamDesc>;
    fn lighting(&self, piece: &StructurePiece<'_>) -> InstanceLighting;
    fn part_kind(&self, piece: &StructurePiece<'_>, material: &MaterialEntry) -> PartKind;
}

pub struct StructureDresser<R: StructureRules> {
    pub rules: R,
}

#[derive(Clone, Copy)]
enum Owner {
    Cluster(u16),
    Instance(u16),
}

impl Owner {
    fn cluster(self) -> Option<u16> {
        match self { Self::Cluster(cluster) => Some(cluster), Self::Instance(_) => None }
    }

    fn instance(self) -> Option<u16> {
        match self { Self::Cluster(_) => None, Self::Instance(instance) => Some(instance) }
    }
}

struct Placement<'a> {
    bsp: &'a LoadedBsp,
    owner: Owner,
    mesh: u16,
    geometry: &'a GeometryMesh,
    attachment: Option<u16>,
    transform: [f32; 12],
    cubemap: Option<u16>,
    fade: FadeRange,
    sky: bool,
    probe: Option<u32>,
    reach_lighting: Option<&'a ReachBspLighting>,
}

impl Placement<'_> {
    fn instance(&self, mesh: MeshId, lighting: InstanceLighting, pick: PickId) -> Instance {
        let (mut tags, layer) = match self.owner {
            Owner::Cluster(_) => (DrawableTags::STRUCTURE, Layer::Structure),
            Owner::Instance(_) => (DrawableTags::INSTANCE, Layer::Instances),
        };
        if self.sky {
            tags = tags.union(DrawableTags::SKY);
        }
        let lighting = match (lighting, self.probe) {
            (InstanceLighting::Probe(_), Some(probe)) => InstanceLighting::Probe(probe),
            (other, _) => other,
        };
        Instance {
            mesh, transform: self.transform, lighting, cubemap: self.cubemap, fade: self.fade,
            cluster: self.attachment.map(|cluster| (self.bsp.index, cluster)),
            tags, pick, object: None, parts: PartChoice::All,
            layer: if self.sky { Layer::Sky } else { layer },
        }
    }

    fn origin(&self) -> InstanceOrigin {
        let bsp = self.bsp.index;
        match self.owner {
            Owner::Cluster(cluster) => InstanceOrigin::Cluster { bsp, cluster },
            Owner::Instance(index) => InstanceOrigin::Instance { bsp, index },
        }
    }
}

struct PlannedPart {
    part: usize,
    request: usize,
}

struct PlannedPiece<'a> {
    ordinal: usize,
    piece: StructurePiece<'a>,
    parts: Vec<PlannedPart>,
}

#[derive(PartialEq, Eq, Hash)]
struct DressedMeshKey {
    bsp: BspIndex,
    mesh: u16,
    piece: usize,
    instanced: bool,
    light: LightKind,
    sources: Vec<(usize, usize)>,
    streams: Vec<DressedStreamKey>,
    halo2_section: Option<u16>,
}

type DressedStreamKey = (Option<VertexStream>, Option<(BufferId, u32, u32)>);

impl<R: StructureRules> StructureDresser<R> {
    pub fn dress(&mut self, cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<StructureLayer, LoadError> {
        let Some(level) = cx.level else { return Ok(StructureLayer::default()) };
        let game = level.scenario.game;
        let materials = cx.materials()?;
        let cubes = crate::cubemaps::cubemap::LevelCubes::build(materials, level);
        let mut library = SurfaceLibrary::default();
        let mut by_request = Vec::new();
        let mut by_key = HashMap::new();
        let mut shaders = HashMap::new();
        let mut inputs = HashMap::new();
        let mut placements = Vec::new();
        let mut layer = StructureLayer::default();
        let mut by_cluster = HashMap::new();
        let mut probe_base = 0u32;
        for bsp in &level.bsps {
            cx.cancel.check()?;
            inputs.insert(bsp.index, surface_inputs(materials, level, bsp, &cubes));
            layer.origins.cluster_counts.push((bsp.index, bsp.structure.clusters.len()));
            collect_placements(level, bsp, &cubes, probe_base, &mut layer, &mut by_cluster, &mut placements);
            probe_base += bsp.lightmap.as_ref().map_or(0, |lm| lm.probes.len().max(lm.stored_probes.len()) as u32);
        }

        // Requests are ordered by BSP and mesh, independently of placement
        // order. Scene instances still follow the clusters and then instances.
        let mut order: Vec<_> = (0..placements.len()).collect();
        order.sort_by_key(|&index| (placements[index].bsp.index, placements[index].mesh));
        let packed = halo3_lighting_streams(game, &placements);
        let mut planned: Vec<_> = (0..placements.len()).map(|_| Vec::new()).collect();
        for index in order {
            cx.cancel.check()?;
            let placement = &placements[index];
            let mut request = |request: StructureMaterialRequest<'_>| {
                let mut key = self.rules.request(&request)?;
                if key.shader.is_none() && !request.shader.is_none() {
                    key.shader = Some(shaders.entry((request.bsp, request.index))
                        .or_insert_with(|| cx.tags.noted(cx.tags.key(request.shader))).clone()?);
                }
                let id = library.request(key.clone());
                if id == by_request.len() {
                    by_request.push((request.bsp, request.index));
                    by_key.insert(key, request.bsp);
                }
                Some(id)
            };
            planned[index] = plan_pieces(placement, &packed, &mut request);
        }

        let ids = library.build(cx, sink, |key| {
            let inputs = by_key.get(key).and_then(|bsp| inputs.get(bsp)).cloned().unwrap_or_default();
            guarded_material(materials.tags, key.shader.as_ref(), || {
                if game == GameId::Halo2 {
                    H2StructureRules.materials(materials, key, &inputs)
                } else {
                    self.rules.material(materials, key, inputs).into_iter().collect()
                }
            })
        })?;
        layer.origins.materials.resize(sink.scene.materials.len(), None);
        for (request, ids) in by_request.into_iter().zip(&ids) {
            for id in ids.iter() {
                layer.origins.materials[(id.0 - sink.base.material) as usize] = Some(request);
            }
        }

        let mut shared = HashMap::new();
        let mut part_rows = vec![Box::<[StructurePart]>::default(); sink.scene.meshes.len()];
        let mut bounds_by_piece = HashMap::new();
        let mut instance_rows = HashMap::<_, Vec<u32>>::new();
        for (placement, planned) in placements.iter().zip(planned) {
            cx.cancel.check()?;
            let pick = PickId::instance(sink.base.instance + sink.scene.instances.len() as u32);
            for plan in planned {
                let streams = self.rules.streams(&plan.piece);
                let key = mesh_key(placement, &plan, &streams);
                let cached = shared.entry(key).or_insert_with(|| {
                    let (parts, rows) = dressed_parts(&self.rules, placement, &plan, &ids, sink, &mut bounds_by_piece);
                    if parts.is_empty() {
                        return None;
                    }
                    let bounds = rows.iter().filter_map(|part| part.bounds).fold(Aabb::EMPTY, Aabb::union);
                    let bounds = if bounds.is_empty() || rows.iter().any(|part| part.bounds.is_none()) {
                        let [min, max] = placement.geometry.bounds;
                        Aabb { min, max }
                    } else {
                        bounds
                    };
                    let desc = MeshDesc::of_piece(plan.piece.geometry, bounds, parts).with_streams(streams);
                    let mesh = sink.mesh(desc);
                    layer.origins.meshes.push(MeshOrigin { bsp: placement.bsp.index, mesh: placement.mesh, layer: None });
                    part_rows.push(rows.into_boxed_slice());
                    Some((mesh, bounds))
                });
                let Some((mesh, bounds)) = *cached else { continue };
                let instance = placement.instance(mesh, self.rules.lighting(&plan.piece), pick);
                sink.scene.bounds = sink.scene.bounds.union(bounds.transformed(&instance.transform));
                let slot = sink.instance(instance);
                layer.origins.instances.push(placement.origin());
                match placement.owner {
                    Owner::Cluster(cluster) => {
                        let at = ClusterReference { bsp: placement.bsp.index, cluster };
                        layer.clusters[by_cluster[&at]].parts.push(slot);
                    }
                    Owner::Instance(index) => instance_rows.entry((placement.bsp.index, index)).or_default().push(slot),
                }
            }
        }
        for cluster in &mut layer.clusters {
            let Some(bsp) = level.bsp(cluster.cluster.bsp) else { continue };
            let info = &bsp.structure.clusters[usize::from(cluster.cluster.cluster)];
            for instance in info.instance_buckets.iter().flat_map(|bucket| &bucket.instances) {
                if let Some(rows) = instance_rows.get(&(bsp.index, *instance)) {
                    cluster.instances.extend(rows);
                }
            }
            cluster.instances.sort_unstable();
            cluster.instances.dedup();
        }
        layer.origins.parts = Arc::new(StructureParts::new(part_rows));
        layer.cluster_parts = ClusterParts::build(cx, &layer.clusters, |slot| {
            sink.scene.instances.get((slot - sink.base.instance) as usize)
                .and_then(|row| layer.origins.parts.0.get((row.mesh.0 - sink.base.mesh) as usize))
                .map_or_else(Box::default, |parts| parts.iter().map(|part| part.number).collect())
        });
        Ok(layer)
    }
}

fn collect_placements<'a>(
    level: &'a LoadedLevel,
    bsp: &'a LoadedBsp,
    cubes: &crate::cubemaps::cubemap::LevelCubes,
    probe_base: u32,
    layer: &mut StructureLayer,
    by_cluster: &mut HashMap<ClusterReference, usize>,
    placements: &mut Vec<Placement<'a>>,
) {
    let game = level.scenario.game;
    let structure = &bsp.structure;
    let index = bsp.index;
    let assembled = level.assembly.bsp(index);
    let reach = level.assembly.reach().and_then(|reach| reach.bsp(index));
    let reach_lighting = reach.map(|bsp| bsp.lighting.as_ref());
    let halo4 = level.assembly.halo4().and_then(|halo4| halo4.bsp(index));
    let find_mesh = |mesh: u16| bsp.geometry.mesh(usize::from(mesh));
    let mut first_bucket = vec![None; structure.instances.len()];
    for (cluster, info) in (0u16..=u16::MAX).zip(&structure.clusters) {
        let at = ClusterReference { bsp: index, cluster };
        by_cluster.insert(at, layer.clusters.len());
        layer.clusters.push(StructureCluster { cluster: at, parts: Vec::new(), instances: Vec::new() });
        for id in info.instance_buckets.iter().flat_map(|bucket| &bucket.instances) {
            if let Some(first) = first_bucket.get_mut(usize::from(*id)) {
                first.get_or_insert(cluster);
            }
        }
        let Some((mesh, geometry)) = info.mesh.and_then(|mesh| Some((mesh, find_mesh(mesh)?))) else { continue };
        let cubemap = match game {
            GameId::Halo3 | GameId::Halo3Odst => structure_part_cubemap(assembled.and_then(|bsp| bsp.cubemaps.as_ref()), info, cluster),
            GameId::HaloReach => reach.and_then(|bsp| bsp.cubemaps.cluster_image(usize::from(cluster))),
            GameId::Halo4 | GameId::Halo2Amp => halo4.and_then(|bsp| bsp.cubemaps.cluster_image(usize::from(cluster))),
            GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        };
        placements.push(Placement {
            bsp, mesh, geometry, owner: Owner::Cluster(cluster), attachment: Some(cluster), transform: IDENTITY_TRANSFORM,
            sky: info.flags.is_the_sky, cubemap: cubes.material_number(index, cubemap), fade: FadeRange::default(), probe: None, reach_lighting,
        });
    }
    for (id, info) in (0u16..=u16::MAX).zip(&structure.instances) {
        if CollectorRules::hides(&info.flags) {
            continue;
        }
        let definition = info.definition.and_then(|definition| structure.definitions.get(usize::from(definition)));
        let Some((mesh, geometry)) = definition.and_then(|definition| definition.mesh).or(info.mesh)
            .and_then(|mesh| Some((mesh, find_mesh(mesh)?))) else { continue };
        let at = usize::from(id);
        let cubemap = match game {
            GameId::Halo3 | GameId::Halo3Odst => Some(instance_cubemap(info)),
            GameId::HaloReach => reach.and_then(|bsp| bsp.instance_cubemaps.get(at)?.as_ref()).map(|sample| sample.bitmap_index),
            // Its stored `cubemap 0 bitmap index`, as stored: H2AMP Sapien
            // 0x140C3AA40 reads the instance's +0x8A for the draw's image
            // (0x140C22810 -> 0x140C9A500), which `MaterialSubmitDynamicCubemap`
            // (0x140C259C0) binds; NONE leaves the material's binding.
            GameId::Halo4 | GameId::Halo2Amp => info.cubemap_index.and_then(|index| u16::try_from(index).ok()),
            GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        };
        let attachment = first_bucket[at].or_else(|| {
            level.collision.cluster_at(BspMask::single(index), info.world_sphere_center)
                .filter(|cluster| cluster.bsp == index).map(|cluster| cluster.cluster)
        });
        let probe = if matches!(game, GameId::Halo3 | GameId::Halo3Odst) {
            bsp.lightmap.as_ref().and_then(|lightmap| lightmap.instances.get(at)?.probe_block)
                .map(|probe| probe_base + u32::from(probe))
        } else {
            None
        };
        placements.push(Placement {
            bsp, mesh, geometry, owner: Owner::Instance(id), attachment, transform: transform_of(&info.transform),
            cubemap: cubes.material_number(index, cubemap), fade: fade_of(level, bsp, at, info), sky: false, probe, reach_lighting,
        });
    }
}

fn fade_of(level: &LoadedLevel, bsp: &LoadedBsp, at: usize, info: &InstanceInfo) -> FadeRange {
    let built = bsp.imposters.as_ref().map(|imposters| &imposters.build);
    let distance = built.and_then(|built| *built.transition_distances.get(at)?);
    let keeps_instance = built.and_then(|built| *built.policies.get(at)?).map_or_else(
        || matches!(info.imposter_policy, ImposterPolicy::Never) || info.imposter_policy == ImposterPolicy::Other(POLICY_NEVER_OR_RAINBOW as u8),
        |policy| policy == POLICY_NEVER_OR_RAINBOW,
    );
    let lod = structure_lod_modifier(level);
    match level.scenario.game {
        GameId::Halo3 | GameId::Halo3Odst => {
            let default = level.scenario.bsps.get(usize::from(bsp.index)).and_then(|info| info.default_instance_fade);
            FadeRange::halo3_instance(info.fade_pixels, default.unwrap_or_default())
        }
        GameId::HaloReach => {
            let distance = distance.unwrap_or(info.imposter_transition_distance);
            if distance > 0.0 { FadeRange::transition_lod(distance, lod) } else { FadeRange::default() }
        }
        GameId::Halo4 | GameId::Halo2Amp => {
            let distance = distance.unwrap_or(info.imposter_transition_distance);
            if bsp.structure.instance_imposters.is_some() && !keeps_instance && distance > 0.0 {
                FadeRange::transition_lod(distance, lod)
            } else {
                FadeRange::default()
            }
        }
        GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => FadeRange::default(),
    }
}

/// The same throttle for a structure piece and its imposter.
pub fn structure_lod_modifier(level: &LoadedLevel) -> f32 {
    // Reach Sapien 0x140B3E980 tests 0x1403EE580 (always false), skipping
    // the retail video setting multiplier in 0x1407332A0.
    level.throttles.set.instance_lod_scale.unwrap_or(1.0)
}

type Halo3Streams = HashMap<(BspIndex, u32, u32), (VertexStream, VertexRange)>;

fn baked_light<'a>(placement: &Placement<'a>) -> BakedLight<'a> {
    let lightmap = placement.bsp.lightmap.as_deref();
    match placement.owner {
        Owner::Cluster(cluster) => cluster_light(lightmap, cluster),
        Owner::Instance(instance) => structure_instance_light(&placement.bsp.structure, lightmap, u32::from(instance)),
    }
}

fn halo3_lighting_streams(game: GameId, placements: &[Placement<'_>]) -> Halo3Streams {
    let mut packed = HashMap::new();
    if !matches!(game, GameId::Halo3 | GameId::Halo3Odst) {
        return packed;
    }
    for placement in placements {
        let BakedLight::PerVertex { block, .. } = baked_light(placement) else { continue };
        let Some(data) = placement.bsp.lightmap.as_ref().and_then(|lightmap| lightmap.per_vertex.get(block as usize)) else { continue };
        for piece in &placement.geometry.pieces {
            packed.entry((placement.bsp.index, block, piece.vertex_count))
                .or_insert_with(|| halo3_vertex_light(data, piece.vertex_count));
        }
    }
    packed
}

fn plan_pieces<'a>(
    placement: &Placement<'a>,
    packed: &'a Halo3Streams,
    request: &mut impl FnMut(StructureMaterialRequest<'_>) -> Option<usize>,
) -> Vec<PlannedPiece<'a>> {
    let bsp = placement.bsp;
    let game = bsp.structure.game;
    let lightmap = bsp.lightmap.as_deref();
    let baked = baked_light(placement);
    let halo4 = matches!(game, GameId::Halo4 | GameId::Halo2Amp);
    let h4 = if halo4 {
        placement.owner.instance().map(|instance| {
            let index = usize::from(instance);
            let record = blam_sim::scenario::scenario_lightmap_halo4::halo4_instance_lighting(&bsp.structure, lightmap, index);
            (index, record)
        })
    } else {
        None
    };
    let halo3_prt = if matches!(game, GameId::Halo3 | GameId::Halo3Odst)
        && placement.owner.instance().is_some_and(|instance| instance_lighting(&bsp.structure, lightmap, usize::from(instance)) == LightmapRecordKind::Prt)
    {
        PrtKind::of(game, placement.geometry)
    } else {
        PrtKind::None
    };
    let empty = TagReference::default();
    let mut out: Vec<PlannedPiece<'a>> = Vec::new();
    for (ordinal, geometry) in placement.geometry.pieces.iter().enumerate() {
        let first = out.len();
        let halo3_light = match baked {
            BakedLight::PerVertex { block, .. } => packed.get(&(bsp.index, block, geometry.vertex_count)),
            BakedLight::None | BakedLight::PerPixel { .. } | BakedLight::Probe { .. } => None,
        };
        let reach_instance = match placement.owner {
            Owner::Instance(instance) if game == GameId::HaloReach => {
                let coordinates = lightmap.map_or(&[][..], |lightmap| lightmap.per_instance_uvs.as_slice());
                placement.reach_lighting.map(|lighting| reach_instance_light(lighting, coordinates, instance, geometry.vertex_count))
            }
            _ => None,
        };
        for (at, part) in geometry.parts.iter().enumerate() {
            if !renderable(game, part) || part.index_start.checked_add(part.index_count).is_none_or(|end| end > geometry.indices.count) {
                continue;
            }
            let shader = bsp.structure.materials.get(usize::from(part.material_index));
            let mut light = match (game, placement.owner) {
                (GameId::HaloReach, Owner::Cluster(cluster)) => placement.reach_lighting
                    .map_or(BakedLight::None, |lighting| reach_cluster_light(lighting, cluster, part, shader, baked)),
                (GameId::HaloReach, Owner::Instance(_)) => reach_instance.unwrap_or(BakedLight::None),
                (_, Owner::Cluster(cluster)) => cluster_part_light(placement, cluster, part, shader, baked),
                (_, Owner::Instance(_)) => baked,
            };
            let mut halo4_entry = None;
            if let Some((index, record)) = h4 {
                light = halo4_light(record, light, lightmap, index);
                halo4_entry = Some(record.entry);
            }
            if matches!(game, GameId::Halo3 | GameId::Halo3Odst) {
                light = match light {
                    BakedLight::PerVertex { .. } if halo3_light.is_none() => BakedLight::None,
                    BakedLight::PerPixel { uvs: Some(uvs), .. } if uvs.len / 8 != geometry.vertex_count => BakedLight::None,
                    _ => light,
                };
            }
            let instanced = placement.owner.instance().is_some();
            let kind = LightKind::of(light);
            let Some(request) = request(StructureMaterialRequest {
                bsp: bsp.index, index: part.material_index, shader: shader.unwrap_or(&empty), light: kind, instanced, halo4_entry,
                halo3_stream: halo3_light.filter(|_| kind == LightKind::PerVertex).map(|(stream, _)| *stream),
                halo3_prt,
            }) else { continue };
            let part = PlannedPart { part: at, request };
            if let Some(group) = out[first..].iter_mut()
                .find(|group| group.piece.light_kind == kind && group.piece.halo4_entry == halo4_entry)
            {
                group.parts.push(part);
            } else {
                let piece = StructurePiece {
                    bsp: bsp.index, model: &bsp.structure, geometry, cluster: placement.owner.cluster(),
                    instance: placement.owner.instance(), mesh: placement.mesh, light, lightmap, halo4_entry,
                    light_kind: kind, halo3_light, halo3_prt,
                };
                out.push(PlannedPiece { ordinal, piece, parts: vec![part] });
            }
        }
    }
    out
}

fn renderable(game: GameId, part: &RenderMeshPart) -> bool {
    part.index_count != 0 && !part.part_type.is_for_lightmapper(game) && match game {
        GameId::Halo2 => part.part_type != GeometryPartType::OpaqueNotDrawn,
        // c_structure_renderer::render_cluster_mesh_part leaves these for water.
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => !part.flags.is_water_surface,
        GameId::HaloCe | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => true,
    }
}

fn cluster_part_light<'a>(
    placement: &Placement<'a>, cluster: u16, part: &RenderMeshPart, shader: Option<&TagReference>, baked: BakedLight<'a>,
) -> BakedLight<'a> {
    let lightmap = placement.bsp.lightmap.as_deref();
    match cluster_part_lighting(placement.bsp.structure.game, lightmap, usize::from(cluster), part, shader) {
        LightmapRecordKind::None | LightmapRecordKind::DefaultSky => BakedLight::None,
        LightmapRecordKind::PerPixel => match baked {
            BakedLight::PerPixel { .. } => baked,
            _ => BakedLight::PerPixel { page: 0, uvs: None },
        },
        LightmapRecordKind::PerVertex => match baked {
            BakedLight::PerVertex { .. } => baked,
            _ if matches!(placement.bsp.structure.game, GameId::Halo4 | GameId::Halo2Amp) => {
                let offset = placement.bsp.geometry.vertex_light_offsets.get(usize::from(placement.mesh)).copied().flatten().unwrap_or(0);
                BakedLight::PerVertex { block: 0, offset }
            }
            _ => lightmap.and_then(|lightmap| lightmap.clusters.get(usize::from(cluster)))
                .and_then(|row| Some(BakedLight::PerVertex { block: u32::from(row.pervertex_block?), offset: row.pervertex_offset as u32 }))
                .unwrap_or(BakedLight::None),
        },
        LightmapRecordKind::Probe | LightmapRecordKind::Prt => baked,
    }
}

fn halo4_light<'a>(
    record: blam_sim::scenario::scenario_lightmap_halo4::Halo4InstanceLighting,
    baked: BakedLight<'a>,
    lightmap: Option<&'a LightmapBsp>,
    index: usize,
) -> BakedLight<'a> {
    match record.entry {
        Halo4Entry::VertexColorLighting | Halo4Entry::StaticProbe => match baked {
            BakedLight::Probe { .. } => baked,
            _ => BakedLight::None,
        },
        Halo4Entry::StaticPerVertex | Halo4Entry::StaticPerVertexAo => BakedLight::PerVertex {
            block: u32::from(record.pervertex_block.unwrap_or(0)), offset: record.pervertex_offset.max(0) as u32,
        },
        Halo4Entry::StaticPerPixel | Halo4Entry::StaticPerPixelHybridRefinement | Halo4Entry::StaticPerPixelAnalytic
        | Halo4Entry::StaticPerPixelAnalyticHybridRefinement | Halo4Entry::StaticPerPixelFloatingShadow
        | Halo4Entry::StaticPerPixelFloatingShadowSimple | Halo4Entry::StaticPerPixelSimple | Halo4Entry::StaticPerPixelAo => {
            let Some(map) = lightmap else { return baked };
            let Some(row) = map.instances.get(index) else { return baked };
            // AO keeps its probe but still reads a page for the occlusion.
            BakedLight::PerPixel { page: row.lightprobe_texture_array_index as u16, uvs: uvs_of(map, index) }
        }
    }
}

fn mesh_key(placement: &Placement<'_>, plan: &PlannedPiece<'_>, streams: &[StreamDesc]) -> DressedMeshKey {
    let piece = &plan.piece;
    DressedMeshKey {
        bsp: piece.bsp,
        mesh: piece.mesh,
        piece: plan.ordinal,
        instanced: piece.instance.is_some(),
        light: piece.light_kind,
        sources: plan.parts.iter().map(|part| (part.part, part.request)).collect(),
        streams: streams.iter().map(|stream| {
            (stream.kind, stream.data.as_ref().map(|range| (range.buffer.id(), range.offset, range.len)))
        }).collect(),
        halo2_section: (piece.model.game == GameId::Halo2).then(|| match placement.owner {
            Owner::Cluster(cluster) => cluster,
            Owner::Instance(instance) => piece.model.instances[usize::from(instance)].definition.unwrap_or(instance),
        }),
    }
}

type PartBounds = HashMap<(BspIndex, u16, usize, usize), Option<Aabb>>;

fn dressed_parts(
    rules: &impl StructureRules,
    placement: &Placement<'_>,
    plan: &PlannedPiece<'_>,
    ids: &[Arc<[MaterialId]>],
    sink: &SceneSink,
    boxes: &mut PartBounds,
) -> (Vec<MeshPart>, Vec<StructurePart>) {
    let piece = plan.piece.geometry;
    let mut parts = Vec::new();
    let mut rows = Vec::new();
    for requested in &plan.parts {
        let part = &piece.parts[requested.part];
        let Some(&number) = piece.part_numbers.get(requested.part) else { continue };
        for &material in ids[requested.request].iter() {
            let bounds = *boxes.entry((placement.bsp.index, placement.mesh, plan.ordinal, requested.part))
                .or_insert_with(|| {
                    let shader = placement.bsp.structure.materials.get(usize::from(part.material_index));
                    // Static vertices do not bound foliage once the vertex
                    // shader has moved it with the wind.
                    if shader.is_some_and(|shader| shader.group == Some(u32::from_be_bytes(*b"rmfl"))) {
                        None
                    } else {
                        part_bounds(piece, part)
                    }
                });
            let entry = &sink.scene.materials[(material.0 - sink.base.material) as usize];
            parts.push(MeshPart {
                kind: rules.part_kind(&plan.piece, entry),
                sort: sort_of(&plan.piece, part, requested.part),
                ..MeshPart::new(part.index_start, part.index_count, material)
            });
            rows.push(StructurePart { number, bounds });
        }
    }
    (parts, rows)
}

fn part_bounds(piece: &GeometryPiece, part: &RenderMeshPart) -> Option<Aabb> {
    let end = part.index_start.checked_add(part.index_count).filter(|&end| end <= piece.indices.count)?;
    let mesh = piece.view();
    let mut bounds = Aabb::EMPTY;
    for at in part.index_start..end {
        let vertex = piece.indices.get(at).filter(|&vertex| vertex < piece.vertex_count)?;
        let position = mesh.position(vertex);
        if !position.iter().all(|position| position.is_finite()) {
            return None;
        }
        bounds = bounds.with_point(position);
    }
    (!bounds.is_empty()).then_some(bounds)
}

fn sort_of(piece: &StructurePiece<'_>, part: &RenderMeshPart, index: usize) -> Option<SortPoint> {
    if piece.model.game == GameId::Halo2 {
        return Some(halo2_sort_point(piece, index, part));
    }
    part.sort_position.map(|sort| SortPoint {
        position: sort.position.to_array(),
        farther: 0.0,
        plane: matches!(piece.model.game, GameId::Halo3 | GameId::Halo3Odst).then_some(SortPlane {
            plane: [sort.plane.i, sort.plane.j, sort.plane.k, sort.plane.d], radius: sort.radius,
        }),
    })
}

fn surface_inputs(
    cx: &MaterialBuild<'_>, level: &LoadedLevel, bsp: &LoadedBsp, cubes: &crate::cubemaps::cubemap::LevelCubes,
) -> SurfaceInputs {
    use EngineConstant as C;
    use ExternTexture as T;

    let mut inputs = SurfaceInputs::default();
    let mut pictures = cubes.pictures(bsp.index);
    let lightmap = bsp.lightmap.as_deref();
    let mut picture = |tag: &TagReference, role, kind, sampler| {
        if !tag.is_none()
            && let Some(key) = cx.tags.noted(cx.tags.key(tag))
            && let Some(texture) = cx.textures.get(cx.tags, &BitmapUse::Tag(key), 0, kind, sampler)
        {
            pictures.push((role, texture));
        }
    };
    let mut constants = Vec::new();
    let mut constant = |constant, row| constants.push((constant, Box::<[[f32; 4]]>::from([row])));
    let clamp = SamplerState::LINEAR_CLAMP;
    let gen3 = match cx.game {
        GameId::Halo3 | GameId::Halo3Odst => {
            if let Some(LightmapKind::Halo3Sh { lightprobe, intensity, compression }) = lightmap.map(|lightmap| &lightmap.kind) {
                picture(lightprobe, T::LightmapDirection, TextureKind::D2Array, clamp);
                picture(intensity, T::LightmapDominant, TextureKind::D2Array, SamplerState::wrap());
                let [a, b, c] = blam_sim::render::lighting_interface::compress_constants(compression);
                constant(C::LightmapCompressConstant0, a);
                constant(C::LightmapCompressConstant1, b);
                constant(C::LightmapCompressConstant2, c);
            }
            Some(if cx.game == GameId::Halo3Odst { &Gen3Rules::ODST } else { &Gen3Rules::HALO3 })
        }
        GameId::HaloReach => {
            if let Some(assembly) = level.assembly.reach().and_then(|reach| reach.bsp(bsp.index)) {
                if let Some((direction, intensity, scale)) = &assembly.lighting.per_pixel {
                    picture(direction, T::LightmapDirection, TextureKind::D2, clamp);
                    picture(intensity, T::LightmapIntensity, TextureKind::D2Array, clamp);
                    constant(C::LightmapCompressConstant0, [*scale, 0.0, 0.0, 0.0]);
                }
                if let Some(light) = &assembly.lighting.per_vertex {
                    inputs.storage.push(("per_vertex_lightprobe_buffer", StorageData::new(Arc::from(light.data.bytes()))));
                }
            }
            Some(&Gen3Rules::REACH)
        }
        GameId::Halo4 | GameId::Halo2Amp => {
            if let Some(assembly) = level.assembly.halo4().and_then(|halo4| halo4.bsp(bsp.index)) {
                inputs = super::render_structure_halo4::surface_inputs(cx, &assembly.lighting);
            }
            Some(if cx.game == GameId::Halo2Amp { &Gen3Rules::H2A } else { &Gen3Rules::HALO4 })
        }
        GameId::Halo2 => {
            inputs.lightmap = lightmap.and_then(|lightmap| halo2_lightmap_pages(cx, lightmap));
            None
        }
        GameId::HaloCe | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
    };
    inputs.constants.extend(constants);
    if let Some(rules) = gen3 {
        inputs.constants.push((C::DynamicEnvironmentBlend, cubes.blends(bsp.index, rules)));
        if let Some(page) = inputs.lightmap.as_mut().and_then(Arc::get_mut).and_then(|lightmap| lightmap.pages.first_mut()) {
            page.append(&mut pictures);
        } else if !pictures.is_empty() {
            inputs.lightmap = Some(Arc::new(LightmapPages { pages: vec![pictures] }));
        }
    }
    inputs
}

/// Bind the per-piece lighting across the finished scene, whose slots already
/// cover all of its layers, including sky objects and their attachments.
pub fn structure_piece_lights(cx: &LoadCx<'_>, scene: &Scene, origins: &SceneOrigins) -> PieceLights {
    let Some(level) = cx.level.filter(|_| cx.options.game_shaders) else { return PieceLights::default() };
    let (rows, bsps, skies) = match level.scenario.game {
        GameId::Halo3 | GameId::Halo3Odst => {
            let mut rows = super::render_structure_halo3::halo3_piece_lights(level, scene, origins);
            for (slot, sky) in sky_slots(cx, level, scene) {
                if let Some(sky) = level.assembly.skies.get(usize::from(sky)) {
                    rows.push((slot, PieceLight::Halo3(sky.default_lighting())));
                }
            }
            (rows, Vec::new(), SkyFollow::new())
        }
        GameId::HaloReach => (super::render_structure_reach::reach_piece_lights(cx, scene, origins), Vec::new(), sky_follows(cx, level, scene)),
        GameId::Halo4 | GameId::Halo2Amp => {
            let Halo4LightingRows { rows, bsps } = halo4_piece_lights(cx, level, origins);
            (rows, bsps, sky_follows(cx, level, scene))
        }
        GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => return PieceLights::default(),
    };
    PieceLights::new(rows, bsps, skies)
}

fn sky_slots(cx: &LoadCx<'_>, level: &LoadedLevel, scene: &Scene) -> Vec<(u32, u16)> {
    let objects = cx.states.objects();
    let attached: HashMap<_, _> = blam_sim::scenario::scenario_sky::sky_children(level, objects).into_iter().collect();
    (0u32..).zip(&scene.instances).filter_map(|(slot, row)| {
        let object = row.object.filter(|_| row.tags.intersects(DrawableTags::SKY))?;
        let root = objects.get(objects.get(object)?.root)?;
        let index = match root.origin {
            ObjectOrigin::Sky { index } => u16::from(index),
            ObjectOrigin::Placed { .. } | ObjectOrigin::VariantChild { .. } | ObjectOrigin::Held { .. }
            | ObjectOrigin::Made | ObjectOrigin::Opened => *attached.get(&(object.at() as u32))?,
        };
        Some((slot, index))
    }).collect()
}

fn sky_follows(cx: &LoadCx<'_>, level: &LoadedLevel, scene: &Scene) -> SkyFollow {
    let objects = cx.states.objects();
    let entries: HashMap<_, _> = objects.iter().filter_map(|(object, row)| {
        let ObjectOrigin::Sky { index } = row.origin else { return None };
        let definition = objects.definition_of(object)?;
        let model = objects.model_of(object)?;
        let follow = blam_sim::render::render_sky_reach::sky_follow(cx.tags, &definition.tag.path, model)?;
        Some((u16::from(index), follow))
    }).collect();
    sky_slots(cx, level, scene).into_iter().filter_map(|(slot, sky)| Some((slot, *entries.get(&sky)?))).collect()
}

#[derive(Default)]
struct Halo4LightingRows {
    rows: Vec<(u32, PieceLight)>,
    bsps: Vec<(BspIndex, Halo4BspLight)>,
}

fn halo4_piece_lights(cx: &LoadCx<'_>, level: &LoadedLevel, origins: &SceneOrigins) -> Halo4LightingRows {
    let Some(assembly) = level.assembly.halo4() else { return Halo4LightingRows::default() };
    let Ok(materials) = cx.materials() else { return Halo4LightingRows::default() };
    let mut shared = HashMap::new();
    let mut bsps = Vec::new();
    for bsp in &level.bsps {
        let Some(baked) = assembly.bsp(bsp.index).map(|bsp| &bsp.lighting) else { continue };
        let info = match &bsp.lighting_info {
            BspLightingInfo::Halo4(info) => Arc::clone(info),
            BspLightingInfo::None | BspLightingInfo::Reach(_) => Arc::default(),
        };
        let sun = baked.sun.map(|(direction, color)| (direction, color.map(|value| value * baked.scale_constants[0])));
        let gobos = info.definitions.iter().map(|definition| {
            let tag = definition.gobo.as_ref()?;
            let tag = cx.tags.noted(cx.tags.key(tag))?;
            let address = match definition.gobo_placement.tile {
                Halo4GoboTile::Clamp => wgpu::AddressMode::ClampToEdge,
                Halo4GoboTile::Repeat => wgpu::AddressMode::Repeat,
                Halo4GoboTile::Mirror => wgpu::AddressMode::MirrorRepeat,
            };
            let sampler = SamplerState { address: [address; 3], filter: Filter::Trilinear, anisotropy: 1, border: None, lod: [None; 2] };
            materials.textures.get(cx.tags, &BitmapUse::Tag(tag), 0, TextureKind::D2, sampler)
        }).collect();
        shared.insert(bsp.index, bsps.len());
        bsps.push((bsp.index, Halo4BspLight {
            sun,
            sharpening: baked.floating_shadow_sharpening, info, gobos,
        }));
    }
    let rows = (0u32..).zip(&origins.instances).filter_map(|(slot, origin)| {
        let InstanceOrigin::Instance { bsp, index } = *origin else { return None };
        let light = &assembly.bsp(bsp)?.lighting;
        let record = light.instances.get(usize::from(index))?;
        let shared = &bsps[*shared.get(&bsp)?].1;
        let floating_sun = record.analytical_light_index == SUN_ANALYTICAL_LIGHT;
        let lamp = (!floating_sun).then(|| analytic_light_info(record.analytical_light_index, Some(&shared.info), None)).flatten();
        Some((slot, PieceLight::Halo4(Halo4PieceLight { bsp, probe: record.probe, lamp, floating_sun })))
    }).collect();
    Halo4LightingRows { rows, bsps }
}

/// H2AMP Sapien's flying camera (0x1406A6940) starts at the origin without
/// a prior observer or saved map pose. Use that seed for spawnless maps when
/// it lies inside the active BSP. Vista bounds can be kilometers across.
pub fn level_camera(level: &LoadedLevel, bounds: &Aabb) -> FlyingCamera {
    if level.scenario.game == GameId::Halo2Amp && level.start.is_none() && level.cluster_at([0.0; 3]).is_some() {
        return FlyingCamera { speed: 4.0, ..FlyingCamera::default() };
    }
    starting_camera(level.start.as_ref(), bounds)
}

/// Use the first player start, or an overview when there is none.
pub fn starting_camera(start: Option<&PlayerStart>, bounds: &Aabb) -> FlyingCamera {
    let bounds = if bounds.is_empty() { Aabb { min: [-1.0; 3], max: [1.0; 3] } } else { *bounds };
    let overview = aim_at_bounds(&bounds);
    let Some(start) = start else { return overview };
    let [x, y, z] = start.position;
    FlyingCamera {
        position: point3d([x, y, z + 0.62]),
        yaw: start.yaw,
        pitch: 0.0,
        speed: overview.speed.min(4.0),
        ..overview
    }
}

/// A `real_matrix4x3` as a scene transform: each axis scaled, then moved.
pub fn transform_of(m: &RealMatrix4x3) -> [f32; 12] {
    let s = m.scale;
    [
        m.forward.i * s,
        m.forward.j * s,
        m.forward.k * s,
        m.left.i * s,
        m.left.j * s,
        m.left.k * s,
        m.up.i * s,
        m.up.j * s,
        m.up.k * s,
        m.position.x,
        m.position.y,
        m.position.z,
    ]
}

/// A camera above and off `bounds`, far enough that the sphere holding them
/// fits the vertical field of view, aimed at their centre (yaw and pitch
/// from its position to the centre), with a speed that crosses them in
/// about eight seconds.
pub fn aim_at_bounds(bounds: &Aabb) -> FlyingCamera {
    let centre = bounds.center();
    let radius = bounds.radius().max(1.0);
    // Use the narrowest default to frame the bounds, leaving the view to
    // select the game's own field of view.
    let fov_y = CameraRules::PLAIN.vertical_fov(CameraRules::PLAIN.field_of_view);
    let distance = radius / (fov_y * 0.5).sin();
    // From the south-west, a little above.
    let (yaw, pitch) = (std::f32::consts::FRAC_PI_4, -0.35_f32);
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let position = [centre[0] - cy * cp * distance, centre[1] - sy * cp * distance, centre[2] - sp * distance];
    let to = [centre[0] - position[0], centre[1] - position[1], centre[2] - position[2]];
    let length = (to[0] * to[0] + to[1] * to[1] + to[2] * to[2]).sqrt().max(f32::MIN_POSITIVE);
    FlyingCamera {
        position: point3d(position),
        yaw: to[1].atan2(to[0]),
        pitch: (to[2] / length).clamp(-1.0, 1.0).asin(),
        field_of_view: 0.0,
        speed: radius / 4.0,
    }
}

fn point3d([x, y, z]: [f32; 3]) -> RealPoint3d {
    RealPoint3d { x, y, z }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halo4_vertex_ao_uses_the_instance_texel_offset_without_uvs() {
        use blam_sim::scenario::scenario_lightmap_halo4::Halo4InstanceLighting;

        let record = Halo4InstanceLighting {
            entry: Halo4Entry::StaticPerVertexAo,
            analytical_light_index: -1,
            pervertex_offset: 1025,
            pervertex_block: Some(1),
            probe: None,
            has_uvs: false,
        };
        let baked = BakedLight::Probe { probe: 0 };
        assert!(matches!(halo4_light(record, baked, None, 0), BakedLight::PerVertex { block: 1, offset: 1025 }));
        let invalid = Halo4InstanceLighting { pervertex_offset: -1, ..record };
        assert!(matches!(halo4_light(invalid, baked, None, 0), BakedLight::PerVertex { block: 1, offset: 0 }));
    }

    #[test]
    fn clock_uses_authored_owners_and_tag_part_number_after_filtering() {
        let origins = SceneOrigins {
            instances: vec![InstanceOrigin::Cluster { bsp: 2, cluster: 17 }, InstanceOrigin::Instance { bsp: 2, index: 201 }],
            parts: Arc::new(StructureParts::new(vec![Box::new([StructurePart { number: 6, bounds: None }])])),
            ..SceneOrigins::default()
        };
        assert_eq!(origins.animation_owner(GameId::Halo3, 0, MeshId(0), 0), Some(16 * (2 + 16 * 17) + 255 * 6));
        assert_eq!(origins.animation_owner(GameId::Halo3Odst, 0, MeshId(0), 0), Some(17));
        for game in [GameId::Halo3, GameId::Halo3Odst] {
            assert_eq!(origins.animation_owner(game, 1, MeshId(0), 0), Some(201));
        }
    }

    #[test]
    fn starting_camera_uses_spawn_and_handles_empty_bounds() {
        let start = PlayerStart { position: [1.0, 2.0, 3.0], yaw: 0.75 };
        let camera = starting_camera(Some(&start), &Aabb::EMPTY);
        assert_eq!(camera.position.to_array(), [1.0, 2.0, 3.62]);
        assert_eq!((camera.yaw, camera.pitch), (0.75, 0.0));
        let overview = starting_camera(None, &Aabb::EMPTY);
        assert!(overview.position.to_array().iter().all(|value| value.is_finite()));
    }

    #[test]
    fn an_instance_matrix_scales_each_axis_then_moves() {
        use blam_tags::math::RealVector3d;
        use blam_tags::math::matrix_math::transform_point;
        let matrix = RealMatrix4x3 {
            scale: 2.0,
            forward: RealVector3d { i: 0.0, j: 1.0, k: 0.0 },
            left: RealVector3d { i: -1.0, j: 0.0, k: 0.0 },
            up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            position: point3d([10.0, 0.0, 3.0]),
        };
        let transform = transform_of(&matrix);
        assert_eq!(transform_point(&transform, [1.0, 0.0, 0.0]), [10.0, 2.0, 3.0]);
        assert_eq!(transform_point(&transform, [0.0, 1.0, 0.0]), [8.0, 0.0, 3.0]);
    }
}
