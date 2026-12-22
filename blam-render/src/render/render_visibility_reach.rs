//! Reach's instanced-geometry order: within a cluster, the static lighting
//! stage (`DrawOrder::ClusterTwoPass`) draws instances in the order MCC
//! Reach collects them (`s_visibility_structure_collector`, Sapien
//! `0x140A553A0`), through the BSP's instance-group MOPPs
//! (`blam_sim::structures::structure_instance_group_visibility_reach`).
//!
//! The order matters where alpha-tested cards overlap: a lit draw clips on
//! the albedo target's alpha, so the last lit draw at a pixel wins (FALLS-3,
//! forge_halo's pines, shots 442/443).
//!
//! Here the walk's region (clusters in walk order, each with its volumes)
//! is collected per BSP for the frame, and the visible set's instanced
//! geometry comes from the walk itself on supported BSPs. Keep the generic
//! cull for incomplete editor data, failed queries and All Clusters.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::structure_instance_group_visibility_reach::{
    COLLECTOR_PLANE_COUNT, CollectorView, GROUP_DECORATOR_TYPE, InstanceGroupCollector, InstanceGroupTree, instance_draws_single_pass, instance_group_trees_load,
};
use blam_sim::structures::structure_instance_imposters_reach::LevelInstanceImposters;
use blam_sim::structures::structure_runtime_decals::DecalMesh;
use blam_sim::tag_files::BackendTags;
use blam_sim::visibility::visibility_collection::VisibilityRegion;

use blam_sim::render::render_view::View;
use crate::render::render::frame_caches_off;
use crate::render::render_structure::InstanceOrigin;
use blam_sim::visibility::visibility_collection::instance_lod_scale;
use crate::render::render_instance::DrawableTags;
use crate::render::render_scene::Scene;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::FrameDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::StageView;

mod query_gpu;
pub(crate) mod occlusion;
pub(crate) const MAX_QUERIES: usize = 4093;

/// Per-view group replacements and mesh candidates (including fully faded
/// meshes). An absent BSP uses ordinary editor visibility.
#[derive(Debug, Clone, Default)]
pub(crate) struct CollectedImposters {
    groups: HashMap<u8, Vec<bool>>,
    members: HashMap<u8, Vec<bool>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ImposterHit {
    Group,
    Member,
    Culled,
}

impl CollectedImposters {
    /// None means no reliable query for this BSP.
    pub fn reached(&self, bsp: u8, group: u16, instance: u16) -> Option<ImposterHit> {
        let groups = self.groups.get(&bsp)?;
        if groups.get(usize::from(group)).copied().unwrap_or(false) {
            return Some(ImposterHit::Group);
        }
        let member = self.members.get(&bsp)?.get(usize::from(instance)).copied().unwrap_or(false);
        Some(if member { ImposterHit::Member } else { ImposterHit::Culled })
    }
}

#[test]
fn reach_group_imposters_distinguish_misses_from_unavailable_queries() {
    let set = CollectedImposters { groups: [(0, vec![true])].into(), members: [(0, vec![true])].into() };
    assert_eq!(set.reached(0, 0, 1), Some(ImposterHit::Group));
    assert_eq!(set.reached(0, 1, 0), Some(ImposterHit::Member));
    assert_eq!(set.reached(0, 1, 1), Some(ImposterHit::Culled));
    assert_eq!(set.reached(1, 0, 0), None);
}

/// A Reach level's instance-group trees and where their instances went in
/// the scene.
#[derive(Debug, Clone, Default)]
pub struct ReachInstanceOrder {
    trees: Vec<(BspIndex, InstanceGroupTree)>,
    /// (BSP, sbsp instance) → scene instance.
    scene_index: HashMap<(BspIndex, u16), u32>,
    /// The throttle's `structure instance lod modifier` after MCC's video
    /// setting (the imposters' `lod`).
    lod: f32,
    /// [`GROUP_DECORATOR_TYPE`] when the throttle sets `disable decorator
    /// type instances` (Sapien `0x140A564E0`), else 0.
    flag_mask: u16,
    /// Per scene instance that may draw single-pass: its world sphere
    /// (the tag's `world bounding sphere center` and `radius`) and its tag
    /// `single pass render distance`.
    single_pass: HashMap<u32, SinglePassRecord>,
    /// Part ordinals in the submitted mesh, after filtering water and lightmap-only parts.
    two_pass: HashMap<u32, std::sync::Arc<[usize]>>,
    /// The runtime decal layer occupies a contiguous range of scene IDs.
    /// Each entry identifies the placed mesh its projector actually hit.
    decal_base: u32,
    decal_receivers: Vec<Option<u32>>,
    /// `c_decal_system::submit` checks the system's cluster list, without
    /// clipping the projector against the cluster's portal volumes.
    pub(super) decal_clusters: HashMap<Cluster, Vec<u32>>,
    /// All mapped instances, including those without a single-pass material.
    spheres: HashMap<u32, (BspIndex, InstanceSphere)>,
    supported: std::collections::HashSet<BspIndex>,
    proxies: HashMap<u32, occlusion::Proxy>,
    replacements: HashMap<u32, u32>,
    collection: Arc<Mutex<Option<CachedCollection>>>,
}

type Cluster = (u8, u16);
type CachedCollection = (CollectionInput, Arc<Collection>);
type CollectedOrder = Vec<(Cluster, u32)>;
type SidePlanes = [[u32; 4]; COLLECTOR_PLANE_COUNT];

/// Only the inputs the MOPP collector reads. The portal walk still runs
/// every frame. Near/far and portal metadata do not enter this query
/// (MCC 0x18022638C uses four planes); preserve plane, volume and cluster
/// order and use bits so even signed zero is matched exactly.
#[derive(Debug, PartialEq, Eq)]
struct CollectionInput {
    camera: [u32; 3],
    distance_scale: u32,
    flag_mask: u16,
    clusters: Vec<(Cluster, Vec<SidePlanes>)>,
}

impl CollectionInput {
    fn new(region: &VisibilityRegion, view: CollectorView) -> Self {
        let clusters = region.clusters.iter().map(|reached| {
            let volumes = region.cluster_volumes(reached).iter().map(|volume| {
                std::array::from_fn(|i| {
                    let p = &volume.planes[i];
                    [p.i, p.j, p.k, p.d].map(f32::to_bits)
                })
            }).collect();
            ((reached.cluster.bsp, reached.cluster.cluster), volumes)
        }).collect();
        Self { camera: view.camera.map(f32::to_bits), distance_scale: view.distance_scale.to_bits(), flag_mask: view.flag_mask, clusters }
    }
}

#[derive(Debug, Default)]
struct Collection {
    order: CollectedOrder,
    valid: HashSet<BspIndex>,
    imposters: CollectedImposters,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct InstanceSphere {
    center: [f32; 3],
    radius: f32,
}

impl InstanceSphere {
    fn distance_squared(self, eye: [f32; 3]) -> f32 {
        let [x, y, z] = self.center;
        (y - eye[1]) * (y - eye[1]) + (x - eye[0]) * (x - eye[0]) + (z - eye[2]) * (z - eye[2])
    }

    /// reach_tag_test 0x1404726E0 sets visible-instance bit 0, consumed by
    /// 0x14080BF10. Without rolling pixel counts use 0x140869A90's no-query path.
    fn occluder(self, eye: [f32; 3], alpha: f32) -> bool {
        let distance = self.distance_squared(eye).sqrt();
        alpha >= 1.0 && self.radius > 0.4 && distance < 30.0 && self.radius / distance.max(0.0001) > 0.05
    }
}

#[test]
fn reach_prepass_requires_a_large_near_fully_visible_instance() {
    let passes = |radius, distance, alpha| InstanceSphere { center: [0.0; 3], radius }.occluder([0.0, distance, 0.0], alpha);
    assert!(passes(0.41, 0.0, 1.0));
    assert!(!passes(0.4, 0.0, 1.0));
    assert!(!passes(2.0, 30.0, 1.0));
    assert!(!passes(1.0, 20.0, 1.0));
    assert!(passes(1.0, 19.99, 1.0));
    assert!(!passes(1.0, 19.99, 0.999));
}

/// What [`instance_draws_single_pass`] reads of an instance.
#[derive(Debug, Clone, Copy, PartialEq)]
struct SinglePassRecord {
    sphere: InstanceSphere,
    tag_distance: f32,
}

impl ReachInstanceOrder {
    /// The level's trees, each group's `maximum imposter distance` taken
    /// from the imposter build where it ran (the build recomputes it, as
    /// the imposters' own test reads it).
    pub fn load(p: &BackendTags, level: &Level, origins: &[InstanceOrigin], imposters: &LevelInstanceImposters, lod: f32, disable_decorator_type: bool) -> Self {
        let mut trees = instance_group_trees_load(p, level);
        let mut supported = std::collections::HashSet::new();
        for (bsp, tree) in &mut trees {
            let Some(data) = level.bsps.iter().find(|b| b.index == *bsp) else { continue };
            for (cluster, mopp) in data.structure.clusters.iter().zip(&mut tree.cluster_mopp) {
                if cluster.mesh.is_none() {
                    *mopp = None;
                }
            }
            if tree.has_instance_groups && !tree.groups.is_empty()
                && tree.cluster_mopp.len() == data.structure.clusters.len()
                && tree.cluster_mopp.iter().any(Option::is_some)
                && tree.cluster_mopp.iter().enumerate().all(|(i, m)| m.is_none_or(|m| {
                    i < tree.cluster_groups.len() && tree.cluster_mopps.get(usize::from(m)).is_some_and(|code| !code.data.is_empty())
                }))
                && tree.group_mopps.len() >= tree.groups.len()
                && (!tree.has_imposters || imposters.bsp(*bsp).is_some())
            {
                supported.insert(*bsp);
            }
            let Some(built) = imposters.bsp(*bsp) else { continue };
            for (group, rebuilt) in tree.groups.iter_mut().zip(&built.build.groups) {
                group.maximum_imposter_distance = rebuilt.maximum_imposter_distance;
            }
        }
        let scene_index: HashMap<(BspIndex, u16), u32> = origins
            .iter()
            .enumerate()
            .filter_map(|(i, origin)| match origin {
                InstanceOrigin::Instance { bsp, index } => Some(((*bsp, *index), i as u32)),
                _ => None,
            })
            .collect();
        let mut single_pass = HashMap::new();
        let mut two_pass = HashMap::new();
        let mut spheres = HashMap::new();
        let mut proxies = HashMap::new();
        for bsp in &level.bsps {
            let tree = trees.iter().find(|(index, _)| *index == bsp.index).map(|(_, tree)| tree);
            let tag = level.scenario.bsps.get(usize::from(bsp.index)).and_then(|b| b.structure.as_ref())
                .and_then(|reference| p.read_reference_shared(reference).ok());
            let bounds = tag.as_ref().map(|tag| {
                let root = tag.root();
                let count = root.field_path("render geometry/compression info").and_then(|f| f.as_block()).map_or(0, |b| b.len());
                (0..count).map(|i| blam_tags::geometry::read_compression_bounds_at_path(&root, "render geometry", i)).collect::<Vec<_>>()
            }).unwrap_or_default();
            for (i, instance) in bsp.structure.instances.iter().enumerate() {
                let Some(&scene) = scene_index.get(&(bsp.index, i as u16)) else { continue };
                let c = instance.world_sphere_center;
                let sphere = InstanceSphere { center: [c.x, c.y, c.z], radius: instance.world_sphere_radius };
                spheres.insert(scene, (bsp.index, sphere));
                let definition = instance.definition.and_then(|d| bsp.structure.definitions.get(usize::from(d)));
                if bsp.index < 16 && i < 8192
                    && let Some(c) = instance.compression_index.or_else(|| definition.and_then(|d| d.compression_index))
                    && let Some(bounds) = bounds.get(usize::from(c))
                    && let Some(proxy) = occlusion::Proxy::new(bounds, &instance.transform, sphere)
                {
                    proxies.insert(scene, proxy);
                }
                let mesh = definition.and_then(|d| d.mesh).or(instance.mesh).and_then(|m| bsp.geometry.meshes.get(usize::from(m)));
                if let Some(mesh) = mesh {
                    let veto: Vec<_> = crate::render::views::render_player_view_reach::structure_mesh_parts(mesh)
                        .enumerate().filter_map(|(p, part)| (part.flags.cannot_render_single_pass && !part.flags.transparent).then_some(p)).collect();
                    if !veto.is_empty() {
                        two_pass.insert(scene, veto.into());
                    }
                }
                let tag_distance = tree.and_then(|tree| tree.single_pass_distances.get(i)).copied().unwrap_or(0.0);
                single_pass.insert(scene, SinglePassRecord { sphere, tag_distance });
            }
        }
        ReachInstanceOrder { trees, scene_index, lod, flag_mask: if disable_decorator_type { GROUP_DECORATOR_TYPE } else { 0 },
            single_pass, two_pass, spheres, supported, proxies, ..Default::default() }
    }

    pub(crate) fn link_replacements(&mut self, entries: &[crate::structures::structure_instance_imposters_reach::ImposterEntry]) {
        for entry in entries {
            if let Some(&mesh) = self.scene_index.get(&(entry.bsp, entry.imposter.instance)) {
                self.replacements.insert(mesh, entry.scene);
            }
        }
    }

    /// Called only for drawables the decal layer emits, in scene order.
    /// The collision BSP owns the instance number even across a BSP seam.
    pub(crate) fn link_decal(&mut self, scene: u32, decal: &DecalMesh, clusters: &[Cluster]) {
        if self.decal_receivers.is_empty() {
            self.decal_base = scene;
        }
        debug_assert_eq!(scene - self.decal_base, self.decal_receivers.len() as u32);
        let receiver = decal.instance.and_then(|i| self.scene_index.get(&(decal.hit_bsp, i)).copied());
        self.decal_receivers.push(receiver);
        for &cluster in clusters {
            self.decal_clusters.entry(cluster).or_default().push(scene);
        }
    }

    /// Check each opaque part after material compilation. A missing twin
    /// keeps that part on the two-pass route just like the native 0x80 veto.
    /// Returns (kept, left two-pass).
    pub fn keep_single_pass_capable(&mut self, scene: &Scene) -> (usize, usize) {
        use crate::render::views::render_player_view_reach::ALBEDO;
        use crate::render::views::render_player_view_reach::SINGLE_PASS_FAR;
        use crate::render::views::render_player_view_reach::STATIC_LIGHTING;
        use crate::render::render_stages::PassFilter;
        use crate::render::render::vertex_kind;
        let before = self.single_pass.len();
        self.single_pass.retain(|&index, _| {
            let Some(instance) = scene.instances.get(index as usize) else { return false };
            let Some(mesh) = scene.meshes.get(instance.mesh.0 as usize) else { return false };
            let layout = mesh.desc.layout_id();
            let kind = vertex_kind(instance.tags);
            let mut veto = Vec::new();
            let mut capable = false;
            for (p, part) in mesh.desc.parts.iter().enumerate().filter(|(_, part)| PassFilter::Opaque.admits(part.kind)) {
                let Some(material) = scene.materials.get(part.material.0 as usize) else { continue };
                let passes = &material.passes;
                let two_pass = passes.pass(ALBEDO, kind).is_some() || passes.pass(STATIC_LIGHTING, kind).is_some();
                if !two_pass { continue; }
                if self.two_pass.get(&index).is_some_and(|parts| parts.contains(&p))
                    || !passes.pass(SINGLE_PASS_FAR, kind).is_some_and(|pass| pass.layout == layout) {
                    veto.push(p);
                } else {
                    capable = true;
                }
            }
            if !veto.is_empty() {
                self.two_pass.insert(index, veto.into());
                return capable;
            }
            true
        });
        (self.single_pass.len(), before - self.single_pass.len())
    }

    /// The instances of `visible` that draw single-pass from `view`
    /// ([`instance_draws_single_pass`] from the camera to each one's world
    /// sphere centre). Reach MCC's visible decal traversal (`0x18015E78C`)
    /// marks receivers for this view; the distance classifier (`0x1802532BA`)
    /// leaves them two-pass so their decals are lit with the underlying albedo.
    pub fn single_pass_instances(&self, view: &View, visible: &VisibleSet) -> std::collections::HashSet<u32> {
        let eye = view.position;
        let mut far: HashSet<_> = visible
            .instances
            .iter()
            .filter_map(|&(index, _)| {
                let record = self.single_pass.get(&index)?;
                instance_draws_single_pass(record.sphere.distance_squared(eye), record.sphere.radius, record.tag_distance).then_some(index)
            })
            .collect();
        if !far.is_empty() && !self.decal_receivers.is_empty() {
            for &(id, alpha) in &visible.instances {
                let slot = id.wrapping_sub(self.decal_base) as usize;
                if let Some(Some(receiver)) = self.decal_receivers.get(slot) && alpha > 0.0 {
                    far.remove(receiver);
                }
            }
        }
        far
    }

    /// A loading walk samples only one eye position. A subsequent step can
    /// switch an instance from forward shading to albedo + static lighting
    /// (or back) without introducing a new visible mesh. A turn can expose
    /// other materials sharing the same pipeline but using different bitmaps.
    /// Request each material's actual passes, including blended parts, with
    /// the same layouts and targets as the submitted draws.
    /// No geometry, uniforms or commands are emitted for these requests.
    pub(super) fn warm_instance_variants(
        &self,
        scene: &Scene,
        visible: &VisibleSet,
        frame: &FrameDesc,
        formats: &crate::render::render_stages::TargetFormats,
        mut request: impl FnMut(&crate::render::render_stages::StageDesc, &crate::render::render::PlannedBatch),
    ) {
        use crate::rasterizer::rasterizer_stipple_reach::FADED_PASSES;
        use crate::render::render::{PlannedBatch, pipeline_key, read_only_state, vertex_kind};
        use crate::render::views::render_player_view_reach::{SINGLE_PASS_FAR, TRANSPARENT, Z_PREPASS};
        use crate::render_methods::render_method_submit_reach::REACH_DEPTH_READ_STAGE;
        if !frame.stages.iter().any(|s| s.entry == SINGLE_PASS_FAR)
            || !visible.instances.iter().any(|(i, _)| self.spheres.contains_key(i))
        {
            return;
        }
        // Structure instances are rigid. For one stage a material has a
        // fixed pass and vertex layout per whole/faded variant. Check each
        // only once; placement-specific cubemaps are requested separately.
        let mut seen = vec![[false; 2]; scene.materials.len()];
        let mut layouts = vec![None; scene.meshes.len()];
        let passes = FADED_PASSES.into_iter().map(|(name, base, faded, _)| (name, base, (base != Z_PREPASS).then_some(faded)));
        for (name, base, faded) in passes.chain([(REACH_DEPTH_READ_STAGE, TRANSPARENT, None)]) {
            let Some(stage) = frame.stages.iter().find(|s| s.name == name && s.entry == base && s.select.tags.intersects(DrawableTags::INSTANCE)) else { continue };
            seen.fill([false; 2]);
            // All three fade levels use the same pipeline. The reference
            // changes at draw time; a faded mesh never enters the prepass.
            let fading = faded.map(|entry| crate::render::render_stages::StageDesc { entry, ..stage.clone() });
            let targets = stage.targets.id(formats);
            for (i, instance) in scene.instances.iter().enumerate() {
                if !instance.tags.intersects(DrawableTags::INSTANCE) { continue; }
                let id = i as u32;
                let Some((_, sphere)) = self.spheres.get(&id) else { continue };
                if base == Z_PREPASS && sphere.radius <= 0.4 { continue; }
                if base == SINGLE_PASS_FAR && !self.single_pass.contains_key(&id) { continue; }
                let Some(mesh) = scene.meshes.get(instance.mesh.0 as usize) else { continue };
                let layout = *layouts[instance.mesh.0 as usize].get_or_insert_with(|| mesh.desc.layout_id());
                for (p, part) in mesh.desc.parts.iter().enumerate() {
                    if !stage.select.pass.admits(part.kind)
                        || (base == SINGLE_PASS_FAR && self.two_pass.get(&id).is_some_and(|v| v.contains(&p)))
                    {
                        continue;
                    }
                    let Some(material) = scene.materials.get(part.material.0 as usize) else { continue };
                    let mut visit = |stage: &crate::render::render_stages::StageDesc| {
                        let asked = &mut seen[part.material.0 as usize][usize::from(stage.entry != base)];
                        if *asked { return; }
                        let Some(pass) = material.passes.pass(stage.entry, vertex_kind(instance.tags)) else { return };
                        if pass.layout != layout { return; }
                        *asked = true;
                        let mut key = pipeline_key(&pass, targets, stage.state_override.as_ref());
                        if stage.depth_read_only { key.state = read_only_state(key.state); }
                        request(stage, &PlannedBatch {
                            key, pass, mesh: instance.mesh, part: p as u32, material: part.material,
                            instance: id, fade: 1.0, object_byte: None, first: 0, count: 1, frame_indices: None,
                        });
                    };
                    visit(stage);
                    if instance.fade.distance.is_some() && let Some(fading) = &fading {
                        visit(fading);
                    }
                }
            }
        }
    }

    /// `frame`'s stages for `view` with the far instances single-pass (MCC
    /// Reach: the single-pass iterator sets their visible entries' bit 4
    /// before albedo, reach_tag_test `0x140809DC0`; the albedo `0x140809630`
    /// and two-pass `0x140809250` iterators skip them): the far stage and
    /// its faded stages draw exactly the far ones, and the albedo and
    /// static lighting stages (and theirs) draw everything else. A stage
    /// without its own set reads `visible`. Run after the stipple split.
    pub fn split_single_pass(&self, frame: &mut FrameDesc, view: &View, visible: &VisibleSet) {
        use crate::render::views::render_player_view_reach::ALBEDO;
        use crate::render::views::render_player_view_reach::SINGLE_PASS_FAR;
        use crate::render::views::render_player_view_reach::STATIC_LIGHTING;
        use crate::render::views::render_player_view_reach::Z_PREPASS;
        for stage in &mut frame.stages {
            if matches!(stage.kind, StageKind::Draw) && crate::rasterizer::rasterizer_stipple_reach::unfade(stage.entry).0 == Z_PREPASS {
                let own = stage.view.get_or_insert_with(|| std::sync::Arc::new(StageView { view: *view, visible: None, viewport: None }));
                let own = std::sync::Arc::make_mut(own);
                let eye = own.view.position;
                let set = own.visible.get_or_insert_with(|| visible.clone());
                set.instances.retain(|&(index, alpha)| self.spheres.get(&index).is_none_or(|(_, sphere)| sphere.occluder(eye, alpha)));
            }
        }
        #[cfg(test)]
        if SINGLE_PASS_OFF.with(std::cell::Cell::get) {
            return;
        }
        let far = self.single_pass_instances(view, visible);
        let mixed: Arc<HashMap<_, _>> = Arc::new(self.two_pass.iter()
            .filter(|(i, _)| far.contains(i)).map(|(&i, parts)| (i, parts.clone())).collect());
        let reuse = !frame_caches_off("campaign_reach");
        let mut default_views = [None, None];
        for stage in &mut frame.stages {
            if !matches!(stage.kind, StageKind::Draw) {
                continue;
            }
            let base = crate::rasterizer::rasterizer_stipple_reach::unfade(stage.entry).0;
            let keep_far = if base == SINGLE_PASS_FAR {
                true
            } else if base == ALBEDO || base == STATIC_LIGHTING {
                false
            } else {
                continue;
            };
            if keep_far {
                stage.select.tags = DrawableTags::INSTANCE;
            }
            if !mixed.is_empty() {
                stage.kind = StageKind::ReachMixed { two_pass: mixed.clone(), far: keep_far };
            }
            let keep = |(index, _): &(u32, f32)| far.contains(index) == keep_far || mixed.contains_key(index);
            if reuse {
                if let Some(own) = &mut stage.view {
                    // Stipple already made this stage's ordered set. Reuse
                    // its allocation if it isn't shared with another stage.
                    Arc::make_mut(own).visible.get_or_insert_with(|| visible.clone()).instances.retain(keep);
                } else {
                    let shared = default_views[usize::from(keep_far)].get_or_insert_with(|| {
                        let mut filtered = visible.clone();
                        filtered.instances.retain(keep);
                        Arc::new(StageView { view: *view, visible: Some(filtered), viewport: None })
                    });
                    stage.view = Some(shared.clone());
                }
                continue;
            }
            let mut filtered = stage.view.as_ref().and_then(|own| own.visible.clone()).unwrap_or_else(|| visible.clone());
            filtered.instances.retain(keep);
            let at = stage.view.as_ref().map_or(*view, |own| own.view);
            let viewport = stage.view.as_ref().and_then(|own| own.viewport);
            stage.view = Some(std::sync::Arc::new(StageView { view: at, visible: Some(filtered), viewport }));
        }
    }

    /// The scene instances `region` collects from `view`, in the game's
    /// order: per visible cluster in walk order, per volume, the groups'
    /// members as the MOPP walk reaches them, each once.
    #[cfg(test)]
    pub fn collect(&self, region: &VisibilityRegion, view: &View) -> Vec<u32> {
        self.collect_by_cluster(region, view).into_iter().map(|(_, index)| index).collect()
    }

    /// `Self::collect` with the cluster that collected each instance (BSP,
    /// cluster): the game draws an instance in the visible list of that
    /// cluster (`s_visible_structure_part_iterator_two_pass` walks each
    /// visible cluster's instances, then its structure).
    pub fn collect_by_cluster(&self, region: &VisibilityRegion, view: &View) -> Vec<((u8, u16), u32)> {
        self.collect_meshes(region, view, None)
    }

    /// MCC 0x180226168 → 0x180226E14: a group hit supplies the mesh
    /// directly, even if the generic bucket or mesh sphere missed it.
    pub(super) fn collect_meshes(&self, region: &VisibilityRegion, view: &View, update: Option<(&Scene, &mut VisibleSet, &mut CollectedImposters)>) -> Vec<((u8, u16), u32)> {
        let collector_view = CollectorView { camera: view.position, distance_scale: instance_lod_scale(view, self.lod), flag_mask: self.flag_mask };
        let Some((scene, visible, imposters)) = update.filter(|_| !region.overflowed) else {
            return self.run_collection(region, collector_view, false).order;
        };
        if frame_caches_off("campaign_reach") {
            let collection = self.run_collection(region, collector_view, true);
            self.apply_collection(scene, visible, view, &collection);
            imposters.groups.extend(collection.imposters.groups);
            imposters.members.extend(collection.imposters.members);
            return collection.order;
        }
        let collection = self.cached_collection(region, collector_view);
        self.apply_collection(scene, visible, view, &collection);
        let marks = collection.imposters.clone();
        imposters.groups.extend(marks.groups);
        imposters.members.extend(marks.members);
        collection.order.clone()
    }

    fn cached_collection(&self, region: &VisibilityRegion, view: CollectorView) -> Arc<Collection> {
        let input = CollectionInput::new(region, view);
        if let Some((_, result)) = self.collection.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref().filter(|(key, _)| *key == input)
        {
            return result.clone();
        }
        // A different viewport can run its own query without waiting for
        // this one. Either result can safely become the most recent entry.
        let result = Arc::new(self.run_collection(region, view, true));
        *self.collection.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some((input, result.clone()));
        result
    }

    fn run_collection(&self, region: &VisibilityRegion, collector_view: CollectorView, mark: bool) -> Collection {
        let mut collectors: Vec<(BspIndex, InstanceGroupCollector<'_>)> = self.trees.iter().map(|(bsp, tree)| (*bsp, InstanceGroupCollector::new(tree, collector_view))).collect();
        let mut result = Collection::default();
        for reached in &region.clusters {
            let Some((bsp, collector)) = collectors.iter_mut().find(|(bsp, _)| *bsp == reached.cluster.bsp) else { continue };
            let volumes: Vec<Vec<[f32; 4]>> = region.cluster_volumes(reached).iter().map(|v| v.planes.iter().map(|p| [p.i, p.j, p.k, p.d]).collect()).collect();
            let before = collector.instances.len();
            collector.collect_cluster(reached.cluster.cluster, &volumes);
            let key = (reached.cluster.bsp, reached.cluster.cluster);
            result.order.extend(collector.instances[before..].iter().filter_map(|&i| self.scene_index.get(&(*bsp, i)).map(|&scene| (key, scene))));
        }
        if mark {
            result.valid.clone_from(&self.supported);
            for (bsp, collector) in &collectors {
                if !collector.errors.is_empty() {
                    result.valid.remove(bsp);
                } else if result.valid.contains(bsp) {
                    let marks = |indices: &[u16]| {
                        let mut bits = vec![false; indices.iter().max().map_or(0, |&i| usize::from(i) + 1)];
                        for &i in indices { bits[usize::from(i)] = true; }
                        bits
                    };
                    result.imposters.groups.insert(*bsp, marks(&collector.imposter_groups));
                    result.imposters.members.insert(*bsp, marks(&collector.instances));
                }
            }
        }
        result
    }

    fn apply_collection(&self, scene: &Scene, visible: &mut VisibleSet, view: &View, collection: &Collection) {
        let Collection { order, valid, .. } = collection;
        let sphere = |index: &u32| self.spheres.get(index).filter(|(bsp, _)| valid.contains(bsp)).map(|(_, s)| s);
        #[cfg(test)]
        let old = std::env::var_os("BABOON_TRACE_GROUPS").map(|_| visible.instances.iter()
            .filter(|(i, _)| sphere(i).is_some()).map(|&(i, _)| i).collect::<HashSet<_>>());
        visible.instances.retain(|(i, _)| sphere(i).is_none());
        let mut remaining = 4096;
        for (_, index) in order {
            let Some(s) = sphere(index) else { continue };
            let bounds = blam_tags::math::real_math::BoundingSphere { center: s.center, radius: s.radius };
            let alpha = scene.instances[*index as usize].fade.drawn(view, &bounds);
            if alpha > 0.0 {
                visible.instances.push((*index, alpha));
                remaining -= 1;
                if remaining == 0 { break; }
            }
        }
        #[cfg(test)]
        if let Some(old) = old {
            let new: HashSet<_> = visible.instances.iter().filter(|(i, _)| sphere(i).is_some()).map(|&(i, _)| i).collect();
            eprintln!("Reach group BSPs {valid:?}, collected {}, generic only {}, group only {}, both {}", order.len(), old.difference(&new).count(), new.difference(&old).count(), new.intersection(&old).count());
        }
    }

    /// `visible` arranged as the game draws it in static lighting
    /// (`s_visible_structure_part_iterator_two_pass` reach_tag_test
    /// `0x140809250`): per visible cluster in `clusters` (walk order), the
    /// instances that cluster collected (`collected`, from
    /// [`Self::collect_by_cluster`]) in collection order, then the cluster's
    /// structure; then every other entry in its own order (objects, layers,
    /// the sky, instances the walk does not reach). Only what `visible`
    /// holds is kept, with its fade. `DrawOrder::ClusterTwoPass` keys an
    /// instance by the cluster whose structure follows it.
    pub fn arrange(scene: &Scene, visible: &mut VisibleSet, collected: &[((u8, u16), u32)], clusters: &[(u8, u16)]) {
        // Scene IDs are dense; the indexed table holds the last fade and
        // whether we emitted that ID in the cluster-ordered prefix.
        let mut indexed = (!frame_caches_off("campaign_reach")).then(|| {
            let count = visible.instances.iter().map(|&(i, _)| i as usize)
                .filter(|&i| i < scene.instances.len()).max().map_or(0, |i| i + 1);
            vec![None; count]
        });
        let mut fades = HashMap::new();
        if let Some(indexed) = &mut indexed {
            for &(index, fade) in &visible.instances {
                if let Some(slot) = indexed.get_mut(index as usize) {
                    *slot = Some((fade, false));
                }
            }
        } else {
            fades.extend(visible.instances.iter().copied());
        }
        let instanced = |index: u32| scene.instances.get(index as usize).is_some_and(|i| i.tags.intersects(DrawableTags::INSTANCE) && !i.tags.intersects(DrawableTags::OBJECT));
        let structure = |index: u32| scene.instances.get(index as usize).is_some_and(|i| i.tags.intersects(DrawableTags::STRUCTURE));
        let mut taken = HashSet::new();
        let mut take = |index: u32| {
            if let Some(indexed) = &mut indexed {
                let (fade, emitted) = indexed.get_mut(index as usize)?.as_mut()?;
                return (!std::mem::replace(emitted, true)).then_some(*fade);
            }
            let fade = *fades.get(&index)?;
            taken.insert(index).then_some(fade)
        };
        let mut out: Vec<(u32, f32)> = Vec::with_capacity(visible.instances.len());
        let mut by_cluster: HashMap<(u8, u16), Vec<u32>> = HashMap::new();
        for &(cluster, index) in collected {
            by_cluster.entry(cluster).or_default().push(index);
        }
        let mut structure_of: HashMap<(u8, u16), Vec<u32>> = HashMap::new();
        for &(index, _) in &visible.instances {
            if structure(index)
                && let Some(cluster) = scene.instances[index as usize].cluster
            {
                structure_of.entry(cluster).or_default().push(index);
            }
        }
        for cluster in clusters {
            for &index in by_cluster.get(cluster).into_iter().flatten() {
                if instanced(index)
                    && let Some(fade) = take(index)
                {
                    out.push((index, fade));
                }
            }
            for &index in structure_of.get(cluster).into_iter().flatten() {
                if let Some(fade) = take(index) {
                    out.push((index, fade));
                }
            }
        }
        for &(index, fade) in &visible.instances {
            let emitted = indexed.as_ref().map_or_else(|| taken.contains(&index), |slots| {
                slots.get(index as usize).and_then(Option::as_ref).is_some_and(|(_, emitted)| *emitted)
            });
            if !emitted {
                out.push((index, fade));
            }
        }
        visible.instances = out;
    }
}

#[cfg(test)]
thread_local! {
    /// Test control: this thread's frames keep every instance two-pass
    /// (the split not run), as before the single-pass port.
    pub static SINGLE_PASS_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::structures::structure_bsp_constants::ClusterReference;
    use blam_sim::structures::structure_instance_group_visibility_reach::{GroupRecord, MoppCode};
    use blam_sim::visibility::visibility_collection::VisibleCluster;
    use blam_sim::visibility::visibility_projections_and_volumes::VisibilityVolume;
    use crate::render::render::FRAME_PART_OFF;
    use crate::render::render_instance::{Instance, PickId};
    use crate::render::render_mesh::MeshId;

    #[test]
    fn reach_collection_cache_preserves_first_hit_and_query_failure() {
        let code = MoppCode { offset: [0.0; 3], scale: 65_536.0, data: vec![16, 128, 128, 1, 48, 49] };
        let tree = InstanceGroupTree {
            has_instance_groups: true,
            has_imposters: true,
            cluster_mopp: vec![Some(0), Some(0)],
            cluster_groups: vec![(false, Vec::new()); 2],
            cluster_mopps: vec![code],
            groups: vec![
                GroupRecord { maximum_imposter_distance: 10.0, members: vec![2, 1], ..GroupRecord::default() },
                GroupRecord { center: [50.0, 0.0, 0.0], maximum_imposter_distance: 10.0, ..GroupRecord::default() },
            ],
            group_mopps: vec![MoppCode::default(); 2],
            ..InstanceGroupTree::default()
        };
        let mut bad = tree.clone();
        bad.cluster_mopps[0].data = vec![8];
        let order = ReachInstanceOrder {
            trees: vec![(0, tree), (1, bad)],
            scene_index: [((0, 1), 11), ((0, 2), 12)].into(),
            supported: [0, 1].into(),
            ..ReachInstanceOrder::default()
        };
        let reached = |bsp, cluster| VisibleCluster { cluster: ClusterReference { bsp, cluster }, first_volume: 0, volume_count: 1 };
        let mut region = VisibilityRegion {
            clusters: vec![reached(0, 1), reached(1, 0), reached(0, 0)],
            volumes: vec![VisibilityVolume::default()],
            overflowed: false,
        };
        for plane in &mut region.volumes[0].planes {
            plane.d = 1_000.0;
        }
        let view = CollectorView { camera: [0.0; 3], distance_scale: 1.0, flag_mask: 0 };
        let cached = order.cached_collection(&region, view);
        let control = order.run_collection(&region, view, true);
        assert_eq!(cached.order, vec![((0, 1), 12), ((0, 1), 11)]);
        assert_eq!(cached.order, control.order);
        assert_eq!(cached.valid, [0].into());
        assert_eq!(cached.valid, control.valid);
        assert_eq!(cached.imposters.reached(0, 1, 0), Some(ImposterHit::Group));
        assert_eq!(cached.imposters.reached(0, 0, 2), Some(ImposterHit::Member));
        assert_eq!(cached.imposters.reached(1, 0, 2), None);

        let mut ignored_planes = region.clone();
        ignored_planes.volumes[0].planes[4].d = -50.0;
        ignored_planes.volumes[0].planes[5].d = -100.0;
        assert!(Arc::ptr_eq(&cached, &order.cached_collection(&ignored_planes, view)));
        let mut changed_side = region.clone();
        changed_side.volumes[0].planes[0].d = 999.0;
        assert!(!Arc::ptr_eq(&cached, &order.cached_collection(&changed_side, view)));
        let changed_lod = CollectorView { distance_scale: 6.0, ..view };
        assert_eq!(order.cached_collection(&region, changed_lod).imposters.reached(0, 1, 0), Some(ImposterHit::Culled));
        region.clusters.swap(0, 2);
        assert_eq!(order.cached_collection(&region, view).order, vec![((0, 0), 12), ((0, 0), 11)]);
    }

    #[test]
    fn reach_indexed_order_matches_control_with_duplicates_and_uncollected_entries() {
        let instance = |tags, cluster| Instance {
            mesh: MeshId(0), transform: [0.0; 12], lighting: Default::default(),
            cubemap: None, fade: Default::default(), cluster: Some(cluster), tags, pick: PickId::NONE,
        };
        let first = (0, 4);
        let second = (0, 2);
        let scene = Scene {
            instances: vec![
                instance(DrawableTags::STRUCTURE, first),
                instance(DrawableTags::INSTANCE, second),
                instance(DrawableTags::STRUCTURE, second),
                instance(DrawableTags::INSTANCE.union(DrawableTags::OBJECT), first),
                instance(DrawableTags::INSTANCE, second),
            ],
            ..Scene::default()
        };
        let mut fast = VisibleSet {
            instances: vec![(2, 0.5), (3, 1.0), (1, 0.25), (4, 0.4), (0, 1.0), (1, 0.75), (4, 0.6), (99, 1.0)],
            objects: vec![3],
        };
        let mut control = fast.clone();
        let hits = [(second, 1), (first, 1), (first, 3), (second, 99)];
        let walk = [first, second, first];
        ReachInstanceOrder::arrange(&scene, &mut fast, &hits, &walk);
        FRAME_PART_OFF.with(|off| {
            let previous = off.replace(Some("campaign_reach"));
            ReachInstanceOrder::arrange(&scene, &mut control, &hits, &walk);
            off.set(previous);
        });
        assert_eq!(fast.instances, vec![(1, 0.75), (0, 1.0), (2, 0.5), (3, 1.0), (4, 0.4), (4, 0.6), (99, 1.0)]);
        assert_eq!(fast.instances, control.instances);
        assert_eq!(fast.objects, control.objects);
    }

    #[test]
    fn reach_visible_decals_veto_only_their_receivers_for_this_view() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::structures::structure_runtime_decals::DecalPass;
        let view = FlyingCamera::default().view([64, 64]);
        let distant = SinglePassRecord { sphere: InstanceSphere { center: [40.0, 0.0, 0.0], radius: 1.0 }, tag_distance: 0.0 };
        let mut order = ReachInstanceOrder {
            scene_index: [((0, 8), 5), ((2, 8), 7)].into(),
            single_pass: [(5, distant), (7, distant)].into(),
            two_pass: [(7, Arc::<[usize]>::from([1]))].into(),
            ..Default::default()
        };
        // A projector listed in BSP 0 hits the same local ordinal in BSP 2.
        let mut decal = DecalMesh { bsp: 0, hit_bsp: 2, instance: Some(8), ..Default::default() };
        order.link_decal(12, &decal, &[(0, 1), (0, 2), (0, 3), (2, 4)]);
        decal.pass = DecalPass::PostStaticLighting;
        order.link_decal(13, &decal, &[(0, 1)]);
        decal.instance = None;
        order.link_decal(14, &decal, &[(0, 1)]);
        decal.instance = Some(9);
        order.link_decal(15, &decal, &[(0, 1)]);
        assert_eq!(order.decal_clusters[&(2, 4)], [12]);
        assert_eq!(order.decal_clusters[&(0, 1)], [12, 13, 14, 15]);
        let visible = |entries: &[(u32, f32)]| {
            let mut instances = vec![(7, 0.75), (5, 1.0)];
            instances.extend_from_slice(entries);
            order.single_pass_instances(&view, &VisibleSet { instances, ..Default::default() })
        };
        assert_eq!(visible(&[]), [5, 7].into());
        assert_eq!(visible(&[(12, 0.25)]), [5].into());
        assert_eq!(visible(&[(13, 1.0)]), [5].into());
        assert_eq!(visible(&[(13, 0.0), (14, 1.0), (15, 1.0)]), [5, 7].into());
        assert_eq!(visible(&[(12, 1.0), (13, 1.0)]), [5].into());
        assert_eq!(visible(&[]), [5, 7].into(), "no receiver marks leak across views");
        assert_eq!(order.two_pass[&7].as_ref(), &[1], "the per-part rule survives a veto");
    }

    #[test]
    fn reach_stage_partition_matches_control_for_shared_and_stipple_sets() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        use crate::render::render_stages::StageDesc;
        use crate::render::views::render_player_view_reach::{ALBEDO, SINGLE_PASS_FAR, STATIC_LIGHTING, Z_PREPASS};

        let view = FlyingCamera::default().view([64, 64]);
        let sphere = |x| InstanceSphere { center: [x, 0.0, 0.0], radius: 1.0 };
        let order = ReachInstanceOrder {
            single_pass: [5.0, 50.0, 60.0].into_iter().enumerate().map(|(i, x)| {
                (i as u32, SinglePassRecord { sphere: sphere(x), tag_distance: 0.0 })
            }).collect(),
            spheres: [(0, (0, sphere(5.0))), (1, (0, sphere(50.0))), (2, (0, sphere(60.0)))].into(),
            two_pass: [(1, Arc::<[usize]>::from([0]))].into(),
            ..ReachInstanceOrder::default()
        };
        let visible = VisibleSet { instances: vec![(2, 0.5), (3, 1.0), (1, 0.5), (0, 1.0)], objects: vec![4] };
        let faded = StageView {
            view: View { position: [1.0, 0.0, 0.0], ..view },
            viewport: Some([1, 1, 32, 32]),
            visible: Some(VisibleSet { instances: vec![(1, 0.5), (2, 0.5)], objects: Vec::new() }),
        };
        let faded_albedo = crate::rasterizer::rasterizer_stipple_reach::FADED_PASSES.iter()
            .find(|(name, _, _, _)| *name == "albedo").unwrap().2;
        let mut fast = FrameDesc {
            stages: [
                (Z_PREPASS, None),
                (ALBEDO, None),
                (STATIC_LIGHTING, None),
                (SINGLE_PASS_FAR, None),
                (faded_albedo, Some(Arc::new(faded))),
            ].into_iter().map(|(entry, view)| StageDesc { entry, view, kind: StageKind::Draw, ..StageDesc::default() }).collect(),
            ..FrameDesc::default()
        };
        let mut control = fast.clone();
        order.split_single_pass(&mut fast, &view, &visible);
        FRAME_PART_OFF.with(|off| {
            let previous = off.replace(Some("campaign_reach"));
            order.split_single_pass(&mut control, &view, &visible);
            off.set(previous);
        });
        for (fast, control) in fast.stages.iter().zip(&control.stages) {
            assert_eq!(fast.select.tags, control.select.tags);
            assert_eq!(fast.entry, control.entry);
            match (&fast.kind, &control.kind) {
                (StageKind::Draw, StageKind::Draw) => {}
                (StageKind::ReachMixed { two_pass: a, far: a_far }, StageKind::ReachMixed { two_pass: b, far: b_far }) => {
                    assert_eq!((a, a_far), (b, b_far));
                }
                _ => panic!("partition changed stage kind"),
            }
            let a = fast.view.as_ref().unwrap();
            let b = control.view.as_ref().unwrap();
            assert_eq!(a.view, b.view);
            assert_eq!(a.viewport, b.viewport);
            let a = a.visible.as_ref().unwrap();
            let b = b.visible.as_ref().unwrap();
            assert_eq!(a.instances, b.instances);
            assert_eq!(a.objects, b.objects);
        }
        let set = |i: usize| &fast.stages[i].view.as_ref().unwrap().visible.as_ref().unwrap().instances;
        assert_eq!(set(0), &[(3, 1.0), (0, 1.0)]);
        assert_eq!(set(1), &[(3, 1.0), (1, 0.5), (0, 1.0)]);
        assert_eq!(set(3), &[(2, 0.5), (1, 0.5)]);
        assert_eq!(set(4), &[(1, 0.5)]);
    }
}
