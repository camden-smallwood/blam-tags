//! Reach's instanced geometry in view: which pieces, and in which order.
//!
//! The game reaches a piece through the instance groups of the visible
//! clusters (`s_visibility_structure_collector`, Sapien `0x140A553A0`;
//! [`InstanceCollector`]), never through a list of the clusters' own. Both
//! matter: a group far away is drawn as its imposter in place of its pieces,
//! and where two pieces lie at one depth, the last lit draw at a pixel wins
//! ([`DrawOrder::ClusterTwoPass`](crate::render::render_stages::DrawOrder::ClusterTwoPass)).
//!
//! [`ReachInstanceOrder::arrange`] puts what the groups reach in the place of
//! what the walk found by the clusters' lists. A BSP whose tag lacks a query,
//! or has one that fails, keeps the walk's own choice.
//!
//! The same instances are tested against the depth of the picture
//! (`occlusion`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use blam_sim::render::rasterizer_performance_throttles::ThrottleFlags;
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::scenario::scenario_zone_state::{LoadedBsp, LoadedLevel};
use blam_sim::structures::instance_collector::{CollectorRules, InstanceCollector};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::structures::structure_instance_group_visibility_reach::{COLLECTOR_PLANE_COUNT, CollectorView, GROUP_DECORATOR_TYPE, InstanceGroupTree};
use blam_sim::structures::structures::StructureBspModel;
use blam_sim::visibility::visibility_collection::{VisibilityRegion, instance_lod_scale};
use blam_tags::math::RealPlane3d;
use blam_tags::math::real_math::BoundingSphere;

use crate::render::render_instance::{DrawableTags, InstanceTable};
use crate::render::render_structure::{InstanceOrigin, SceneOrigins, structure_lod_modifier, transform_of};
use crate::render::render_visibility::{VisibleLevel, VisibleSet};
use crate::render::render_world::WorldRef;

pub(crate) mod occlusion;
mod query_gpu;

/// Instances a view can ask the GPU about: the size of the game's pool.
const MAX_QUERIES: usize = 4093;

/// Pieces a view draws at most (Sapien `0x140A553A0`). One that its distance
/// has faded out does not count.
const MAXIMUM_PIECES: usize = 4096;

/// The tag's `world bounding sphere` of an instance: what the game measures
/// distances to.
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
}

/// The instance groups of one BSP.
#[derive(Debug)]
struct BspGroups {
    index: BspIndex,
    structure: Arc<StructureBspModel>,
    tree: Arc<InstanceGroupTree>,
    /// The tag has every query the game would ask: what they do not reach is
    /// not drawn.
    complete: bool,
}

impl BspGroups {
    fn new(bsp: &LoadedBsp) -> Option<Self> {
        let stored = bsp.structure.parts.visibility.group_tree.as_ref()?;
        let mut tree = bsp.imposters.as_ref().map_or_else(|| Arc::clone(stored), |imposters| stored.with_rebuilt_groups(&imposters.build.groups));
        // A cluster without a render mesh reaches nothing.
        for (index, cluster) in bsp.structure.clusters.iter().enumerate() {
            if cluster.mesh.is_none() && tree.cluster_mopp.get(index).is_some_and(Option::is_some) {
                Arc::make_mut(&mut tree).cluster_mopp[index] = None;
            }
        }
        let answers = |(cluster, mopp): (usize, &Option<u16>)| match mopp {
            Some(mopp) => cluster < tree.cluster_groups.len() && tree.cluster_mopps.get(usize::from(*mopp)).is_some_and(|code| !code.data.is_empty()),
            None => true,
        };
        let complete = tree.has_instance_groups
            && !tree.groups.is_empty()
            && tree.cluster_mopp.len() == bsp.structure.clusters.len()
            && tree.cluster_mopp.iter().any(Option::is_some)
            && tree.cluster_mopp.iter().enumerate().all(answers)
            && tree.group_mopps.len() >= tree.groups.len()
            && (!tree.has_imposters || bsp.imposters.is_some());
        Some(Self { index: bsp.index, structure: Arc::clone(&bsp.structure), tree, complete })
    }
}

/// A structure instance as the load placed it.
#[derive(Debug, Clone, Copy)]
struct Placed {
    bsp: BspIndex,
    sphere: InstanceSphere,
}

type SidePlanes = [[u32; 4]; COLLECTOR_PLANE_COUNT];

/// The groups a throttle leaves out: with `disable decorator type instances`
/// those of `is decorator type` (Sapien `0x140A564E0`).
pub(crate) fn hidden_groups(flags: &ThrottleFlags) -> u16 {
    if flags.disable_decorator_type_instances { GROUP_DECORATOR_TYPE } else { 0 }
}

/// Everything the collection reads, bit for bit, so that a camera that stands
/// still asks once. Near and far do not enter the queries (MCC `0x18022638C`
/// uses four planes), nor does anything the walk knows of the portals.
#[derive(Debug, PartialEq, Eq)]
struct CollectionInput {
    camera: [u32; 3],
    distance_scale: u32,
    clusters: Vec<(ClusterReference, Vec<SidePlanes>)>,
}

impl CollectionInput {
    fn new(region: &VisibilityRegion, view: &CollectorView) -> Self {
        let side = |plane: &RealPlane3d| [plane.i, plane.j, plane.k, plane.d].map(f32::to_bits);
        let clusters = region.clusters.iter().map(|reached| {
            let volumes = region.cluster_volumes(reached).iter();
            (reached.cluster, volumes.map(|volume| std::array::from_fn(|at| side(&volume.planes[at]))).collect())
        });
        Self { camera: view.camera.map(f32::to_bits), distance_scale: view.distance_scale.to_bits(), clusters: clusters.collect() }
    }
}

/// What the groups of a region's clusters reach.
#[derive(Debug, Default, PartialEq, Eq)]
struct Collection {
    /// Slots, each once, under the cluster that reached it first: clusters in
    /// the walk's order, then as the collector gives them.
    order: Vec<(ClusterReference, u32)>,
    /// BSPs whose queries all answered.
    governed: Vec<BspIndex>,
}

/// The instance groups of a Reach level and where its instances are in the
/// world. It stays good after an edit: a row that was moved, replaced or
/// deleted since the load is no longer the groups' to decide, and a new one
/// never was.
#[derive(Debug, Default)]
pub struct ReachInstanceOrder {
    bsps: Vec<BspGroups>,
    slots: HashMap<(BspIndex, u16), u32>,
    /// By slot; `None` for what is no structure instance.
    placed: Vec<Option<Placed>>,
    /// The boxes that stand for the instances in the depth test.
    proxies: HashMap<u32, occlusion::Proxy>,
    /// The throttle's `structure instance lod modifier`.
    lod: f32,
    /// [`hidden_groups`] of the level's throttle.
    hidden_groups: u16,
    collected: Mutex<Option<(CollectionInput, Arc<Collection>)>>,
}

impl ReachInstanceOrder {
    /// `origins`: of the world's instances, by slot.
    pub fn load(level: &LoadedLevel, origins: &SceneOrigins) -> Self {
        let mut out = Self {
            bsps: level.bsps.iter().filter_map(|bsp| BspGroups::new(bsp)).collect(),
            // The collector drops whole groups when their stand-ins take
            // over. Use the same MCC quality scale as the meshes and imposters.
            lod: structure_lod_modifier(level),
            hidden_groups: hidden_groups(&level.throttles.set.flags),
            placed: vec![None; origins.instances.len()],
            ..Self::default()
        };
        for (slot, origin) in (0_u32..).zip(&origins.instances) {
            let InstanceOrigin::Instance { bsp, index } = *origin else { continue };
            let Some(structure) = level.bsp(bsp).map(|bsp| &bsp.structure) else { continue };
            let Some(instance) = structure.instances.get(usize::from(index)) else { continue };
            let center = instance.world_sphere_center;
            let sphere = InstanceSphere { center: [center.x, center.y, center.z], radius: instance.world_sphere_radius };
            out.slots.insert((bsp, index), slot);
            out.placed[slot as usize] = Some(Placed { bsp, sphere });
            let of_definition = || structure.definitions.get(usize::from(instance.definition?))?.compression_index;
            let bounds = instance.compression_index.or_else(of_definition).and_then(|at| structure.compression.get(usize::from(at)));
            if let Some(proxy) = bounds.and_then(|bounds| occlusion::Proxy::new(bounds, &transform_of(&instance.transform), sphere)) {
                out.proxies.insert(slot, proxy);
            }
        }
        out
    }

    /// Makes of the walk's set the one the game draws from `view`: the pieces
    /// that the instance groups reach (MCC `0x180226168` → `0x180226E14`: a hit
    /// gives the piece, also where its cluster's list or its sphere would not),
    /// each with its fade; and cluster by cluster in the walk's order, the
    /// pieces a cluster reached and then its own mesh
    /// (`s_visible_structure_part_iterator_two_pass`, reach_tag_test
    /// `0x140809250`). Everything else follows in the order it had. Without a
    /// walk nothing changes.
    pub fn arrange(&self, world: WorldRef<'_>, view: &View, visible: &mut VisibleLevel) {
        let Some(walk) = &visible.walk else { return };
        let collection = self.collected(&walk.region, view);
        let mut instances = std::mem::take(&mut visible.set.instances);
        // An incomplete region would lose what its missing clusters reach.
        if !walk.region.overflowed {
            self.replace(world.instances, view, &mut instances, &collection);
        }
        let clusters = walk.region.clusters.iter().map(|reached| reached.cluster);
        let instances = by_cluster(world.instances, &instances, &collection.order, clusters);
        visible.set = VisibleSet::new(instances, std::mem::take(&mut visible.set.parts));
    }

    /// The last collection again when nothing it reads has changed.
    fn collected(&self, region: &VisibilityRegion, view: &View) -> Arc<Collection> {
        let view = CollectorView { camera: view.position, distance_scale: instance_lod_scale(view, self.lod), flag_mask: self.hidden_groups };
        let input = CollectionInput::new(region, &view);
        if let Some((known, collection)) = &*self.collected.lock().unwrap_or_else(PoisonError::into_inner)
            && *known == input
        {
            return Arc::clone(collection);
        }
        // Another view can collect at the same time; either may stay as the
        // last one.
        let collection = Arc::new(self.collect(region, view));
        *self.collected.lock().unwrap_or_else(PoisonError::into_inner) = Some((input, Arc::clone(&collection)));
        collection
    }

    fn collect(&self, region: &VisibilityRegion, view: CollectorView) -> Collection {
        let mut out = Collection::default();
        let mut failed = Vec::new();
        let mut taken = vec![false; self.placed.len()];
        for reached in &region.clusters {
            let Some(bsp) = self.bsps.iter().find(|bsp| bsp.index == reached.cluster.bsp) else { continue };
            let volumes: Vec<Vec<[f32; 4]>> = region
                .cluster_volumes(reached)
                .iter()
                .map(|volume| volume.planes.iter().map(|plane| [plane.i, plane.j, plane.k, plane.d]).collect())
                .collect();
            // One collector a cluster says which cluster reached a piece. The
            // game keeps its marks over the whole region; `taken` does it here:
            // a group that comes again brings only pieces it brought before.
            let mut collector = InstanceCollector::new(&bsp.structure, CollectorRules::Mopp(&bsp.tree), view);
            collector.collect_cluster(reached.cluster.cluster, &volumes);
            let found = collector.finish();
            if !found.errors.is_empty() {
                failed.push(bsp.index);
            }
            for instance in found.instances {
                if let Some(&slot) = self.slots.get(&(bsp.index, instance))
                    && !std::mem::replace(&mut taken[slot as usize], true)
                {
                    out.order.push((reached.cluster, slot));
                }
            }
        }
        out.governed = self.bsps.iter().filter(|bsp| bsp.complete && !failed.contains(&bsp.index)).map(|bsp| bsp.index).collect();
        out
    }

    /// The instance as the load placed it, when `collection` says whether it
    /// draws.
    fn governed(&self, rows: &InstanceTable, collection: &Collection, slot: u32) -> Option<&Placed> {
        let placed = self.placed.get(slot as usize)?.as_ref()?;
        (collection.governed.contains(&placed.bsp) && rows.row_revision(slot) == 0).then_some(placed)
    }

    /// Takes the governed instances out of `visible` and puts those collected
    /// at its end.
    fn replace(&self, rows: &InstanceTable, view: &View, visible: &mut Vec<(u32, f32)>, collection: &Collection) {
        visible.retain(|(slot, _)| self.governed(rows, collection, *slot).is_none());
        let drawn = collection.order.iter().filter_map(|&(_, slot)| {
            let Placed { sphere, .. } = self.governed(rows, collection, slot)?;
            let alpha = rows.get(slot).fade.drawn(view, &BoundingSphere { center: sphere.center, radius: sphere.radius });
            (alpha > 0.0).then_some((slot, alpha))
        });
        visible.extend(drawn.take(MAXIMUM_PIECES));
    }
}

/// `visible` in the order the game walks it: for each of `clusters` the
/// instances that `collected` names under it, then its own structure; then the
/// rest as it stood. A slot counts once; of several entries the last one's fade
/// holds.
fn by_cluster(
    rows: &InstanceTable,
    visible: &[(u32, f32)],
    collected: &[(ClusterReference, u32)],
    clusters: impl Iterator<Item = ClusterReference>,
) -> Vec<(u32, f32)> {
    let count = visible.iter().map(|&(slot, _)| slot as usize + 1).max().unwrap_or(0).min(rows.len());
    // Taken out as they are listed.
    let mut fades: Vec<Option<f32>> = vec![None; count];
    let mut structure: HashMap<ClusterReference, Vec<u32>> = HashMap::new();
    for &(slot, fade) in visible {
        let Some(known) = fades.get_mut(slot as usize) else { continue };
        *known = Some(fade);
        let row = rows.get(slot);
        if row.tags.intersects(DrawableTags::STRUCTURE)
            && let Some((bsp, cluster)) = row.cluster
        {
            structure.entry(ClusterReference { bsp, cluster }).or_default().push(slot);
        }
    }
    let mut pieces: HashMap<ClusterReference, Vec<u32>> = HashMap::new();
    for &(cluster, slot) in collected {
        pieces.entry(cluster).or_default().push(slot);
    }
    let mut out = Vec::with_capacity(visible.len());
    let mut list = |slot: u32| {
        if let Some(fade) = fades.get_mut(slot as usize).and_then(Option::take) {
            out.push((slot, fade));
        }
    };
    for cluster in clusters {
        pieces.get(&cluster).into_iter().flatten().copied().for_each(&mut list);
        structure.get(&cluster).into_iter().flatten().copied().for_each(&mut list);
    }
    visible.iter().for_each(|&(slot, _)| list(slot));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_instance::{Instance, InstanceLighting, PartChoice, PickId};
    use crate::render::render_layer_filter::Layer;
    use crate::render::render_mesh::MeshId;
    use blam_sim::visibility::visibility_collection::{FadeRange, VisibleCluster};
    use blam_sim::visibility::visibility_projections_and_volumes::VisibilityVolume;

    const FIRST: ClusterReference = ClusterReference { bsp: 0, cluster: 4 };
    const SECOND: ClusterReference = ClusterReference { bsp: 0, cluster: 2 };

    fn row(tags: DrawableTags, cluster: ClusterReference) -> Instance {
        Instance {
            mesh: MeshId(0),
            transform: [0.0; 12],
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: Some((cluster.bsp, cluster.cluster)),
            tags,
            pick: PickId::NONE,
            object: None,
            parts: PartChoice::All,
            layer: Layer::Structure,
        }
    }

    #[test]
    fn only_the_throttle_leaves_decorator_type_groups_out() {
        assert_eq!(hidden_groups(&ThrottleFlags::default()), 0);
        assert_eq!(hidden_groups(&ThrottleFlags { disable_decorator_type_instances: true, ..ThrottleFlags::default() }), GROUP_DECORATOR_TYPE);
    }

    #[test]
    fn only_what_the_queries_read_asks_them_again() {
        let reached = |cluster| VisibleCluster { cluster, first_volume: 0, volume_count: 1 };
        let region = VisibilityRegion {
            clusters: vec![reached(FIRST), reached(SECOND)],
            volumes: vec![VisibilityVolume::default()],
            overflowed: false,
        };
        let view = CollectorView { camera: [0.0; 3], distance_scale: 1.0, flag_mask: 0 };
        let input = CollectionInput::new(&region, &view);
        let mut near_and_far = region.clone();
        near_and_far.volumes[0].planes[4].d = -50.0;
        near_and_far.volumes[0].planes[5].d = -100.0;
        assert_eq!(CollectionInput::new(&near_and_far, &view), input);
        let mut side = region.clone();
        side.volumes[0].planes[3].d = 999.0;
        assert_ne!(CollectionInput::new(&side, &view), input);
        let mut order = region.clone();
        order.clusters.swap(0, 1);
        assert_ne!(CollectionInput::new(&order, &view), input);
        assert_ne!(CollectionInput::new(&region, &CollectorView { distance_scale: 6.0, ..view }), input);
        assert_ne!(CollectionInput::new(&region, &CollectorView { camera: [1.0, 0.0, 0.0], ..view }), input);
    }

    #[test]
    fn a_clusters_pieces_come_before_its_mesh_and_the_rest_keeps_its_order() {
        let rows = InstanceTable::from_rows(vec![
            row(DrawableTags::STRUCTURE, FIRST),
            row(DrawableTags::INSTANCE, SECOND),
            row(DrawableTags::STRUCTURE, SECOND),
            row(DrawableTags::OBJECT, FIRST),
            row(DrawableTags::INSTANCE, SECOND),
        ]);
        let visible = [(2, 0.5), (3, 1.0), (1, 0.25), (4, 0.4), (0, 1.0)];
        // A piece belongs to the cluster that reached it first; one that is not
        // in view stays out.
        let collected = [(FIRST, 1), (SECOND, 1), (SECOND, 9)];
        let arranged = by_cluster(&rows, &visible, &collected, [FIRST, SECOND, FIRST].into_iter());
        assert_eq!(arranged, [(1, 0.25), (0, 1.0), (2, 0.5), (3, 1.0), (4, 0.4)]);
    }

    /// The groups decide over the instances of the load only: a moved one stays
    /// as the walk found it, wherever its group is.
    #[test]
    fn the_groups_do_not_decide_over_an_edited_instance() {
        let mut rows = InstanceTable::from_rows(vec![row(DrawableTags::INSTANCE, FIRST); 4]);
        rows.set_transform(2, [1.0; 12]);
        rows.set_transform(3, [1.0; 12]);
        let sphere = InstanceSphere { center: [5.0, 0.0, 0.0], radius: 1.0 };
        let order = ReachInstanceOrder { placed: vec![Some(Placed { bsp: 0, sphere }); 4], ..ReachInstanceOrder::default() };
        let collection = Collection { order: vec![(FIRST, 1), (FIRST, 3)], governed: vec![0] };
        let mut visible = vec![(0, 1.0), (2, 1.0)];
        order.replace(&rows, &View::default(), &mut visible, &collection);
        assert_eq!(visible, [(2, 1.0), (1, 1.0)]);
        let unanswered = Collection { governed: Vec::new(), ..collection };
        let mut visible = vec![(0, 1.0), (2, 1.0)];
        order.replace(&rows, &View::default(), &mut visible, &unanswered);
        assert_eq!(visible, [(0, 1.0), (2, 1.0)], "a query that failed leaves the walk's choice");
    }
}
