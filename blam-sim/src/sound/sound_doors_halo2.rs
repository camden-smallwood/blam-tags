//! Classic H2's BSP-activation door map. MCC tag test `0x57E5B0` calls
//! `0x57DCB0` to build the game-portal map, then `0x52C150` to overwrite
//! `audibility[0].machine door mapping`. Tool `0x827020` calls `0x826720`
//! and `0x703E00` in the same order. The door PAS is baked in cluster-portal
//! order; the saved machine mapping is not authoritative at activation.
//! Sapien `0x9DBA70` can replace a live machine without rerunning activation.
//! The new datum has no portal range (`0xA3F0A0`/`0xA3F0A9`).

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use blam_tags::game::GameFamily;
use blam_tags::math::matrix_math::max_axis_scale;
use blam_tags::math::real_math::BoundingSphere;
use blam_tags_definitions::runtime::TagReference;

use crate::objects::object_placement::{LevelObject, LevelObjects, ObjectIndex, halo2_created_at_map_load};
use crate::scenario::scenario::ObjectIdSource;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::sound::sound_obstruction::{ObstructionWorld, placed_machines};
use crate::structures::cluster_partitions::{engine_point, sphere_intersects_cluster_portal, structure_clusters_in_sphere};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::Tags;
use crate::visibility::visibility_collection::PortalGraph;
use crate::visibility::visibility_doors_level::machine_definition_blocks_portals;

const MAXIMUM_CLUSTER_PORTALS: usize = 512;
const MAXIMUM_GAME_PORTALS: usize = 128;

#[derive(Clone, Copy, Debug)]
pub(super) struct DoorCandidate {
    pub(super) datum: u32,
    pub(super) object: ObjectIndex,
    pub(super) distance: f32,
    pub(super) side: usize,
}

pub(super) type PortalCandidates = Vec<(u16, Vec<DoorCandidate>)>;

/// What makes a live machine the same one after an edit. The identifiers
/// are compared as Sapien `0x9C5D10` does; the definition and the resolved
/// variant are the other replacement checks of `0x9DBA70`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct H2DoorMachine {
    pub(super) unique_id: u32,
    pub(super) source: Option<ObjectIdSource>,
    /// Kept for an identifier the structure gave: only there is it part of
    /// it.
    pub(super) origin_bsp: Option<BspIndex>,
    pub(super) definition: TagReference,
    pub(super) variant: Option<usize>,
}

/// The level's machines, including those with no planned sound or eligible
/// portal.
pub(super) fn level_machines(level: &Level, objects: &LevelObjects) -> HashMap<ObjectIndex, H2DoorMachine> {
    placed_machines(level, objects)
        .filter(|(_, _, placement)| !placement.flags.never_placed)
        .filter_map(|(index, _, placement)| {
            let machine = H2DoorMachine {
                unique_id: placement.unique_id,
                source: placement.id_source,
                origin_bsp: placement.origin_bsp.filter(|_| placement.id_source == Some(ObjectIdSource::Structure)),
                definition: placement.definition.clone()?,
                // Sapien `0x9DB180` only copies a placement variant for types
                // in `0x847`, which excludes machines. `0x9CE2E0` uses the
                // object's default when the placement variant is empty.
                variant: objects.definition_of(index)?.variant_index(""),
            };
            Some((index, machine))
        })
        .collect()
}

/// Whether machine `object` of the level before is the same live object in
/// the level after: an edit keeps an object's number, so the row it had then
/// is the row it has now, or it is gone.
pub(super) fn machine_survives(object: ObjectIndex, before: &HashMap<ObjectIndex, H2DoorMachine>, after: &HashMap<ObjectIndex, H2DoorMachine>) -> bool {
    before.get(&object).is_some_and(|machine| after.get(&object) == Some(machine))
}

#[derive(Clone, Debug)]
pub(super) struct H2DoorLocations {
    cluster_count: usize,
    encoded_pas: Arc<[u32]>,
    door_portals: Arc<[u16]>,
    // Eligible machines for each BSP portal, in connection order.
    candidates: Arc<[(u16, Vec<DoorCandidate>)]>,
    projection: OnceLock<DoorProjection>,
}

#[derive(Clone, Debug, Default)]
struct DoorProjection {
    // Game portal -> BSP portal; the machine's range corresponds to +486/+488.
    game_portals: Vec<u16>,
    machine_portals: HashMap<ObjectIndex, std::ops::Range<usize>>,
    // Occluder -> game portal. Unowned door portals keep NONE.
    machine_mapping: Vec<Option<usize>>,
}

impl H2DoorLocations {
    pub(super) fn new(cluster_count: usize, encoded_pas: Arc<[u32]>, door_portals: Vec<u16>) -> Self {
        Self { cluster_count, encoded_pas, door_portals: door_portals.into(), candidates: Arc::new([]), projection: OnceLock::new() }
    }

    pub(super) fn set_candidates(&mut self, candidates: PortalCandidates) {
        self.candidates = candidates.into();
        self.projection = OnceLock::new();
    }

    /// Take the game portals of every machine `lives` denies. The rest of
    /// the activated map stays: no other machine is promoted.
    pub(super) fn retain_level_objects(&mut self, lives: impl Fn(ObjectIndex) -> bool) {
        let mut projection = self.projection.take().unwrap_or_else(|| self.build_projection());
        projection.machine_portals.retain(|&object, _| lives(object));
        self.projection = OnceLock::from(projection);
    }

    fn projection(&self) -> &DoorProjection {
        self.projection.get_or_init(|| self.build_projection())
    }

    fn build_projection(&self) -> DoorProjection {
        let mut projection = DoorProjection { machine_mapping: vec![None; self.door_portals.len()], ..DoorProjection::default() };
        let mut owners = [None; MAXIMUM_CLUSTER_PORTALS];
        for (portal, candidates) in self.candidates.iter() {
            let Some(owner) = owners.get_mut(usize::from(*portal)) else { continue };
            // Equivalent to the back-then-front, newest-first partition
            // walk used by nearest_door_portal_owners for classic H2.
            *owner = candidates.iter().copied().reduce(|winner, candidate| {
                if candidate.distance < winner.distance || (candidate.distance == winner.distance && candidate.side <= winner.side) {
                    candidate
                } else {
                    winner
                }
            });
        }
        if owners.iter().all(Option::is_none) {
            return projection;
        }
        let datums = owners.map(|owner| owner.map_or(u32::MAX, |owner| owner.datum));
        let mut portal_order: Vec<_> = (0..MAXIMUM_CLUSTER_PORTALS as u16).collect();
        sort_portals(&mut portal_order, &datums);
        for portal in portal_order.into_iter().take_while(|&p| datums[usize::from(p)] != u32::MAX).take(MAXIMUM_GAME_PORTALS) {
            let game_portal = projection.game_portals.len();
            projection.game_portals.push(portal);
            if let Ok(occluder) = self.door_portals.binary_search(&portal) {
                projection.machine_mapping[occluder] = Some(game_portal);
            }
            let Some(DoorCandidate { object, .. }) = owners[usize::from(portal)] else { continue };
            projection.machine_portals.entry(object).and_modify(|range| range.end += 1).or_insert(game_portal..game_portal + 1);
        }
        projection
    }

    /// `0x52B650` finds the occluder matching the machine's first game
    /// portal. `0x52B6F0` tests the front PAS first, even when both bits
    /// are set. `0x44C530` reads the portal's back cluster for row 0.
    pub(super) fn source_side(&self, object: ObjectIndex, listener: usize) -> Option<(u16, usize)> {
        if listener >= self.cluster_count {
            return None;
        }
        let projection = self.projection();
        let first = projection.machine_portals.get(&object)?.start;
        let occluder = projection.machine_mapping.iter().position(|&entry| entry == Some(first))?;
        let stride = self.cluster_count.div_ceil(32);
        let front_offset = 2 * occluder * stride + listener / 32;
        let mask = 1 << (listener % 32);
        let portal = *projection.game_portals.get(first)?;
        [front_offset, front_offset + stride].into_iter().position(|index| self.encoded_pas.get(index).is_some_and(|word| word & mask != 0)).map(|side| (portal, side))
    }

    #[cfg(test)]
    pub(super) fn game_portals(&self) -> &[u16] {
        &self.projection().game_portals
    }
}

/// MCC `0x51F3B0` → `0x51EF00`, using `0x57DAE0`'s unsigned datum
/// comparison. Equal owners are deliberately not sorted by portal index:
/// both the selection-sort tail and partition swaps affect the first
/// portal a multi-portal machine receives. Unowned entries participate
/// in the sort before being discarded.
fn sort_portals(portals: &mut [u16], datums: &[u32; MAXIMUM_CLUSTER_PORTALS]) {
    let owner = |p: u16| datums[usize::from(p)];
    if portals.len() <= 8 {
        for last in (1..portals.len()).rev() {
            let mut greatest = 0;
            for (i, &portal) in portals.iter().enumerate().take(last + 1).skip(1) {
                if owner(portal) > owner(portals[greatest]) {
                    greatest = i;
                }
            }
            portals.swap(greatest, last);
        }
        return;
    }
    let middle = portals.len() / 2;
    portals.swap(0, middle);
    let pivot = owner(portals[0]);
    let mut left = 0;
    let mut right = portals.len();
    loop {
        left += 1;
        while left < portals.len() && owner(portals[left]) <= pivot {
            left += 1;
        }
        right -= 1;
        while right > 0 && pivot <= owner(portals[right]) {
            right -= 1;
        }
        if right < left {
            break;
        }
        portals.swap(left, right);
    }
    portals.swap(0, right);
    sort_portals(&mut portals[..right], datums);
    sort_portals(&mut portals[left..], datums);
}

/// Relative datum keys are sufficient here. Every automatic scenario
/// machine is in the global pass (`0x8E4C20` includes machine); that pass
/// walks the merged machine block by row (`0x8E5500`, Sapien `0x9DB060`).
/// BSP creation excludes already-created/global machines (`0x8E4F50`).
/// `object_new` allocates before creating children. The allocator uses a
/// monotonically increasing high word even when the low slot is reused
/// (`0x4A2BB0`, `0x4A2A00`), so gaps for other objects do not change this
/// ordering on a fresh scenario load. Editor-only placed machines follow
/// the automatic pass in the preview creator's block order; these keys do
/// not model interactive delete-and-recreate history.
pub(super) fn level_portal_candidates(level: &Level, objects: &LevelObjects, tags: &Tags, world: &ObstructionWorld) -> HashMap<BspIndex, PortalCandidates> {
    // The runtime queries the two cluster partitions, so even an automatic
    // scenario row can only compete if a surviving live object answers it.
    // Use the creator's roster (including its duplicate-name filtering).
    let mut candidates: Vec<_> = placed_machines(level, objects).filter(|(_, _, placement)| !placement.flags.never_placed).collect();
    candidates.sort_by_key(|(_, _, p)| (!halo2_created_at_map_load(p), p.block_index));
    let mut definitions: HashMap<&TagReference, Option<DoorDefinition>> = HashMap::new();
    let mut machines = Vec::new();
    for (index, object, placement) in candidates {
        let Some(reference) = placement.definition.as_ref() else { continue };
        let Some(definition) = *definitions.entry(reference).or_insert_with(|| DoorDefinition::read(tags, reference)) else { continue };
        // 0x57DCB0 uses object +48/+60 for the portal test, but
        // object_connect_to_map (0x8733E0) partitions by +64/+76.
        let partition = definition.partition_sphere(object);
        let Some(cluster) = world.h2_object_location(partition.center, partition.radius, placement.position.to_array(), true).filter(|c| object.bsps.contains(c.bsp)) else { continue };
        let clusters = structure_clusters_in_sphere(&level.portals, cluster, engine_point(partition.center), partition.radius, 256);
        machines.push(ConnectedMachine { object: index, sphere: object.sphere, clusters });
    }
    portal_candidates(&level.portals, &machines)
}

/// A live machine as the portal test sees it.
#[derive(Clone, Debug)]
pub(super) struct ConnectedMachine {
    pub(super) object: ObjectIndex,
    /// Object `+48/+60`.
    pub(super) sphere: BoundingSphere,
    /// The clusters its partition sphere reaches.
    pub(super) clusters: Vec<ClusterReference>,
}

/// For every door portal of `portals`, by BSP, the `machines` (in datum
/// order) that can own it. The same eligibility as
/// `nearest_door_portal_owners`, including doors reached from the partition
/// sphere rather than the test sphere.
pub(super) fn portal_candidates(portals: &PortalGraph, machines: &[ConnectedMachine]) -> HashMap<BspIndex, PortalCandidates> {
    let mut by_bsp: HashMap<BspIndex, PortalCandidates> = HashMap::new();
    for door in &portals.doors {
        let Some(bsp) = portals.bsp(door.bsp) else { continue };
        for &index in &door.portals {
            let Some(portal) = bsp.portals.get(usize::from(index)) else { continue };
            let sides = [
                ClusterReference { bsp: door.bsp, cluster: portal.back },
                ClusterReference { bsp: door.bsp, cluster: portal.front },
            ];
            let candidates: Vec<_> = machines.iter().enumerate().filter_map(|(datum, machine)| {
                let side = sides.iter().position(|side| machine.clusters.contains(side))?;
                let (center, radius) = (engine_point(machine.sphere.center), machine.sphere.radius);
                let distance = center.distance_to(portal.centroid);
                if distance >= portal.radius + radius || !sphere_intersects_cluster_portal(portal, center, radius) {
                    return None;
                }
                Some(DoorCandidate { datum: datum as u32, object: machine.object, distance, side })
            }).collect();
            if !candidates.is_empty() {
                by_bsp.entry(door.bsp).or_default().push((index, candidates));
            }
        }
    }
    by_bsp
}

/// What the activation asks of a machine definition that blocks portals.
#[derive(Clone, Copy, Debug)]
struct DoorDefinition {
    /// `dynamic light sphere offset` and `radius` of a definition that
    /// attaches to clusters by that sphere.
    dynamic_sphere: Option<([f32; 3], f32)>,
}

impl DoorDefinition {
    /// `None` for a machine that blocks no portal, or whose tag did not
    /// read.
    fn read(tags: &Tags, reference: &TagReference) -> Option<Self> {
        let tag = tags.noted(tags.tag(reference))?;
        let root = tag.root();
        if !machine_definition_blocks_portals(root, GameFamily::Halo2) {
            return None;
        }
        let object = root.holder_of("dynamic light sphere radius")?;
        let radius = object.real("dynamic light sphere radius");
        let dynamic = radius > 0.0 && object.has_flag("flags", "attach to clusters by dynamic sphere");
        Some(DoorDefinition { dynamic_sphere: dynamic.then(|| (object.read_point3d("dynamic light sphere offset").to_array(), radius)) })
    }

    /// The sphere `object` connects to the map by (`halo2_tag_test`
    /// `0x869DB0`): its bounding sphere, or that sphere's center moved by
    /// the dynamic light sphere's offset in world axes, with that sphere's
    /// radius at the object's scale.
    fn partition_sphere(&self, object: &LevelObject) -> BoundingSphere {
        let Some((offset, radius)) = self.dynamic_sphere else { return object.sphere };
        let center = object.sphere.center;
        BoundingSphere { center: [center[0] + offset[0], center[1] + offset[1], center[2] + offset[2]], radius: radius * max_axis_scale(&object.transform) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h2_game_portals_group_by_datum_and_keep_the_games_first_portal() {
        let doors = [2, 3, 4, 7, 8, 11, 13];
        // Fixture uses two unsigned datum handles whose slots run in the
        // opposite order to their salts; neither is the preview object ID.
        let early = 0x8001_0006;
        let late = 0x8006_0001;
        let (first, second) = (ObjectIndex(22), ObjectIndex(5));
        let owners = [(2, late, second), (4, early, first), (7, late, second), (8, early, first), (11, late, second), (13, early, first)];
        let mut pas = vec![0u32; 2 * doors.len() * 2];
        // Occluder 2 is portal 4 (early's first); clusters 33 and 1
        // distinguish the second word from the first and front from back.
        pas[9] = 0b10;
        pas[10] = 0b10;
        pas[11] = 0b10;
        let mut map = H2DoorLocations::new(34, pas.into(), doors.to_vec());
        map.set_candidates(owners.into_iter().map(|(portal, datum, object)| (portal, vec![DoorCandidate { datum, object, distance: 0.0, side: 0 }])).collect());
        assert_eq!(map.game_portals(), [4, 13, 8, 2, 11, 7]);
        assert_eq!(map.projection().machine_portals, HashMap::from([(first, 0..3), (second, 3..6)]));
        assert_eq!(map.projection().machine_mapping, [Some(3), None, Some(0), Some(5), Some(2), Some(4), Some(1)]);
        assert_eq!(map.source_side(first, 33), Some((4, 0)), "front wins when both bits are set");
        assert_eq!(map.source_side(first, 1), Some((4, 1)));
        assert_eq!(map.source_side(first, 0), None);
        assert_eq!(map.source_side(second, 33), None);
        assert_eq!(map.source_side(ObjectIndex(77), 33), None, "unmapped object");
    }

    #[test]
    fn h2_equal_distance_activation_keeps_back_then_newest_precedence_without_live_promotion() {
        let mut map = H2DoorLocations::new(2, Arc::from([1u32, 0]), vec![0]);
        let (older, owner, front) = (ObjectIndex(20), ObjectIndex(10), ObjectIndex(30));
        let candidate = |datum, object, side| DoorCandidate { datum, object, distance: 1.0, side };
        map.set_candidates(vec![(0, vec![candidate(0, older, 0), candidate(1, owner, 0), candidate(2, front, 1)])]);
        assert_eq!(map.source_side(owner, 0), Some((0, 0)));
        map.retain_level_objects(|object| object != owner);
        assert_eq!(map.source_side(owner, 0), None);
        assert_eq!(map.source_side(older, 0), None);
        assert_eq!(map.source_side(front, 0), None);
        assert_eq!(map.game_portals(), &[0], "live removal leaves the activation's game-portal order intact");
        assert_eq!(map.projection().machine_mapping, [Some(0)]);
        assert!(map.projection().machine_portals.is_empty());
        map.set_candidates(vec![(0, vec![candidate(0, older, 0), candidate(2, front, 1)])]);
        assert_eq!(map.source_side(older, 0), Some((0, 0)), "a new activation still chooses the back-side candidate");
    }
}
