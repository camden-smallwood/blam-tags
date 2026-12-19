//! Classic H2's BSP-activation door map. MCC tag test `0x57E5B0` calls
//! `0x57DCB0` to build the game-portal map, then `0x52C150` to overwrite
//! `audibility[0].machine door mapping`. Tool `0x827020` calls `0x826720`
//! and `0x703E00` in the same order. The door PAS is baked in cluster-portal
//! order; the saved machine mapping is not authoritative at activation.
//! Sapien `0x9DBA70` can replace a live machine without rerunning activation.
//! The new datum has no portal range (`0xA3F0A0`/`0xA3F0A9`).

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use blam_tags::game::{GameFamily, GameId};
use blam_tags::math::matrix_math::compose;
use blam_tags_definitions::runtime::TagReference;

use crate::objects::object_marker_table::DefinitionMarkers;
use crate::objects::object_placement::{ObjectType, halo2_created_at_map_load, placement_transform};
use crate::scenario::scenario::ObjectIdSource;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_edit::{EditTag, edit_tag_of};
use crate::scenario::scenario_lights::elements_of;
use crate::scenario::scenario_zone_state::Level;
use crate::sound::sound_obstruction::ObstructionWorld;
use crate::sound::sound_scene::{Halo2RootSphere, OwnerLocator, halo2_definition_sphere};
use crate::sound::sound_world::{RowEdit, remap_locator};
use crate::structures::cluster_partitions::{engine_point, sphere_intersects_cluster_portal, structure_clusters_in_sphere};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use crate::tag_files::tag_fields::object_struct;
use crate::visibility::visibility_doors_level::machine_definition_blocks_portals;

const MAXIMUM_CLUSTER_PORTALS: usize = 512;
const MAXIMUM_GAME_PORTALS: usize = 128;

#[derive(Clone, Copy, Debug)]
pub(super) struct DoorCandidate {
    pub(super) datum: u32,
    pub(super) object: u32,
    pub(super) distance: f32,
    pub(super) side: usize,
}

pub(super) type PortalCandidates = Vec<(u16, Vec<DoorCandidate>)>;

/// Live scenario machines, including those with no planned sound or eligible
/// portal. The object ID comparison follows Sapien `0x9C5D10`; definition
/// and resolved variant are the remaining replacement checks in `0x9DBA70`.
#[derive(Clone, Debug)]
pub(super) struct H2DoorMachine {
    pub(super) locator: OwnerLocator,
    pub(super) unique_id: u32,
    pub(super) source: Option<ObjectIdSource>,
    pub(super) origin_bsp: Option<BspIndex>,
    pub(super) definition: TagReference,
    pub(super) variant: Option<usize>,
}

pub(super) fn level_machines(level: &Level, tags: &BackendTags) -> HashMap<u32, H2DoorMachine> {
    let scenario = &level.scenario;
    let mut variants = HashMap::new();
    level.objects.iter().enumerate().filter_map(|(index, object)| {
        let placement = scenario.placements.get(object.placement as usize)?;
        if placement.kind != ObjectType::Machine || placement.flags.never_placed {
            return None;
        }
        let definition = placement.definition.as_ref()?;
        let (default, names) = variants.entry(definition).or_insert_with(|| {
            let tag = tags.read_reference_shared(definition).ok()?;
            let object = object_struct(&tag)?;
            let default = object.read_string_id("default model variant").unwrap_or_default();
            let names: Vec<String> = match tag_ref_field(&object, "model") {
                Some(reference) => {
                    let model = tags.read_reference_shared(&reference).ok()?;
                    elements_of(&model.root(), "variants").iter().map(|row| row.read_string_id("name").unwrap_or_default()).collect()
                }
                None => Vec::new(),
            };
            Some((default, names))
        }).as_ref()?;
        // Sapien `0x9DB180` only copies a placement variant for types in
        // `0x847`, which excludes machines. `0x9CE2E0` uses the object's
        // default when the placement variant is empty.
        let variant = crate::models::models::choose_variant_index(names.iter().map(String::as_str), "", default, false);
        let source = match edit_tag_of(placement.source, &scenario.merges)? {
            EditTag::Scenario => scenario.path.clone(),
            EditTag::Merged { path, .. } => path,
        };
        let locator = OwnerLocator::Placement { source, kind: ObjectType::Machine.into(), block_index: placement.block_index };
        Some((index as u32, H2DoorMachine {
            locator,
            unique_id: placement.unique_id,
            source: placement.id_source,
            origin_bsp: placement.origin_bsp,
            definition: definition.clone(),
            variant,
        }))
    }).collect()
}

pub(super) fn surviving_machines(old: &HashMap<u32, H2DoorMachine>, new: &HashMap<u32, H2DoorMachine>, edits: &[RowEdit]) -> HashMap<u32, u32> {
    let mut by_id = HashMap::<u32, Vec<_>>::new();
    for (&object, machine) in new {
        by_id.entry(machine.unique_id).or_default().push((object, machine));
    }
    let mut by_new_object = HashMap::new();
    for (&object, machine) in old {
        let Some(row) = remap_locator(&machine.locator, edits) else { continue };
        let Some(candidates) = by_id.get(&machine.unique_id) else { continue };
        // Known edits constrain the match even if a replacement reused the
        // authored identifier. Without a usable identifier, require the row.
        let exact_row = machine.unique_id == u32::MAX
            || !matches!(machine.source, Some(ObjectIdSource::Structure | ObjectIdSource::Editor))
            || edits.iter().any(|edit| edit.touches(&machine.locator));
        let mut matching = candidates.iter().filter(|(_, candidate)| {
            candidate.source == machine.source
                && (machine.source != Some(ObjectIdSource::Structure) || candidate.origin_bsp == machine.origin_bsp)
                && (!exact_row || candidate.locator == row)
        });
        let Some((next, candidate)) = matching.next() else { continue };
        if matching.next().is_none() && candidate.definition == machine.definition && candidate.variant == machine.variant {
            // An ambiguous match to a new live object transfers no range.
            by_new_object.entry(*next).and_modify(|old| *old = None).or_insert(Some(object));
        }
    }
    by_new_object.into_iter().filter_map(|(new, old)| Some((old?, new))).collect()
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
    machine_portals: HashMap<u32, std::ops::Range<usize>>,
    // Occluder -> game portal. Unowned door portals keep NONE.
    machine_mapping: Vec<Option<usize>>,
}

impl H2DoorLocations {
    pub(super) fn new(cluster_count: usize, encoded_pas: Vec<u32>, door_portals: Vec<u16>) -> Self {
        Self { cluster_count, encoded_pas: encoded_pas.into(), door_portals: door_portals.into(), candidates: Arc::new([]), projection: OnceLock::new() }
    }

    pub(super) fn set_candidates(&mut self, candidates: PortalCandidates) {
        self.candidates = candidates.into();
        self.projection = OnceLock::new();
    }

    /// Filter a pending activation's roster before its projection is built.
    pub(super) fn exclude_activation_candidates(&mut self, removed: &[u32]) {
        for (_, candidates) in Arc::make_mut(&mut self.candidates) {
            candidates.retain(|candidate| !removed.contains(&candidate.object));
        }
        self.projection = OnceLock::new();
    }

    pub(super) fn remove_level_objects(&mut self, removed: &[u32]) {
        self.active_projection().machine_portals.retain(|object, _| !removed.contains(object));
    }

    pub(super) fn remap_level_objects(&mut self, remap: &HashMap<u32, u32>) {
        let projection = self.active_projection();
        projection.machine_portals = std::mem::take(&mut projection.machine_portals)
            .into_iter()
            .filter_map(|(old, range)| Some((*remap.get(&old)?, range)))
            .collect();
    }

    fn active_projection(&mut self) -> &mut DoorProjection {
        self.projection();
        self.projection.get_mut().expect("activated door projection")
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
            let object = owners[usize::from(portal)].expect("owned portal").object;
            projection.machine_portals.entry(object).and_modify(|range| range.end += 1).or_insert(game_portal..game_portal + 1);
        }
        projection
    }

    /// `0x52B650` finds the occluder matching the machine's first game
    /// portal. `0x52B6F0` tests the front PAS first, even when both bits
    /// are set. `0x44C530` reads the portal's back cluster for row 0.
    pub(super) fn source_side(&self, object: u32, listener: usize) -> Option<(u16, usize)> {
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
pub(super) fn level_portal_candidates(level: &Level, tags: &BackendTags, world: &ObstructionWorld, excluded: &[u32]) -> HashMap<BspIndex, PortalCandidates> {
    // The runtime queries the two cluster partitions, so even an automatic
    // scenario row can only compete if a surviving live object answers it.
    // Use the creator's roster (including its duplicate-name filtering).
    let mut candidates: Vec<_> = level.objects.iter().enumerate().filter_map(|(index, object)| {
        let index = index as u32;
        let placement = level.scenario.placements.get(object.placement as usize)?;
        (placement.kind == ObjectType::Machine && !placement.flags.never_placed && !excluded.contains(&index)).then_some((index, object, placement))
    }).collect();
    candidates.sort_by_key(|(_, _, p)| (!halo2_created_at_map_load(p), p.block_index));
    let mut definitions: HashMap<&TagReference, Option<(Halo2RootSphere, Halo2RootSphere)>> = HashMap::new();
    let mut machines = Vec::new();
    for (index, object, placement) in candidates {
        let Some(reference) = placement.definition.as_ref() else { continue };
        let definition = definitions.entry(reference).or_insert_with(|| door_spheres(tags, reference));
        let Some((bounds, partition)) = definition else { continue };
        let transform = placement_transform(placement);
        let node_zero = bounds.node_zero.map_or(transform, |local| compose(&transform, &local));
        // 0x57DCB0 uses object +48/+60 for the portal test, but
        // object_connect_to_map (0x8733E0) partitions by +64/+76.
        let (center, radius) = bounds.world(&transform, &node_zero);
        let (partition_center, partition_radius) = partition.world(&transform, &node_zero);
        let Some(cluster) = world.h2_object_location(partition_center, partition_radius, placement.position.to_array(), true).filter(|c| object.bsps.contains(c.bsp)) else { continue };
        let memberships = structure_clusters_in_sphere(&level.portals, cluster, engine_point(partition_center), partition_radius, 256);
        machines.push((index, engine_point(center), radius, memberships));
    }
    // Keep the same eligibility as nearest_door_portal_owners, including
    // doors reached from the partition sphere rather than the test sphere.
    let mut by_bsp: HashMap<BspIndex, PortalCandidates> = HashMap::new();
    for door in &level.portals.doors {
        let Some(bsp) = level.portals.bsp(door.bsp) else { continue };
        for &index in &door.portals {
            let Some(portal) = bsp.portals.get(usize::from(index)) else { continue };
            let sides = [
                ClusterReference { bsp: door.bsp, cluster: portal.back },
                ClusterReference { bsp: door.bsp, cluster: portal.front },
            ];
            let candidates: Vec<_> = machines.iter().enumerate().filter_map(|(datum, (object, center, radius, memberships))| {
                let side = sides.iter().position(|side| memberships.contains(side))?;
                let distance = center.distance_to(portal.centroid);
                if distance >= portal.radius + *radius || !sphere_intersects_cluster_portal(portal, *center, *radius) {
                    return None;
                }
                Some(DoorCandidate { datum: datum as u32, object: *object, distance, side })
            }).collect();
            if !candidates.is_empty() {
                by_bsp.entry(door.bsp).or_default().push((index, candidates));
            }
        }
    }
    by_bsp
}

fn door_spheres(tags: &BackendTags, reference: &TagReference) -> Option<(Halo2RootSphere, Halo2RootSphere)> {
    let tag = tags.read_reference_shared(reference).ok()?;
    if !machine_definition_blocks_portals(tag.root(), GameFamily::Halo2) {
        return None;
    }
    let object = object_struct(&tag)?;
    let model = tag_ref_field(&object, "model").and_then(|model| tags.read_reference_shared(&model).ok());
    let mut bounds = halo2_definition_sphere(object, model.as_deref(), false);
    let partition = halo2_definition_sphere(object, model.as_deref(), true);
    bounds.node_zero = DefinitionMarkers::read(tags, GameId::Halo2, reference, &mut Vec::new()).and_then(|markers| markers.bounding_node_zero());
    Some((bounds, partition))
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
        let owners = [(2, late, 5), (4, early, 22), (7, late, 5), (8, early, 22), (11, late, 5), (13, early, 22)];
        let mut pas = vec![0; 2 * doors.len() * 2];
        // Occluder 2 is portal 4 (early's first); clusters 33 and 1
        // distinguish the second word from the first and front from back.
        pas[9] = 0b10;
        pas[10] = 0b10;
        pas[11] = 0b10;
        let mut map = H2DoorLocations::new(34, pas, doors.to_vec());
        map.set_candidates(owners.into_iter().map(|(portal, datum, object)| (portal, vec![DoorCandidate { datum, object, distance: 0.0, side: 0 }])).collect());
        assert_eq!(map.game_portals(), [4, 13, 8, 2, 11, 7]);
        assert_eq!(map.projection().machine_portals, HashMap::from([(22, 0..3), (5, 3..6)]));
        assert_eq!(map.projection().machine_mapping, [Some(3), None, Some(0), Some(5), Some(2), Some(4), Some(1)]);
        assert_eq!(map.source_side(22, 33), Some((4, 0)), "front wins when both bits are set");
        assert_eq!(map.source_side(22, 1), Some((4, 1)));
        assert_eq!(map.source_side(22, 0), None);
        assert_eq!(map.source_side(5, 33), None);
        assert_eq!(map.source_side(77, 33), None, "unmapped object");
    }

    #[test]
    fn h2_equal_distance_activation_keeps_back_then_newest_precedence_without_live_promotion() {
        let mut map = H2DoorLocations::new(2, vec![1, 0], vec![0]);
        let candidate = |datum, object, side| DoorCandidate { datum, object, distance: 1.0, side };
        map.set_candidates(vec![(0, vec![candidate(0, 20, 0), candidate(1, 10, 0), candidate(2, 30, 1)])]);
        assert_eq!(map.source_side(10, 0), Some((0, 0)));
        map.remove_level_objects(&[10]);
        assert_eq!(map.source_side(10, 0), None);
        assert_eq!(map.source_side(20, 0), None);
        map.remove_level_objects(&[10, 20]);
        assert_eq!(map.source_side(30, 0), None);
        map.remove_level_objects(&[30]);
        assert_eq!(map.game_portals(), &[0], "live removal leaves the activation's game-portal order intact");
        assert_eq!(map.projection().machine_mapping, [Some(0)]);
        assert!(map.projection().machine_portals.is_empty());
        assert_eq!(map.source_side(30, 0), None);
        map.exclude_activation_candidates(&[10]);
        assert_eq!(map.source_side(20, 0), Some((0, 0)), "a new activation still chooses the back-side candidate");
    }
}
