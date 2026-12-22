//! Which portals are open: door portals from the zone set's `portal=>device
//! mapping` (Halo 3, ODST) or the nearest door machine (Halo 2, Reach,
//! Halo 4) (Ares `visibility/visibility_portal_activation.cpp`).
//!
//! At BSP activation every portal is active
//! (`portal_activation_initialize_for_new_structure_bsp`). A door machine
//! then owns some door portals, and keeps them active only while it is not
//! at rest closed: `machine_update_occlusion` (Ares
//! `device_machines.cpp:342`, H3 MCC `0x18087DCF0`) sets them active while
//! the machine's position is not 0 (or it is moving toward a non-zero
//! position, which a still view never is). A door at rest at position 0
//! therefore closes its portals; a portal no machine owns stays open.
//!
//! Halo 2 also deactivates every `no-way` portal here, since its walk does
//! not test the flag (H2 MCC `0x57E5B0`).

use blam_tags::game::GameFamily;
use blam_tags::math::RealPoint3d;

use crate::scenario::scenario_constants::BspIndex;
use crate::structures::cluster_partitions::{sphere_intersects_cluster_portal, structure_clusters_in_sphere};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::visibility::visibility_collection::PortalGraph;

/// One bit per portal of the graph: set where open.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PortalActivity(pub Vec<u32>);

/// A placed machine, for the nearest-door rule (Halo 2, Reach, Halo 4).
#[derive(Debug, Clone, Default)]
pub struct MachineSphere {
    /// The id [`PortalActivity::from_devices`] passes to `position`: the
    /// placement's unique id.
    pub id: u32,
    /// The bounding sphere.
    pub center: RealPoint3d,
    pub radius: f32,
    /// The machine tag's `type` is `door`, or (Reach, Halo 4) its flags
    /// carry `is portal blocker`.
    pub door: bool,
    /// The cluster holding the machine's location; `None` outside the level,
    /// where the machine is in no cluster and owns no portal.
    pub cluster: Option<ClusterReference>,
}

/// The portals one door closes: from the zone set's `portal=>device mapping`
/// (Halo 3, ODST: the device's unique id and its portals), or one `door`
/// portal the nearest-door rule assigns at activation (Halo 2, Reach,
/// Halo 4: no id).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DoorPortals {
    pub bsp: BspIndex,
    pub portals: Vec<u16>,
    pub device_id: Option<u32>,
}

impl PortalActivity {
    /// Every portal open; Halo 2's `no-way` portals stay closed, as its
    /// activation leaves them.
    pub fn all_open(g: &PortalGraph) -> Self {
        let n = g.portal_count();
        let mut a = PortalActivity(vec![u32::MAX; n.div_ceil(32)]);
        if g.family == Some(GameFamily::Halo2) {
            for b in &g.bsps {
                for (p, portal) in b.portals.iter().enumerate() {
                    if portal.flags.no_way {
                        a.set(b.portal_base + p, false);
                    }
                }
            }
        }
        a
    }

    /// Door portals open as their devices' positions (`position` of a device
    /// id) leave them.
    ///
    /// - Halo 3, ODST: each `portal=>device mapping` association names its
    ///   device by unique id; `position` gives that device's position. For
    ///   a device that is not placed, return a non-zero position: a machine
    ///   that does not exist leaves its portals open.
    /// - Halo 2, Reach, Halo 4: each `door` portal is owned by the nearest
    ///   door machine (by distance from the portal's centroid) that sits in
    ///   the portal's back or front cluster, whose bounding sphere reaches
    ///   the centroid within the portal's radius, and that
    ///   `sphere_intersects_cluster_portal` accepts
    ///   (`visibility_portal_build_door_machine_mapping`, H2 MCC
    ///   `0x57DCB0`; `portal_activation_door_portal_search_for_doors`, Reach
    ///   360 `0x832AD470`, Halo 4 360 `0x82DD1660`).
    pub fn from_devices(g: &PortalGraph, position: &dyn Fn(u32) -> f32, machines: &[MachineSphere]) -> Self {
        let mut a = PortalActivity::all_open(g);
        match g.family {
            Some(GameFamily::Halo2 | GameFamily::Reach | GameFamily::Halo4) => {
                let classic_h2 = g.family == Some(GameFamily::Halo2);
                for (bsp, portal, machine) in nearest_door_portal_owners(g, machines, classic_h2, |m| (m.center, m.radius)) {
                    if let Some(i) = g.portal_flat_index(bsp, portal).filter(|&i| a.is_active(i)) {
                        a.set(i, position(machine) != 0.0);
                    }
                }
            }
            Some(GameFamily::Halo1 | GameFamily::Halo3) | None => {
                for door in &g.doors {
                    let Some(id) = door.device_id else { continue };
                    let open = position(id) != 0.0;
                    for &p in &door.portals {
                        if let Some(i) = g.portal_flat_index(door.bsp, p) {
                            a.set(i, open);
                        }
                    }
                }
            }
        }
        a
    }

    /// Whether the portal at flat index `i` is open
    /// (`portal_activation_portal_is_active`).
    pub fn is_active(&self, i: usize) -> bool {
        self.0.get(i / 32).is_some_and(|w| w & (1 << (i % 32)) != 0)
    }

    /// `portal_activation_set_portal_active`.
    pub fn set(&mut self, i: usize, active: bool) {
        if let Some(w) = self.0.get_mut(i / 32) {
            if active {
                *w |= 1 << (i % 32);
            } else {
                *w &= !(1 << (i % 32));
            }
        }
    }

    /// Whether a portal of a BSP is open.
    pub fn portal_is_active(&self, g: &PortalGraph, bsp: BspIndex, portal: u16) -> bool {
        g.portal_flat_index(bsp, portal).is_some_and(|i| self.is_active(i))
    }
}

/// Shared geometric ownership rule. In classic H2 the cluster list is
/// visited back then front, newest connection first (`0x57DCB0`,
/// `0x8673D0`, `0x8F3D20`).
/// `machines` is supplied in connection order when using that traversal.
pub(crate) fn nearest_door_portal_owners(
    g: &PortalGraph,
    machines: &[MachineSphere],
    classic_h2: bool,
    partition_sphere: impl Fn(&MachineSphere) -> (RealPoint3d, f32),
) -> Vec<(BspIndex, u16, u32)> {
    let clusters: Vec<_> = machines
        .iter()
        .map(|m| match m.cluster {
            Some(c) if m.door => {
                let (center, radius) = partition_sphere(m);
                structure_clusters_in_sphere(g, c, center, radius, 256)
            }
            _ => Vec::new(),
        })
        .collect();
    let mut owners = Vec::new();
    for door in &g.doors {
        let Some(b) = g.bsp(door.bsp) else { continue };
        for &p in &door.portals {
            let Some(portal) = b.portals.get(p as usize) else { continue };
            let sides = [
                ClusterReference { bsp: door.bsp, cluster: portal.back },
                ClusterReference { bsp: door.bsp, cluster: portal.front },
            ];
            let mut owner: Option<(u32, f32, usize)> = None;
            for (m, memberships) in machines.iter().zip(&clusters) {
                let Some(side) = sides.iter().position(|side| memberships.contains(side)) else { continue };
                let distance = m.center.distance_to(portal.centroid);
                if distance >= portal.radius + m.radius || !sphere_intersects_cluster_portal(portal, m.center, m.radius) {
                    continue;
                }
                if owner.is_none_or(|(_, d, previous_side)| distance < d || (classic_h2 && distance == d && side <= previous_side)) {
                    owner = Some((m.id, distance, side));
                }
            }
            if let Some((machine, _, _)) = owner {
                owners.push((door.bsp, p, machine));
            }
        }
    }
    owners
}
