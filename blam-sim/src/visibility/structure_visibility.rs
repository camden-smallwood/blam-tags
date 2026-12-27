//! What a structure BSP says about visibility, read once with the BSP
//! ([`StructureVisibility`]), and the join of the active BSPs into one graph
//! ([`portal_graph`]; Ares `visibility/visibility_collection.cpp`).
//!
//! Of the BSP the walk needs `clusters[]`, `cluster portals[]` with the
//! collision planes they lie on, `seam identifiers[]`, for Halo CE and Halo 2
//! the BSP's own PVS (`cluster data`), and for Reach the MOPP trees of its
//! instance groups and its super node tree.

use std::sync::Arc;

use blam_tags::game::{GameFamily, GameId};
use blam_tags::math::RealPlane3d;
use blam_tags::{TagBlock, TagFile, TagStruct};
use blam_tags_definitions::structures::structure_bsp_definitions::{
    ClusterPortal, ClusterPortalFlags, StructureCluster, StructureClusterFlags,
};
use blam_tags_definitions::structures::structure_seam_definitions::StructureSeamMapping;

use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_pvs::ZoneSetPvs;
use crate::structures::structure_instance_group_visibility_reach::InstanceGroupTree;
use crate::structures::structure_parts::StructurePartContext;
use crate::structures::structure_seams::{CollisionSeamEdges, SeamBspInput, SeamIdentifierInput, SeamMap};
use crate::structures::structure_super_nodes_reach::StructureSuperNodes;
use crate::tag_files::decode_block;
use crate::visibility::visibility_collection::{
    BspPortals, ClusterPortals, ClusterPvs, Portal, PortalFlags, PortalGraph, VisibilityRules,
};
use crate::visibility::visibility_portal_activation::DoorPortals;

/// Portals, clusters, Halo CE's and Halo 2's own PVS, seams and (Reach) the
/// MOPP trees of instance groups. A BSP does not know its index in the
/// scenario: `portals.index`, `portals.portal_base` and `seams.bsp` are set
/// when [`portal_graph`] joins the active BSPs.
#[derive(Clone, Debug, Default)]
pub struct StructureVisibility {
    pub portals: BspPortals,
    /// Halo 3 onward.
    pub seams: Option<SeamBspInput>,
    /// Halo 3 and ODST's authored collision edge mappings.
    pub collision_seam_edges: CollisionSeamEdges,
    /// Reach.
    pub group_tree: Option<Arc<InstanceGroupTree>>,
    /// What the reader could not use (out-of-range portal clusters, planes).
    pub warnings: Vec<String>,
}

impl StructureVisibility {
    pub fn read(root: &TagStruct<'_>, cx: &StructurePartContext<'_>) -> Self {
        let family = cx.rules.visibility.family;
        let mut out = StructureVisibility::default();
        let (clusters, _) = decode_block::<StructureCluster>(*root, "clusters", cx.game);
        out.read_portals(root, cx.game, clusters.len());
        let seam_indices = out.read_clusters(&clusters, family);
        match family {
            GameFamily::Halo1 | GameFamily::Halo2 => out.read_cluster_data(root),
            GameFamily::Halo3 | GameFamily::Reach | GameFamily::Halo4 => {
                out.portals.import_checksum = root.read_int_any("import info checksum")
                    .or_else(|| root.read_int_any("Checksum from Structure BSP")).map(|v| v as i32);
                out.seams = Some(read_seams(root, cx.game, seam_indices));
            }
        }
        if family == GameFamily::Reach {
            out.group_tree = Some(Arc::new(InstanceGroupTree::read(root)));
            out.portals.super_nodes = StructureSuperNodes::read(root).map(Arc::new);
        }
        if matches!(cx.game, GameId::Halo3 | GameId::Halo3Odst) {
            out.collision_seam_edges = CollisionSeamEdges::read(root);
        }
        out
    }

    fn read_portals(&mut self, root: &TagStruct<'_>, game: GameId, cluster_count: usize) {
        let (portals, _) = decode_block::<ClusterPortal>(*root, "cluster portals", game);
        let planes = collision_planes(root, game);
        for (pi, p) in portals.iter().enumerate() {
            let plane = usize::try_from(p.plane_index).ok().and_then(|i| planes.as_ref()?.element(i));
            if plane.is_none() {
                let count = planes.as_ref().map_or(0, TagBlock::len);
                self.warnings.push(format!("portal {pi}: plane {} out of {count} planes", p.plane_index));
            }
            let in_range = |c: i16| usize::try_from(c).is_ok_and(|c| c < cluster_count);
            if !in_range(p.back_cluster) || !in_range(p.front_cluster) {
                self.warnings.push(format!("portal {pi}: clusters {} / {} out of {cluster_count}", p.back_cluster, p.front_cluster));
            }
            self.portals.portals.push(Portal {
                back: p.back_cluster as u16,
                front: p.front_cluster as u16,
                plane: plane.map_or_else(RealPlane3d::default, |plane| plane.read_plane3d("plane")),
                vertices: p.vertices.iter().map(|v| v.point).collect(),
                flags: PortalFlags {
                    one_way: p.flags.contains(ClusterPortalFlags::OneWay),
                    door: p.flags.contains(ClusterPortalFlags::Door),
                    no_way: p.flags.contains(ClusterPortalFlags::NoWay),
                    one_way_reversed: p.flags.contains(ClusterPortalFlags::OneWayReversed),
                },
                centroid: p.centroid,
                radius: p.bounding_radius,
            });
        }
    }

    /// The seam slots of each cluster are given back.
    fn read_clusters(&mut self, clusters: &[StructureCluster], family: GameFamily) -> Vec<Vec<u8>> {
        let portal_count = self.portals.portals.len();
        let mut seam_indices = Vec::with_capacity(clusters.len());
        for (ci, c) in clusters.iter().enumerate() {
            let mut portals = Vec::new();
            for entry in &c.portal_indices {
                let i = entry.portal_index.or(entry.portal).unwrap_or(-1);
                match usize::try_from(i) {
                    Ok(i) if i < portal_count => portals.push(i as u16),
                    _ => self.warnings.push(format!("cluster {ci}: portal index {i} out of {portal_count}")),
                }
            }
            let own_sky = match family {
                GameFamily::Halo1 => c.sky.filter(|&s| s >= 0),
                GameFamily::Halo2 | GameFamily::Halo3 | GameFamily::Reach | GameFamily::Halo4 => {
                    c.scenario_sky_palette_index.map(i16::from).filter(|&s| s >= 0)
                }
            };
            let visible_sky = match family {
                GameFamily::Halo2 => c.scenario_visible_sky_index.map(i16::from).filter(|&s| s >= 0),
                GameFamily::Halo1 | GameFamily::Halo3 | GameFamily::Reach | GameFamily::Halo4 => own_sky,
            };
            self.portals.clusters.push(ClusterPortals {
                portals,
                door_portal: c.flags.is_some_and(|f| f.contains(StructureClusterFlags::DoorPortal)),
                mesh: c.mesh_index.and_then(|m| u16::try_from(m).ok()),
                attached_sky: own_sky,
                bsp_sky: own_sky,
                visible_sky,
                bounds: match (c.bounds_x, c.bounds_y, c.bounds_z) {
                    (Some(x), Some(y), Some(z)) => Some([x, y, z]),
                    _ => None,
                },
            });
            seam_indices.push(c.seam_indices.as_ref().map(|d| d.0.clone()).unwrap_or_default());
        }
        seam_indices
    }

    /// The root's `cluster data` is a data field, read as bytes: the generated
    /// root would decode the whole BSP.
    fn read_cluster_data(&mut self, root: &TagStruct<'_>) {
        let cluster_count = self.portals.clusters.len();
        let Some(data) = root.field("cluster data").and_then(|f| f.as_data()) else { return };
        self.portals.pvs = ClusterPvs::from_cluster_data(data, cluster_count);
        if self.portals.pvs.is_none() && !data.is_empty() {
            self.warnings.push(format!("cluster data of {} bytes fits no PVS of {cluster_count} clusters", data.len()));
        }
    }
}

fn read_seams(root: &TagStruct<'_>, game: GameId, cluster_seam_indices: Vec<Vec<u8>>) -> SeamBspInput {
    let (mappings, _) = decode_block::<StructureSeamMapping>(*root, "seam identifiers", game);
    SeamBspInput {
        bsp: BspIndex::default(),
        seams: mappings
            .iter()
            .map(|m| {
                let id = &m.seam_identifier;
                SeamIdentifierInput {
                    identifier: [id.seam_id0, id.seam_id1, id.seam_id2, id.seam_id3],
                    clusters: m.cluster_mappings.iter().map(|c| (c.cluster_index as u16, c.cluster_center)).collect(),
                }
            })
            .collect(),
        cluster_seam_indices,
    }
}

/// The planes a portal's `plane index` counts in: those of the BSP's
/// collision. Halo 3 onward takes `collision bsp` when that block holds
/// exactly one element and `large collision bsp` otherwise
/// (`structure_bsp_get_collision_bsp_or_large_mcc`, halo3.dll `0x18016A3DC`).
/// Only the few planes the portals name are read; the whole list is the
/// collision's.
fn collision_planes<'a>(root: &TagStruct<'a>, game: GameId) -> Option<TagBlock<'a>> {
    let block = |path: &str| root.field_path(path).and_then(|f| f.as_block());
    let collision = match game {
        GameId::HaloCe | GameId::Halo2 => block("collision bsp")?,
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => {
            block("resource interface/raw_resources[0]/raw_items/collision bsp")
                .filter(|b| b.len() == 1)
                .or_else(|| block("resource interface/raw_resources[0]/raw_items/large collision bsp"))?
        }
        GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => return None,
    };
    collision.element(0)?.field("planes")?.as_block()
}

/// Joins the active BSPs, the zone set's PVS and the seam tag. `pvs` must fit
/// the BSPs already (`scenario_zone_set_pvs_repair`): its audio clusters,
/// skies and door portals are taken as they are. `None` for a single BSP, and
/// in Halo CE and Halo 2, whose BSPs bring their own.
pub fn portal_graph(
    rules: &VisibilityRules,
    bsps: &[(BspIndex, &StructureVisibility)],
    pvs: Option<&Arc<ZoneSetPvs>>,
    seams: Option<&TagFile>,
) -> PortalGraph {
    let mut g = PortalGraph { family: Some(rules.family), ..PortalGraph::default() };
    let mut ordered = bsps.to_vec();
    ordered.sort_by_key(|(index, _)| *index);
    let mut seam_inputs = Vec::new();
    for (index, structure) in ordered {
        g.warnings.extend(structure.warnings.iter().map(|w| format!("bsp {index} {w}")));
        let portal_base = g.portal_count();
        g.bsps.push(BspPortals { index, portal_base, ..structure.portals.clone() });
        if let Some(seams) = &structure.seams {
            seam_inputs.push(SeamBspInput { bsp: index, ..seams.clone() });
        }
    }
    let identifiers = seams.map(|tag| seam_identifiers(&tag.root()));
    g.seams = SeamMap::build(&seam_inputs, identifiers.as_deref());
    if let Some(pvs) = pvs {
        g.set_audio(pvs.audio.clone());
        for (bsp, attached, visible) in &pvs.skies {
            g.set_skies(*bsp, attached, visible);
        }
        if rules.family == GameFamily::Halo3 {
            g.doors = pvs.door_portals();
        }
        g.zone_set_pvs = Some(pvs.clone());
    }
    match rules.family {
        // Halo CE has no door portals; Halo 3 and ODST list theirs with the
        // zone set's PVS.
        GameFamily::Halo1 | GameFamily::Halo3 => {}
        // The door portals the nearest-door rule assigns at activation.
        GameFamily::Halo2 | GameFamily::Reach | GameFamily::Halo4 => {
            for b in &g.bsps {
                for (p, portal) in b.portals.iter().enumerate() {
                    if portal.flags.door {
                        g.doors.push(DoorPortals { bsp: b.index, portals: vec![p as u16], device_id: None });
                    }
                }
            }
        }
    }
    g
}

/// The `stse` tag's identifier of each seam slot.
fn seam_identifiers(root: &TagStruct<'_>) -> Vec<[i32; 4]> {
    let ids = ["seam_id0", "seam_id1", "seam_id2", "seam_id3"];
    root.elements("seams")
        .iter()
        .map(|seam| seam.holder_of(ids[0]).map_or([0; 4], |id| ids.map(|name| id.int(name) as i32)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structures::structure_bsp_constants::ClusterReference;
    use blam_tags::math::RealPoint3d;

    fn portal(door: bool) -> Portal {
        Portal {
            back: 0,
            front: 1,
            plane: RealPlane3d::default(),
            vertices: Vec::new(),
            flags: PortalFlags { door, ..PortalFlags::default() },
            centroid: RealPoint3d::default(),
            radius: 1.0,
        }
    }

    fn structure(doors: &[bool]) -> StructureVisibility {
        StructureVisibility {
            portals: BspPortals {
                portals: doors.iter().map(|&door| portal(door)).collect(),
                clusters: vec![ClusterPortals::default(); 2],
                ..BspPortals::default()
            },
            warnings: vec!["portal 0: plane 9 out of 4 planes".into()],
            ..StructureVisibility::default()
        }
    }

    /// The join puts BSPs in index order whatever order they come in, numbers
    /// their portals one after the other and says which BSP a warning is
    /// about.
    #[test]
    fn a_join_numbers_bsps_and_portals_in_index_order() {
        let (low, high) = (structure(&[false, false]), structure(&[false]));
        let g = portal_graph(&VisibilityRules::HALO3, &[(4, &high), (1, &low)], None, None);
        let places: Vec<_> = g.bsps.iter().map(|b| (b.index, b.portal_base, b.portals.len())).collect();
        assert_eq!(places, [(1, 0, 2), (4, 2, 1)]);
        assert_eq!(g.portal_flat_index(4, 0), Some(2));
        assert_eq!(g.warnings, ["bsp 1 portal 0: plane 9 out of 4 planes", "bsp 4 portal 0: plane 9 out of 4 planes"]);
    }

    /// `door` portals are listed for the nearest-door rule; Halo 3 and ODST
    /// take theirs from the zone set's `portal=>device mapping` alone.
    #[test]
    fn door_flags_list_doors_only_where_the_nearest_machine_owns_them() {
        let bsp = structure(&[false, true]);
        for (rules, doors) in [
            (VisibilityRules::HALO1, 0),
            (VisibilityRules::HALO2, 1),
            (VisibilityRules::HALO3, 0),
            (VisibilityRules::ODST, 0),
            (VisibilityRules::REACH, 1),
            (VisibilityRules::HALO4, 1),
            (VisibilityRules::H2A, 1),
        ] {
            let g = portal_graph(&rules, &[(2, &bsp)], None, None);
            assert_eq!(g.doors.len(), doors, "{:?}", rules.family);
            assert!(g.doors.iter().all(|d| d.bsp == 2 && d.portals == [1] && d.device_id.is_none()));
        }
    }

    #[test]
    fn activation_keeps_halo2_no_way_portals_closed() {
        use crate::visibility::visibility_portal_activation::{MachineSphere, PortalActivity};

        let mut bsp = structure(&[true, true]);
        bsp.portals.portals[0].flags.no_way = true;
        let graph = portal_graph(&VisibilityRules::HALO2, &[(0, &bsp)], None, None);
        let door = MachineSphere {
            door: true,
            cluster: Some(ClusterReference { bsp: 0, cluster: 0 }),
            radius: 1.0,
            ..Default::default()
        };
        let closed = PortalActivity::from_devices(&graph, &|_| 0.0, std::slice::from_ref(&door));
        assert!(!closed.portal_is_active(&graph, 0, 1));
        let open = PortalActivity::from_devices(&graph, &|_| 1.0, &[door]);
        assert!(open.portal_is_active(&graph, 0, 1));
        assert!(!open.portal_is_active(&graph, 0, 0));
    }
}
