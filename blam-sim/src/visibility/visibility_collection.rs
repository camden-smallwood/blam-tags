//! The portal graph, the visible region, the starting-cluster rule and
//! instance fade (Ares `visibility/visibility_collection.cpp`). Owned by
//! package E-D.
//!
//! [`portal_graph_build`] reads, per active BSP, what the walk needs from the
//! structure BSP (`clusters[]`, `cluster portals[]`, `seam identifiers[]`,
//! and for Halo CE and Halo 2 the BSP's own PVS, `cluster data`), resolves
//! each portal's `plane index` into the BSP's collision planes, and adds the
//! seams, the zone set's audio clusters and its door portals. The walk itself
//! is in [`crate::visibility::visibility_portal_traversal`] (Halo 2 onward)
//! and [`crate::visibility::visibility_portal_traversal_halo1`] (Halo CE).

use blam_tags::TagFile;
use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::{RealBounds, RealPlane3d, RealPoint3d};
use blam_tags_definitions::structures::structure_bsp_definitions::{
    ClusterPortal, ClusterPortalFlags, StructureCluster, StructureClusterFlags,
};
use blam_tags_definitions::structures::structure_seam_definitions::{StructureSeam, StructureSeamMapping};

use crate::physics::collisions::LeafLocator;
use crate::scenario::scenario::ScenarioModel;
use crate::scenario::scenario_constants::{BspIndex, BspMask, ZoneSetIndex};
use blam_tags::game::GameFamily;
use crate::scenario::scenario_pvs::{StoredZoneSetPvs, stored_zone_set_pvs};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_seams::{SeamBspInput, SeamIdentifierInput, SeamMap};
use crate::tag_files::decode_block;
use crate::visibility::visibility_portal_activation::DoorPortals;
use crate::visibility::visibility_projections_and_volumes::VisibilityVolume;

/// Every active BSP's portals, the seams between them, audio clusters and
/// doors.
#[derive(Debug, Clone, Default)]
pub struct PortalGraph {
    pub bsps: Vec<BspPortals>,
    pub seams: SeamMap,
    pub audio: AudioClusters,
    pub doors: Vec<DoorPortals>,
    /// The family whose rules built the graph; `None` for a graph built by
    /// hand.
    pub family: Option<GameFamily>,
    /// The zone set's PVS rows across its BSPs (Halo 3 onward), when stored.
    pub zone_set_pvs: Option<ZoneSetPvsRows>,
    /// What the build could not use (out-of-range portal clusters, planes).
    pub warnings: Vec<String>,
}

impl PortalGraph {
    /// The BSP with scenario index `bsp`.
    pub fn bsp(&self, bsp: BspIndex) -> Option<&BspPortals> {
        self.bsps.iter().find(|b| b.index == bsp)
    }

    /// The BSPs of the graph.
    pub fn mask(&self) -> BspMask {
        self.bsps.iter().fold(BspMask::EMPTY, |m, b| m.with(b.index))
    }

    /// The total portal count: [`crate::visibility::visibility_portal_activation::PortalActivity`]
    /// keeps one bit for each.
    pub fn portal_count(&self) -> usize {
        self.bsps.iter().map(|b| b.portals.len()).sum()
    }

    /// The cluster's sky: Halo CE the cluster's `sky`, Halo 2 its `scenario
    /// visible sky index`, Halo 3 to Reach the zone set's visible sky index
    /// (or the cluster's `scenario sky index` where no PVS is stored); Halo 4
    /// keeps no sky per cluster (`None`: the BSP's default sky).
    pub fn visible_sky(&self, c: ClusterReference) -> Option<i16> {
        self.bsp(c.bsp)?.clusters.get(c.cluster as usize)?.visible_sky
    }

    /// The sky object's clusters: those whose attached sky index is `sky`
    /// (Ares `scenario_sky.cpp:144`).
    pub fn clusters_attached_to_sky(&self, sky: i16) -> Vec<ClusterReference> {
        let mut out = Vec::new();
        for b in &self.bsps {
            for (c, cluster) in b.clusters.iter().enumerate() {
                if cluster.attached_sky == Some(sky) {
                    out.push(ClusterReference { bsp: b.index, cluster: c as u16 });
                }
            }
        }
        out
    }

    /// Whether `to` is in `from`'s stored PVS row: the BSP's `cluster data`
    /// (Halo CE, Halo 2) or the zone set's rows (Halo 3 onward), doors open
    /// or closed. `None` where no PVS is stored.
    pub fn pvs_test(&self, from: ClusterReference, to: ClusterReference, doors_closed: bool) -> Option<bool> {
        if let Some(rows) = &self.zone_set_pvs {
            return rows.test(from, to, doors_closed);
        }
        if from.bsp != to.bsp {
            return Some(false);
        }
        self.bsp(from.bsp)?.pvs.as_ref()?.test(from.cluster, to.cluster, doors_closed)
    }

    /// Every cluster of `from`'s stored PVS row (doors open).
    pub fn pvs_row(&self, from: ClusterReference) -> Option<Vec<ClusterReference>> {
        let mut out = Vec::new();
        for b in &self.bsps {
            for c in 0..b.clusters.len() as u16 {
                let to = ClusterReference { bsp: b.index, cluster: c };
                if self.pvs_test(from, to, false)? {
                    out.push(to);
                }
            }
        }
        Some(out)
    }

    /// The flat index of a portal in [`crate::visibility::visibility_portal_activation::PortalActivity`].
    pub fn portal_flat_index(&self, bsp: BspIndex, portal: u16) -> Option<usize> {
        let b = self.bsp(bsp)?;
        ((portal as usize) < b.portals.len()).then_some(b.portal_base + portal as usize)
    }

    /// The audio arrays to use: stored, or rebuilt by
    /// [`crate::scenario::scenario_pvs::scenario_zone_set_pvs_repair`].
    pub fn set_audio(&mut self, audio: AudioClusters) {
        self.audio = audio;
    }

    /// Attached and visible skies per cluster, from the zone set's PVS.
    pub fn set_skies(&mut self, bsp: BspIndex, attached: &[Option<i16>], visible: &[Option<i16>]) {
        if let Some(b) = self.bsps.iter_mut().find(|b| b.index == bsp) {
            for (c, cluster) in b.clusters.iter_mut().enumerate() {
                if let Some(&a) = attached.get(c) {
                    cluster.attached_sky = a;
                }
                if let Some(&v) = visible.get(c) {
                    cluster.visible_sky = v;
                }
            }
        }
    }
}

/// One BSP's portals.
#[derive(Debug, Clone, Default)]
pub struct BspPortals {
    /// The BSP's index in the scenario.
    pub index: BspIndex,
    pub portals: Vec<Portal>,
    pub clusters: Vec<ClusterPortals>,
    /// Halo CE and Halo 2: the BSP's own PVS (`cluster data`).
    pub pvs: Option<ClusterPvs>,
    /// The BSP's `import info checksum` (Halo 3 onward), for the stale-PVS
    /// test.
    pub import_checksum: Option<i32>,
    /// The flat index of the BSP's first portal in the graph.
    pub portal_base: usize,
}

/// What the walk needs of one cluster.
#[derive(Debug, Clone, Default)]
pub struct ClusterPortals {
    /// Indices into the BSP's `portals`.
    pub portals: Vec<u16>,
    /// The cluster's `door portal` flag (Halo 2 onward): its PVS depends on
    /// doors.
    pub door_portal: bool,
    /// Halo 3 onward: the cluster's `mesh index`; a cluster without one
    /// draws nothing.
    pub mesh: Option<u16>,
    /// The cluster's stored `scenario sky index` (Halo 2 to Reach) or `sky`
    /// (Halo CE); the zone set's attached sky once set.
    pub attached_sky: Option<i16>,
    /// The structure BSP's own sky for the cluster, as read (`scenario sky
    /// index`; Halo CE `sky`). The zone set's stored PVS overwrites
    /// [`Self::attached_sky`]; this stays, so a stale PVS is rebuilt from
    /// the BSP and not from the stale arrays (tool `0x14098F620`).
    pub bsp_sky: Option<i16>,
    /// The sky the camera sees from this cluster (see
    /// [`PortalGraph::visible_sky`]).
    pub visible_sky: Option<i16>,
    /// The cluster's bounds (Halo 2 onward); Halo CE has none at cluster
    /// level.
    pub bounds: Option<[RealBounds; 3]>,
}

/// A BSP's own PVS: one bit row per cluster, `(count + 31) / 32` words a
/// row, the words little-endian (Halo CE `structure_bsp_get_cluster_pvs`,
/// MCC `0x8915D0`; Halo 2 `0x4C3980`). Halo 2 stores a second, doors-closed
/// set after the first when the data is twice the size (`0x4C3860`).
#[derive(Debug, Clone, Default)]
pub struct ClusterPvs {
    pub cluster_count: usize,
    pub rows: Vec<u32>,
    pub doors_closed: Option<Vec<u32>>,
}

impl ClusterPvs {
    /// The PVS of `data`, or `None` when its size is neither one nor two
    /// sets of rows.
    pub fn from_cluster_data(data: &[u8], cluster_count: usize) -> Option<ClusterPvs> {
        let words = cluster_count.div_ceil(32);
        let set = cluster_count * words * 4;
        if set == 0 || (data.len() != set && data.len() != 2 * set) {
            return None;
        }
        let read = |bytes: &[u8]| bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect::<Vec<_>>();
        Some(ClusterPvs {
            cluster_count,
            rows: read(&data[..set]),
            doors_closed: (data.len() == 2 * set).then(|| read(&data[set..])),
        })
    }

    pub fn test(&self, from: u16, to: u16, doors_closed: bool) -> Option<bool> {
        let words = self.cluster_count.div_ceil(32);
        let (from, to) = (from as usize, to as usize);
        if from >= self.cluster_count || to >= self.cluster_count {
            return None;
        }
        let rows = if doors_closed { self.doors_closed.as_ref().unwrap_or(&self.rows) } else { &self.rows };
        Some(rows[from * words + to / 32] & (1 << (to % 32)) != 0)
    }
}

/// A zone set's PVS rows (Halo 3 onward): per BSP of the set, per cluster,
/// one bit vector per BSP of the set (`structure bsp pvs[]/cluster pvs[]`).
#[derive(Debug, Clone, Default)]
pub struct ZoneSetPvsRows {
    /// The set's BSPs in index order: row bit vectors follow this order.
    pub bsps: Vec<BspIndex>,
    /// `[bsp of the set][cluster][bsp of the set]` → words.
    pub open: Vec<Vec<Vec<Vec<u32>>>>,
    pub closed: Vec<Vec<Vec<Vec<u32>>>>,
}

impl ZoneSetPvsRows {
    pub fn test(&self, from: ClusterReference, to: ClusterReference, doors_closed: bool) -> Option<bool> {
        let fi = self.bsps.iter().position(|&b| b == from.bsp)?;
        let ti = self.bsps.iter().position(|&b| b == to.bsp)?;
        let rows = if doors_closed && !self.closed.is_empty() { &self.closed } else { &self.open };
        let words = rows.get(fi)?.get(from.cluster as usize)?.get(ti)?;
        let word = words.get(to.cluster as usize / 32)?;
        Some(word & (1 << (to.cluster % 32)) != 0)
    }
}

/// The audio clusters (Halo 3, ODST), per BSP of the graph: a cluster is an
/// audio cluster when a scenario `cutscene flags[]` element named
/// `audio_cluster…` lies in it; its neighbours are the audio clusters across
/// its portals (tool `0x14098E0A0`).
#[derive(Debug, Clone, Default)]
pub struct AudioClusters {
    pub bsps: Vec<BspAudioClusters>,
}

#[derive(Debug, Clone, Default)]
pub struct BspAudioClusters {
    pub bsp: BspIndex,
    /// `cluster audio bitvector`.
    pub bits: Vec<u32>,
    /// `cluster audio cluster neighbors[]`, per cluster.
    pub neighbors: Vec<Vec<u8>>,
}

impl AudioClusters {
    /// Whether `c` is an audio cluster. A cluster past the stored vector's
    /// end is not one: the game reads past the end there (5-h3 §A1), which a
    /// port can't reproduce.
    pub fn is_audio(&self, c: ClusterReference) -> bool {
        self.bsps
            .iter()
            .find(|b| b.bsp == c.bsp)
            .and_then(|b| b.bits.get(c.cluster as usize / 32))
            .is_some_and(|w| w & (1 << (c.cluster % 32)) != 0)
    }

    /// `scenario_pvs_audio_cluster_neighbors_get`.
    pub fn neighbors(&self, c: ClusterReference) -> &[u8] {
        self.bsps
            .iter()
            .find(|b| b.bsp == c.bsp)
            .and_then(|b| b.neighbors.get(c.cluster as usize))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}

/// A portal between two clusters.
#[derive(Debug, Clone)]
pub struct Portal {
    pub back: u16,
    pub front: u16,
    pub plane: RealPlane3d,
    pub vertices: Vec<RealPoint3d>,
    pub flags: PortalFlags,
    pub centroid: RealPoint3d,
    pub radius: f32,
}

/// A portal's flags, by option name.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PortalFlags {
    pub one_way: bool,
    pub door: bool,
    pub no_way: bool,
    pub one_way_reversed: bool,
}

/// The cluster the camera was last in, for the starting-cluster rule.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CameraClusterState {
    pub last: Option<ClusterReference>,
}

/// What the portal walk reached.
#[derive(Debug, Clone, Default)]
pub struct VisibilityRegion {
    /// In the order the walk reached them (the engine sorts only a lookup
    /// table, not the list).
    pub clusters: Vec<VisibleCluster>,
    pub volumes: Vec<VisibilityVolume>,
    /// A family limit was reached: the region is incomplete.
    pub overflowed: bool,
}

impl VisibilityRegion {
    pub fn contains(&self, c: ClusterReference) -> bool {
        self.clusters.iter().any(|v| v.cluster == c)
    }

    /// The volumes a cluster is seen through.
    pub fn cluster_volumes(&self, v: &VisibleCluster) -> &[VisibilityVolume] {
        let start = v.first_volume as usize;
        let end = (start + v.volume_count as usize).min(self.volumes.len());
        self.volumes.get(start..end).unwrap_or(&[])
    }

    /// Whether a sphere is seen through any volume of the cluster
    /// (`visibility_region_test_sphere`).
    pub fn test_sphere(&self, c: ClusterReference, center: RealPoint3d, radius: f32) -> bool {
        use crate::visibility::visibility_projections_and_volumes::{SphereTest, visibility_volume_test_sphere};
        self.clusters.iter().filter(|v| v.cluster == c).any(|v| {
            self.cluster_volumes(v).iter().any(|vol| visibility_volume_test_sphere(vol, center, radius) != SphereTest::Outside)
        })
    }
}

/// One visible cluster and the range of the region's volumes it is seen
/// through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisibleCluster {
    pub cluster: ClusterReference,
    pub first_volume: u16,
    pub volume_count: u16,
}

/// How seams are walked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeamMode {
    /// Halo 3, ODST: a working portal reaching a cluster is copied to the
    /// clusters across its seams.
    CopyToMatched,
    /// Reach, Halo 4: the walk runs over root clusters, each holding the
    /// portals of its whole seam-connected set.
    RootCluster,
}

/// A family's traversal limits (each overflow is logged by the game and
/// truncates the walk).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TraversalLimits {
    /// Working portals ever pushed (`MAXIMUM_WORKING_PORTALS`).
    pub working_portals: usize,
    /// The ring queue's size; it holds one fewer.
    pub queue: usize,
    /// The working portals' 2-D point pool.
    pub points: usize,
    /// Points a hull may hold; a push needs this many free in the pool.
    pub points_per_hull: usize,
    /// Portals transformed per projection.
    pub transformed_portals: usize,
    /// Clusters in a region.
    pub region_clusters: usize,
    /// Volumes in a region.
    pub volumes: usize,
}

impl TraversalLimits {
    /// The limits of a family's walk:
    /// - Halo 3, ODST: 256 working portals, 5,120 points, 128 a hull, 512
    ///   transformed portals, 128 clusters, 512 volumes (H3 MCC asm at
    ///   `0x18025487C`; ODST `0x14082CEA0`; Ares).
    /// - Reach and Halo 4: the same walk with 75 clusters and 256 volumes
    ///   (Reach 360 `0x8304AB40`; Halo 4 MCC `0x140754E40`).
    /// - Halo 2: 1,024 working portals and queue, 20,480 points, 64 a
    ///   polygon, 512 transformed portals, 128 clusters, 512 volumes (MCC
    ///   `0x679DB0`).
    /// - Halo CE: 128 rendered clusters, 256 hull points (MCC `0x896530`);
    ///   the depth-first walk has no queue.
    pub fn for_family(family: GameFamily) -> Self {
        match family {
            GameFamily::Halo1 => TraversalLimits {
                working_portals: usize::MAX,
                queue: usize::MAX,
                points: usize::MAX,
                points_per_hull: 256,
                transformed_portals: usize::MAX,
                region_clusters: 128,
                volumes: 128,
            },
            GameFamily::Halo2 => TraversalLimits {
                working_portals: 1024,
                queue: 1024,
                points: 20480,
                points_per_hull: 64,
                transformed_portals: 512,
                region_clusters: 128,
                volumes: 512,
            },
            GameFamily::Halo3 => TraversalLimits {
                working_portals: 256,
                queue: 256,
                points: 5120,
                points_per_hull: 128,
                transformed_portals: 512,
                region_clusters: 128,
                volumes: 512,
            },
            GameFamily::Reach | GameFamily::Halo4 => TraversalLimits {
                working_portals: 256,
                queue: 256,
                points: 5120,
                points_per_hull: 128,
                transformed_portals: 512,
                region_clusters: 75,
                volumes: 256,
            },
        }
    }
}

/// A family's rules for the portal walk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisibilityRules {
    pub family: GameFamily,
    pub limits: TraversalLimits,
    pub seams: SeamMode,
    pub audio: bool,
    /// 6, or 4 (Reach).
    pub instance_volume_planes: u8,
}

impl VisibilityRules {
    /// The game's rules for a family. Halo 3 and ODST walk audio clusters
    /// and copy across seams; Reach and Halo 4 walk root clusters. Reach
    /// tests instance groups against a volume's first 4 planes
    /// (`g_visibility_frustum_plane_count`, 5-reach §A4); Halo 4 against
    /// all 6 (5-h4 §A.4).
    pub fn for_family(family: GameFamily) -> Self {
        VisibilityRules {
            family,
            limits: TraversalLimits::for_family(family),
            seams: match family {
                GameFamily::Reach | GameFamily::Halo4 => SeamMode::RootCluster,
                _ => SeamMode::CopyToMatched,
            },
            audio: family == GameFamily::Halo3,
            instance_volume_planes: if family == GameFamily::Reach { 4 } else { 6 },
        }
    }
}

/// The portal graph of zone set `zone_set`'s BSPs: each BSP's index, root
/// struct and collision planes. The zone set's stored PVS (audio clusters,
/// skies, door portals) comes from `scenario`'s; where it is stale the
/// arrays are rebuilt by
/// [`crate::scenario::scenario_pvs::scenario_zone_set_pvs_repair`].
pub fn portal_graph_build(
    family: GameFamily,
    bsps: &[(BspIndex, TagStruct<'_>, &[RealPlane3d])],
    scenario: &ScenarioModel,
    zone_set: ZoneSetIndex,
    seams: Option<&TagFile>,
) -> PortalGraph {
    let game = scenario.game;
    debug_assert_eq!(game.family(), Some(family));
    let pvs = stored_zone_set_pvs(scenario, zone_set);
    let mut g = portal_graph_build_with(game, bsps, pvs.as_ref(), seams);
    if pvs.is_some() {
        crate::scenario::scenario_pvs::scenario_zone_set_pvs_repair(scenario, zone_set, &g).apply(&mut g);
    }
    g
}

/// [`portal_graph_build`] with the zone set's stored PVS given directly (as
/// read by [`crate::scenario::scenario_pvs::zone_set_pvs_read`]) and the
/// stored audio arrays and skies used as they are.
pub fn portal_graph_build_with(
    game: GameId,
    bsps: &[(BspIndex, TagStruct<'_>, &[RealPlane3d])],
    pvs: Option<&StoredZoneSetPvs>,
    seams: Option<&TagFile>,
) -> PortalGraph {
    let family = game.family();
    let mut g = PortalGraph { family, ..PortalGraph::default() };
    let mut seam_inputs = Vec::new();
    let mut ordered: Vec<&(BspIndex, TagStruct<'_>, &[RealPlane3d])> = bsps.iter().collect();
    ordered.sort_by_key(|(i, _, _)| *i);
    for (index, root, planes) in ordered {
        let (b, seam) = read_bsp_portals(game, *index, *root, planes, &mut g.warnings);
        let mut b = b;
        b.portal_base = g.portal_count();
        g.bsps.push(b);
        if let Some(seam) = seam {
            seam_inputs.push(seam);
        }
    }
    let stse = seams.map(|t| {
        let (seams, _) = decode_block::<StructureSeam>(t.root(), "seams", game);
        seams
            .iter()
            .map(|s| {
                let id = &s.seam_identifier;
                [id.seam_id0, id.seam_id1, id.seam_id2, id.seam_id3]
            })
            .collect::<Vec<_>>()
    });
    g.seams = SeamMap::build(&seam_inputs, stse.as_deref());
    if let Some(pvs) = pvs {
        pvs.apply_stored(&mut g);
    }
    if family == Some(GameFamily::Halo2) || family == Some(GameFamily::Reach) || family == Some(GameFamily::Halo4) {
        // The door portals the nearest-door rule assigns at activation.
        for b in &g.bsps {
            for (p, portal) in b.portals.iter().enumerate() {
                if portal.flags.door {
                    g.doors.push(DoorPortals { bsp: b.index, portals: vec![p as u16], device_id: None });
                }
            }
        }
    }
    g
}

/// One BSP's clusters and portals, and its seam data (Halo 3 onward).
fn read_bsp_portals(
    game: GameId,
    index: BspIndex,
    root: TagStruct<'_>,
    planes: &[RealPlane3d],
    warnings: &mut Vec<String>,
) -> (BspPortals, Option<SeamBspInput>) {
    let family = game.family();
    let (clusters, _) = decode_block::<StructureCluster>(root, "clusters", game);
    let (portals, _) = decode_block::<ClusterPortal>(root, "cluster portals", game);
    let cluster_count = clusters.len();
    let mut out = BspPortals { index, ..BspPortals::default() };
    for (pi, p) in portals.iter().enumerate() {
        let plane = match usize::try_from(p.plane_index).ok().and_then(|i| planes.get(i)) {
            Some(plane) => *plane,
            None => {
                warnings.push(format!("bsp {index} portal {pi}: plane {} out of {} planes", p.plane_index, planes.len()));
                RealPlane3d::default()
            }
        };
        let in_range = |c: i16| usize::try_from(c).is_ok_and(|c| c < cluster_count);
        if !in_range(p.back_cluster) || !in_range(p.front_cluster) {
            warnings.push(format!("bsp {index} portal {pi}: clusters {} / {} out of {cluster_count}", p.back_cluster, p.front_cluster));
        }
        out.portals.push(Portal {
            back: p.back_cluster as u16,
            front: p.front_cluster as u16,
            plane,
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
    let portal_count = out.portals.len();
    let mut seam_indices = Vec::with_capacity(cluster_count);
    for (ci, c) in clusters.iter().enumerate() {
        let mut list = Vec::new();
        for entry in &c.portal_indices {
            let i = entry.portal_index.or(entry.portal).unwrap_or(-1);
            match usize::try_from(i) {
                Ok(i) if i < portal_count => list.push(i as u16),
                _ => warnings.push(format!("bsp {index} cluster {ci}: portal index {i} out of {portal_count}")),
            }
        }
        let attached_sky = match family {
            Some(GameFamily::Halo1) => c.sky.filter(|&s| s >= 0),
            _ => c.scenario_sky_palette_index.map(i16::from).filter(|&s| s >= 0),
        };
        let visible_sky = match family {
            Some(GameFamily::Halo2) => c.scenario_visible_sky_index.map(i16::from).filter(|&s| s >= 0),
            _ => attached_sky,
        };
        out.clusters.push(ClusterPortals {
            portals: list,
            door_portal: c.flags.is_some_and(|f| f.contains(StructureClusterFlags::DoorPortal)),
            mesh: c.mesh_index.and_then(|m| u16::try_from(m).ok()),
            attached_sky,
            bsp_sky: attached_sky,
            visible_sky,
            bounds: match (c.bounds_x, c.bounds_y, c.bounds_z) {
                (Some(x), Some(y), Some(z)) => Some([x, y, z]),
                _ => None,
            },
        });
        seam_indices.push(c.seam_indices.as_ref().map(|d| d.0.clone()).unwrap_or_default());
    }
    if matches!(family, Some(GameFamily::Halo1 | GameFamily::Halo2)) {
        // The root's `cluster data` is a data field: read it as bytes (the
        // generated root would decode the whole BSP).
        if let Some(data) = root.field("cluster data").and_then(|f| f.as_data()) {
            out.pvs = ClusterPvs::from_cluster_data(data, cluster_count);
            if out.pvs.is_none() && !data.is_empty() {
                warnings.push(format!("bsp {index}: cluster data of {} bytes fits no PVS of {cluster_count} clusters", data.len()));
            }
        }
        return (out, None);
    }
    out.import_checksum = root.read_int_any("import info checksum").map(|v| v as i32);
    let (mappings, _) = decode_block::<StructureSeamMapping>(root, "seam identifiers", game);
    let seam = SeamBspInput {
        bsp: index,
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
        cluster_seam_indices: seam_indices,
    };
    (out, Some(seam))
}

/// The cluster the walk starts from. Halo CE and Halo 2: `None` before the
/// camera has been in any leaf.
///
/// The camera's point is located in the active BSPs (the first BSP in index
/// order with a leaf wins). Inside, that cluster is remembered. Outside:
/// - Halo CE and Halo 2 keep the last cluster (`structure_visibility_find_camera`,
///   CE MCC `0x896040`; `render_structure_find_camera`, H2 MCC `0x69FC10`),
///   so before any leaf there is none and nothing draws;
/// - Halo 3 onward (`c_world_view::get_starting_cluster`, H3 MCC
///   `0x180279938`, ODST `0x140919E50`, Reach `0x140839230`, Halo 4 360
///   `0x829CE878`) take the remembered BSP if it is still active, else the
///   first active BSP, and clamp the remembered cluster to its count. A
///   fresh Halo 3, ODST or Reach view remembers 0xFFFF (Reach: the
///   `c_world_view` constructor, MCC tag_test `sub_140839220`, X360
///   `c_world_view::c_world_view` → `cluster_reference_invalidate`), so it
///   starts from that BSP's last cluster; a fresh Halo 4 view starts from
///   cluster 0 (not re-read).
pub fn starting_cluster(
    loc: &dyn LeafLocator,
    g: &PortalGraph,
    active: BspMask,
    eye: RealPoint3d,
    st: &mut CameraClusterState,
) -> Option<ClusterReference> {
    if let Some(c) = loc.cluster_at(active, eye) {
        st.last = Some(c);
        return Some(c);
    }
    let family = g.family.unwrap_or(GameFamily::Halo3);
    match family {
        GameFamily::Halo1 | GameFamily::Halo2 => st.last,
        _ => {
            let pick = |b: &BspPortals, stored: usize| {
                let count = b.clusters.len();
                (count > 0).then(|| ClusterReference { bsp: b.index, cluster: stored.min(count - 1) as u16 })
            };
            match st.last {
                Some(last) => {
                    let b = g.bsp(last.bsp).filter(|_| active.contains(last.bsp)).or_else(|| first_active(g, active))?;
                    pick(b, last.cluster as usize)
                }
                None => {
                    let b = first_active(g, active)?;
                    pick(b, if family == GameFamily::Halo4 { 0 } else { 0xFFFF })
                }
            }
        }
    }
}

fn first_active(g: &PortalGraph, active: BspMask) -> Option<&BspPortals> {
    let mut bsps: Vec<&BspPortals> = g.bsps.iter().filter(|b| active.contains(b.index)).collect();
    bsps.sort_by_key(|b| b.index);
    bsps.first().copied()
}

/// The engine's default instance fade, start and end in pixels
/// (H3 MCC `0x1808A2F64` / `0x1808A2F68`).
pub const DEFAULT_INSTANCE_FADE_PIXELS: (i16, i16) = (36, 30);

/// The start and end pixels an instance fades between (the choice
/// [`instance_fade`] makes): the engine's default, else the BSP's `default
/// instance fade` when its start is above 0 and above its end, else the
/// instance's own when its start is above 0 and at least its end.
pub fn instance_fade_pixels(bsp_default: (i16, i16), own: (i16, i16)) -> (i16, i16) {
    let mut range = DEFAULT_INSTANCE_FADE_PIXELS;
    if bsp_default.0 > 0 && bsp_default.0 > bsp_default.1 {
        range = bsp_default;
    }
    if own.0 > 0 && own.0 >= own.1 {
        range = own;
    }
    range
}

/// An instance's fade, 0 to 1, at a projected diameter of `px_diameter`
/// pixels, from its own fade range or its BSP's (36/30 px by default).
///
/// The BSP's `default instance fade` replaces the engine's when its start is
/// above 0 and above its end; the instance's own replaces that when its
/// start is above 0 and at least its end. The fade is then
/// `(diameter − end) / (start − end)`, clamped (Halo 3 and ODST, H3 MCC
/// `0x180250E14`).
pub fn instance_fade(px_diameter: f32, bsp_default: (i16, i16), own: (i16, i16)) -> f32 {
    let (start, end) = instance_fade_pixels(bsp_default, own);
    let (start, end) = (f32::from(start), f32::from(end));
    if start <= end {
        return if px_diameter >= start { 1.0 } else { 0.0 };
    }
    ((px_diameter - end) / (start - end)).clamp(0.0, 1.0)
}

/// Reach's and Halo 4's instance fade by distance: 1 nearer than the
/// instance's `imposter transition complete distance` (times `scale`, the
/// LOD and field-of-view scale) less a band of `min(0.15 · D, 3)`, falling
/// to 0 at that distance (`compute_alpha_fade_from_distance`, Reach MCC
/// `0x140364CF0`; Halo 4 MCC `0x14077E7D0`).
pub fn instance_fade_by_distance(distance: f32, transition_distance: f32, scale: f32) -> f32 {
    let d = transition_distance * scale;
    let band = (0.15 * d).min(3.0) + 1.0e-4;
    ((d - distance) / band).clamp(0.0, 1.0)
}


// ---- Instance fades as the renderer applies them (from Baboon's next/scene/instance.rs) ----

use blam_tags::math::matrix_math::transform_point;
use blam_tags::math::real_math::{length, minus as sub, BoundingSphere};
use crate::render::render_view::View;

/// A fade by distance from the camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DistanceFade {
    /// Reach and Halo 4 instances: full until `complete − band`, nothing at
    /// `complete`, with band `min(0.15·complete, 3) + 1e-4`
    /// (`compute_alpha_fade_from_distance`, Reach MCC `0x140364CF0`,
    /// 5-reach-visibility-sapien §A4; Halo 4 `visibility_instance_fade_or_imposter_r4`
    /// `0x14077E0F0`, 5-h4-visibility-sapien §A.4). `complete` is the
    /// instance's `imposter transition complete distance` as the engine
    /// rebuilds it. `lod`: the throttle's modifier as MCC applies it
    /// ([`collection_lod_scale`]); `complete` is multiplied by
    /// `lod / collection_lod_scale(view)` before the band is taken
    /// (`fade(d, D, 0.15, 3, s)` = clamp((D·s − d)/(min(0.15·D·s, 3) + 1e-4))).
    /// `None` takes `s` = 1 (the rule without a view's LOD).
    Transition { complete: f32, lod: Option<f32> },
    /// Full at `begin`, nothing from `disappear`, by world distance.
    Linear { begin: f32, disappear: f32 },
    /// Halo 3 and ODST objects: the [`Self::Linear`] rule over
    /// [`center_lod_distance`]
    /// (`visibility_render_objects_compute_lod_transparency`, Ares
    /// `visibility/visibility_render_objects.cpp:299`).
    CenterLod { begin: f32, disappear: f32 },
    /// The [`Self::Linear`] rule over the distance from `center` rather than
    /// from the drawn sphere's centre: Halo 3's decal systems, measured from
    /// the system's centre, its primary collision's point
    /// (`c_decal_system::get_distance_fade`, MCC halo3.dll `0x1801C1B54`
    /// reading the point `c_decal_system::collide` stores at +0x44,
    /// `0x1801C13E2`; Ares `decals.cpp:2931`).
    LinearFrom { center: [f32; 3], begin: f32, disappear: f32 },
    /// Halo 3 decorator blocks: whole up to
    /// `(1 − early_cull)(S·end + radius)` from the eye, nothing past it,
    /// `S` the view's decorator distance scale (throttle, fov and
    /// resolution; `decorators::decorator_draw::decorator_cull_distance`,
    /// `c_structure_renderer::render_decorators`, MCC `0x18027F8B4`).
    Halo3Decorator { end: f32, radius: f32, early_cull: f32 },
    /// Reach objects: the `Linear` rule over the object's LOD distance
    /// `max(0, |centre − eye| − radius) · collection_lod_scale(view)`
    /// (`sub_18014E9E0` M haloreach.dll, the camera collection's LOD at
    /// +12; [`collection_lod_scale`]), the centre and radius the object's
    /// own bounding sphere, whatever part is drawn.
    /// `imposter`: the hand-over to the object's imposter, which takes the
    /// model to 0 past it ([`ReachImposterSwap::model`](crate::render::render_objects_reach::ReachImposterSwap::model)).
    ObjectLod { center: [f32; 3], radius: f32, begin: f32, disappear: f32, imposter: crate::render::render_objects_reach::ReachImposterSwap },
    /// A Reach object's part flagged `draw cull distance medium` or
    /// `close`: [`Self::ObjectLod`]'s alpha, 0 where a detail alpha it is
    /// flagged for stores a 0 byte
    /// ([`reach_detail_part_draws`](crate::render::render_objects_reach::reach_detail_part_draws));
    /// `midrange` and `close` the object's detail distances, `cull` the
    /// part's flags.
    ObjectDetail { center: [f32; 3], radius: f32, begin: f32, disappear: f32, midrange: f32, close: f32, cull: crate::models::models::DetailCull, imposter: crate::render::render_objects_reach::ReachImposterSwap },
    /// A Reach object's imposter: [`ReachImposterSwap::imposter`](crate::render::render_objects_reach::ReachImposterSwap::imposter)
    /// of [`Self::ObjectLod`]'s distance fade.
    ObjectImposter { center: [f32; 3], radius: f32, begin: f32, disappear: f32, imposter: crate::render::render_objects_reach::ReachImposterSwap },
    /// A Reach object's instance placements:
    /// [`reach_instance_alpha`](crate::render::render_objects_reach::reach_instance_alpha)
    /// over [`Self::ObjectLod`]'s model alpha, `instance` the object's own
    /// model's instance disappear distance.
    ObjectInstances { center: [f32; 3], radius: f32, begin: f32, disappear: f32, imposter: crate::render::render_objects_reach::ReachImposterSwap, instance: f32 },
    /// Halo 4 object models: the `Linear` rule over the LOD distance of the
    /// sphere `alpha` is given, `max(0, |centre − eye| − radius) ·
    /// collection_lod_scale(view)` (`c_visibility_collection::
    /// bounding_sphere_compute_lod_distance`, MCC tag_test `0x140495580`:
    /// the distance less the radius times the collection's +28, the LOD
    /// `c_player_view::compute_visibility` hands it).
    SphereLod { begin: f32, disappear: f32 },
}

/// Where an instance fades. The pixel rule is on when `start_px > 0` and
/// `start_px >= end_px`, as `c_visibility_collection::compute_instance_alpha`
/// tests (Ares `visibility_collection_structure.cpp:450`, MCC `0x180510710`);
/// [`FadeRange::default`] never fades.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FadeRange {
    /// Projected sphere diameter, in pixels, at and above which the
    /// instance is whole.
    pub start_px: f32,
    /// Projected diameter at and below which it is gone.
    pub end_px: f32,
    /// Truncate the projected size to whole pixels first, as the instance
    /// rule does (`static_cast<long>`); the object size rule does not.
    pub whole_pixels: bool,
    pub distance: Option<DistanceFade>,
    /// The sphere both rules measure in place of the drawn one: a Halo 3
    /// object's root object's, so an object and all it carries fade as one; a
    /// Halo 4 object's own, so its meshes do.
    pub root: Option<BoundingSphere>,
}

impl FadeRange {

    /// A Halo 3 or ODST instance's fade, chosen as `compute_instance_alpha`
    /// chooses it: the instance's own `fade pixels start/end` if
    /// `start > 0 && start >= end`, else the scenario BSP reference's
    /// `default instance fade start/end pixels` if `start > 0 && start > end`,
    /// else the engine defaults.
    pub fn halo3_instance(instance: (i16, i16), bsp: (i16, i16)) -> FadeRange {
        let (start, end) = instance_fade_pixels(bsp, instance);
        FadeRange { start_px: f32::from(start), end_px: f32::from(end), whole_pixels: true, ..FadeRange::default() }
    }

    /// A Reach or Halo 4 instance's fade over its transition distance,
    /// without the view's LOD scale (`s` = 1).
    #[cfg(any(test, feature = "test-support"))]
    pub fn transition(complete: f32) -> FadeRange {
        FadeRange { distance: Some(DistanceFade::Transition { complete, lod: None }), ..FadeRange::default() }
    }

    /// `Self::transition` scaled per view as MCC scales it: `lod` the
    /// throttle's modifier after MCC's video setting ([`collection_lod_scale`]).
    pub fn transition_lod(complete: f32, lod: f32) -> FadeRange {
        FadeRange { distance: Some(DistanceFade::Transition { complete, lod: Some(lod) }), ..FadeRange::default() }
    }

    /// A Halo 3 object's fade from its model's `begin fade distance` and
    /// `disappear distance`: linear between them
    /// ([`DistanceFade::CenterLod`]) when
    /// `disappear > 0 && disappear − begin > 0.0001`, else by size,
    /// `clamp((pixels − 30) / 6)` (2-h3-placed §11).
    pub fn halo3_object(begin: f32, disappear: f32) -> FadeRange {
        if disappear > 0.0 && disappear - begin > 0.0001 {
            FadeRange { distance: Some(DistanceFade::CenterLod { begin, disappear }), ..FadeRange::default() }
        } else {
            FadeRange { start_px: 36.0, end_px: 30.0, ..FadeRange::default() }
        }
    }

    /// A placed object's fade by the engine's numbers
    /// (`render::render_objects::ObjectFade`): none, Halo 3's
    /// ([`Self::halo3_object`]) or Reach's LOD-distance rule
    /// ([`DistanceFade::ObjectLod`]).
    pub fn of_object(fade: crate::render::render_objects::ObjectFade) -> FadeRange {
        use crate::render::render_objects::ObjectFade;
        match fade {
            ObjectFade::None => FadeRange::default(),
            ObjectFade::Halo3 { root, begin, disappear } => FadeRange { root: Some(root), ..FadeRange::halo3_object(begin, disappear) },
            ObjectFade::Reach { center, radius, begin, disappear, imposter, .. } => {
                FadeRange { distance: Some(DistanceFade::ObjectLod { center, radius, begin, disappear, imposter }), ..FadeRange::default() }
            }
        }
    }

    /// A Reach object's imposter's fade ([`DistanceFade::ObjectImposter`]);
    /// `None` for another rule.
    pub fn of_object_imposter(fade: crate::render::render_objects::ObjectFade) -> Option<FadeRange> {
        match fade {
            crate::render::render_objects::ObjectFade::Reach { center, radius, begin, disappear, imposter, .. } => {
                Some(FadeRange { distance: Some(DistanceFade::ObjectImposter { center, radius, begin, disappear, imposter }), ..FadeRange::default() })
            }
            _ => None,
        }
    }

    /// A Reach object's instance placements' fade
    /// ([`DistanceFade::ObjectInstances`]); another rule, the object's.
    pub fn of_object_instances(fade: crate::render::render_objects::ObjectFade) -> FadeRange {
        match fade {
            crate::render::render_objects::ObjectFade::Reach { center, radius, begin, disappear, imposter, instance, .. } => {
                FadeRange { distance: Some(DistanceFade::ObjectInstances { center, radius, begin, disappear, imposter, instance }), ..FadeRange::default() }
            }
            _ => FadeRange::of_object(fade),
        }
    }

    /// [`Self::of_object`] for a part of the object whose flags name `cull`
    /// (Reach's detail-culled parts, [`DistanceFade::ObjectDetail`]); any
    /// other rule, or no cull, the object's.
    pub fn of_object_part(fade: crate::render::render_objects::ObjectFade, cull: Option<crate::models::models::DetailCull>) -> FadeRange {
        use crate::render::render_objects::ObjectFade;
        match (fade, cull) {
            (ObjectFade::Reach { center, radius, begin, disappear, midrange, close, imposter, .. }, Some(cull)) => {
                FadeRange { distance: Some(DistanceFade::ObjectDetail { center, radius, begin, disappear, midrange, close, cull, imposter }), ..FadeRange::default() }
            }
            _ => FadeRange::of_object(fade),
        }
    }

    /// This fade once `delta` moves what it is measured from.
    pub fn moved(mut self, delta: &[f32; 12]) -> FadeRange {
        self.root = self.root.map(|root| root.transformed(delta));
        match &mut self.distance {
            Some(DistanceFade::LinearFrom { center, .. }) => *center = transform_point(delta, *center),
            Some(
                DistanceFade::ObjectLod { center, radius, .. }
                | DistanceFade::ObjectDetail { center, radius, .. }
                | DistanceFade::ObjectImposter { center, radius, .. }
                | DistanceFade::ObjectInstances { center, radius, .. },
            ) => {
                let root = BoundingSphere { center: *center, radius: *radius }.transformed(delta);
                *center = root.center;
                *radius = root.radius;
            }
            None
            | Some(
                DistanceFade::Transition { .. }
                | DistanceFade::Linear { .. }
                | DistanceFade::CenterLod { .. }
                | DistanceFade::Halo3Decorator { .. }
                | DistanceFade::SphereLod { .. },
            ) => {}
        }
        self
    }

    /// How much of a draw of something bounded by `sphere` covers from
    /// `view`, by [`Self::alpha`]: a Reach object's model, instance groups
    /// and detail-culled parts are gated, drawn whole or not at all
    /// ([`reach_object_drawn`](crate::render::render_objects_reach::reach_object_drawn):
    /// MCC stipples no object draw); every other rule its alpha.
    pub fn drawn(&self, view: &View, sphere: &BoundingSphere) -> f32 {
        let alpha = self.alpha(view, sphere);
        match self.distance {
            Some(DistanceFade::ObjectLod { .. } | DistanceFade::ObjectDetail { .. } | DistanceFade::ObjectInstances { .. }) => crate::render::render_objects_reach::reach_object_drawn(alpha),
            _ => alpha,
        }
    }

    /// The alpha of something bounded by `sphere` (world space) seen from
    /// `view`: 0 is not drawn, 1 whole. For a Reach object it is the
    /// alpha the game stores; [`Self::drawn`] is what its draw covers.
    pub fn alpha(&self, view: &View, sphere: &BoundingSphere) -> f32 {
        let sphere = self.root.as_ref().unwrap_or(sphere);
        let mut alpha = 1.0;
        if self.start_px > 0.0 && self.start_px >= self.end_px {
            let mut pixels = view.sphere_pixels(sphere);
            if self.whole_pixels {
                // The throttle's `instance_fade_modifier` is 1 in the preview.
                pixels = pixels.trunc();
            }
            alpha = if self.start_px != self.end_px {
                ((pixels - self.end_px) / (self.start_px - self.end_px)).clamp(0.0, 1.0)
            } else if pixels >= self.start_px {
                1.0
            } else {
                0.0
            };
        }
        if let Some(fade) = self.distance {
            let d = length(sub(sphere.center, view.position));
            alpha *= match fade {
                DistanceFade::Transition { complete, lod } => {
                    instance_fade_by_distance(d, complete, lod.map_or(1.0, |lod| instance_lod_scale(view, lod)))
                }
                DistanceFade::Halo3Decorator { end, radius, early_cull } => {
                    let cull = crate::decorators::decorator_draw::decorator_cull_distance(view, end, radius, early_cull);
                    if d > cull { 0.0 } else { 1.0 }
                }
                DistanceFade::Linear { begin, disappear } => linear_fade(d, begin, disappear),
                DistanceFade::CenterLod { begin, disappear } => linear_fade(center_lod_distance(view, sphere.center), begin, disappear),
                DistanceFade::LinearFrom { center, begin, disappear } => linear_fade(length(sub(center, view.position)), begin, disappear),
                DistanceFade::SphereLod { begin, disappear } => {
                    let lod = (d - sphere.radius).max(0.0) * collection_lod_scale(view);
                    linear_fade(lod, begin, disappear)
                }
                DistanceFade::ObjectLod { center, radius, begin, disappear, imposter } => {
                    let lod = object_lod_distance(view, center, radius);
                    imposter.model(lod, linear_fade(lod, begin, disappear))
                }
                DistanceFade::ObjectDetail { center, radius, begin, disappear, midrange, close, cull, imposter } => {
                    use crate::render::render_objects_reach::{reach_detail_alpha, reach_detail_part_draws};
                    let lod = object_lod_distance(view, center, radius);
                    let model = imposter.model(lod, linear_fade(lod, begin, disappear));
                    let draws = reach_detail_part_draws(reach_detail_alpha(lod, midrange, model), reach_detail_alpha(lod, close, model), cull);
                    if draws { model } else { 0.0 }
                }
                DistanceFade::ObjectImposter { center, radius, begin, disappear, imposter } => {
                    let lod = object_lod_distance(view, center, radius);
                    imposter.imposter(lod, linear_fade(lod, begin, disappear))
                }
                DistanceFade::ObjectInstances { center, radius, begin, disappear, imposter, instance } => {
                    let lod = object_lod_distance(view, center, radius);
                    let model = imposter.model(lod, linear_fade(lod, begin, disappear));
                    crate::render::render_objects_reach::reach_instance_alpha(lod, instance, model)
                }
            };
        }
        alpha
    }
}

/// A Halo 3 or ODST object's LOD distance from `view`, which its model's and
/// its shadow's fades read: from the eye to its sphere's centre times the
/// camera's `field_of_view_scale` (Halo 3 Sapien 0x140815A10, ODST Sapien
/// 0x1408B19F0, atlas_tag_test 0x140930960). ODST's observer divides the
/// field of view by 80 degrees, not 70 (ODST Sapien 0x1404F0790), and its
/// render camera multiplies by 80/70 more (0x140867E20), so both games' scale
/// is `0.785 · horizontal field of view / 70°`,
/// [`camera_fov_scale`](crate::decorators::decorator_draw::camera_fov_scale).
pub fn center_lod_distance(view: &View, center: [f32; 3]) -> f32 {
    length(sub(center, view.position)) * crate::decorators::decorator_draw::camera_fov_scale(view)
}

/// A Reach object's LOD distance from `view`: `max(0, |centre − eye| −
/// radius) · collection_lod_scale(view)` (`sub_18014E9E0`).
pub fn object_lod_distance(view: &View, center: [f32; 3], radius: f32) -> f32 {
    (length(sub(center, view.position)) - radius).max(0.0) * collection_lod_scale(view)
}

/// Whole to `begin`, nothing from `disappear`, linear between.
fn linear_fade(d: f32, begin: f32, disappear: f32) -> f32 {
    if d >= disappear {
        0.0
    } else {
        ((disappear - d) / (disappear - begin)).clamp(0.0, 1.0)
    }
}

/// The visibility collection's LOD scale for a whole-screen view, as Reach
/// and Halo 4 MCC compute it: `render_camera_build_projection` stores
/// `1 / max(0.001, (vertical fov / 0.86) · (backbuffer height div window
/// height) · stereo)` at projection +0xC0 (Reach MCC `0x1802884BC`, Halo 4
/// MCC tag_test `render_camera_build_projection` `0x1408ACBB0`; the
/// backbuffer height global is 1080 by default and the window is the whole
/// backbuffer, so the integer ratio is 1); `c_player_view::compute_visibility`
/// passes `1 / max(that, 1e-4)` to the collection (Halo 4 MCC `0x1408B57F0`).
pub fn collection_lod_scale(view: &View) -> f32 {
    let py = view.projection[1][1].abs();
    let vfov = if py > 0.0 { 2.0 * (1.0 / py).atan() } else { std::f32::consts::FRAC_PI_2 };
    (vfov / COLLECTION_FOV_DIVISOR).max(0.001)
}

/// The divisor of the vertical field of view in [`collection_lod_scale`]
/// (Reach MCC `0x180A8AE7C`, Halo 4 MCC tag_test `0x141B75E7C`: 0.86).
pub const COLLECTION_FOV_DIVISOR: f32 = 0.86;

/// What an instance's transition distance (and an instance group's
/// imposter distance) is multiplied by for `view`: the throttle's modifier
/// `lod` over [`collection_lod_scale`]. Reach MCC: the collector's
/// `structure instance lod modifier / collection lod` (`sub_18022607C`),
/// read by `compute_alpha_fade_from_distance` (`0x18014EA48`) and the group
/// test (`sub_18022684C`). Halo 4 MCC tag_test: `IO fade modifier · (1 /
/// collection lod) · 1.0` (`visibility_instance_fade_or_imposter_r4`
/// `0x14077E0F0`).
pub fn instance_lod_scale(view: &View, lod: f32) -> f32 {
    lod / collection_lod_scale(view)
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_fade_takes_the_engine_default_then_the_bsp_then_the_instance() {
        // Engine 36/30: 33 px is half faded.
        assert!((instance_fade(33.0, (0, 0), (0, 0)) - 0.5).abs() < 1e-6);
        // 040_voi's BSP default 30/15.
        assert!((instance_fade(22.5, (30, 15), (0, 0)) - 0.5).abs() < 1e-6);
        // A BSP default whose start is not above its end is ignored.
        assert!((instance_fade(33.0, (15, 30), (0, 0)) - 0.5).abs() < 1e-6);
        // The instance's own wins.
        assert_eq!(instance_fade(100.0, (30, 15), (200, 150)), 0.0);
        assert_eq!(instance_fade(300.0, (30, 15), (200, 150)), 1.0);
    }

    /// An object's fade is measured from its root's sphere wherever a move
    /// puts it, kept as the object's numbers or as an instance's range.
    #[test]
    fn a_moved_object_fades_as_one_placed_there() {
        use crate::render::render_objects::{ObjectFade, mcc_object_fade};
        use crate::render::render_objects_reach::reach_object_fade;

        // Twice the size, then 40 along y.
        let delta = [2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 40.0, 0.0];
        let was = BoundingSphere { center: [10.0, 1.0, 0.0], radius: 1.5 };
        let now = BoundingSphere { center: [20.0, 42.0, 0.0], radius: 3.0 };
        let fades: [fn(&BoundingSphere) -> ObjectFade; 4] = [
            |_| ObjectFade::None,
            |root| mcc_object_fade(120.0, 130.0, 1.0, root),
            |root| mcc_object_fade(0.0, 0.0, 1.0, root),
            |root| reach_object_fade(120.0, 130.0, 1.0, root),
        ];
        for fade in fades {
            assert_eq!(fade(&was).moved(&delta), fade(&now));
            assert_eq!(FadeRange::of_object(fade(&was)).moved(&delta), FadeRange::of_object(fade(&now)));
        }
    }

    /// Halo 3's and ODST's objects fade by the distance times
    /// `0.785 · field of view / 70°`: at the default 70 degrees a 100 to 200
    /// fade is half at 150 / 0.785, and a wider view brings it nearer. An
    /// object with no fade distances goes by its size alone. Reach's rule
    /// has a scale of its own (the control).
    #[test]
    fn halo3_and_odst_objects_fade_by_the_cameras_field_of_view() {
        use crate::camera::flying_camera::FlyingCamera;
        use crate::render::render_cameras::game_vertical_fov;
        use crate::render::render_objects::{object_fade, object_fade_modifier};
        use blam_tags::game::GameId;

        let at = |d: f32| BoundingSphere { center: [d, 0.0, 0.0], radius: 1.0 };
        for degrees in [55.0f32, 70.0, 90.0] {
            let scale = 0.785 * degrees / 70.0;
            for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
                let fov_y = game_vertical_fov(game, degrees, 16.0 / 9.0);
                let view = FlyingCamera { fov_y, ..FlyingCamera::default() }.view([1280, 720]);
                let reach = game == GameId::HaloReach;
                let alpha = |fade: (f32, f32), d: f32| FadeRange::of_object(object_fade(fade, reach, game, &at(d))).alpha(&view, &at(d));
                let half = 150.0 * object_fade_modifier(game) / scale;
                let fades_there = (alpha((100.0, 200.0), half) - 0.5).abs() < 1e-3;
                assert_eq!(fades_there, !reach, "{game:?} at {degrees} degrees");
                // Around 36 to 30 pixels, which each view has at its own place.
                for d in [40.0, 55.0, 70.0].into_iter().filter(|_| !reach) {
                    let pixels = view.sphere_pixels(&at(d));
                    assert_eq!(alpha((0.0, 0.0), d), ((pixels - 30.0) / 6.0).clamp(0.0, 1.0), "{game:?} by size at {d}");
                }
            }
        }
    }

    #[test]
    fn distance_fade_is_whole_short_of_the_band_and_gone_past_the_distance() {
        assert_eq!(instance_fade_by_distance(10.0, 100.0, 1.0), 1.0);
        assert_eq!(instance_fade_by_distance(100.0, 100.0, 1.0), 0.0);
        assert!(instance_fade_by_distance(98.5, 100.0, 1.0) > 0.4);
    }

    #[test]
    fn a_pvs_reads_little_endian_words_and_the_doors_closed_half() {
        // Two clusters, one word a row: row 0 sees 0 and 1, row 1 sees 1.
        let mut data = Vec::new();
        for w in [3u32, 2, 1, 2] {
            data.extend_from_slice(&w.to_le_bytes());
        }
        let pvs = ClusterPvs::from_cluster_data(&data, 2).unwrap();
        assert_eq!(pvs.test(0, 1, false), Some(true));
        assert_eq!(pvs.test(1, 0, false), Some(false));
        assert_eq!(pvs.test(0, 1, true), Some(false));
        assert!(ClusterPvs::from_cluster_data(&data[..12], 2).is_none());
    }
}
