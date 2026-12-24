//! The portal graph, the visible region, the starting-cluster rule and
//! instance fade (Ares `visibility/visibility_collection.cpp`).
//!
//! [`portal_graph`](crate::visibility::structure_visibility::portal_graph)
//! joins the active BSPs into a [`PortalGraph`]. The walk itself is in
//! [`crate::visibility::visibility_portal_traversal`] (Halo 2 onward) and
//! [`crate::visibility::visibility_portal_traversal_halo1`] (Halo CE).
//!
//! A distance kept here is in world units, as the tag gives it. The camera's
//! zoom ([`View::fov_scale`]) counts when a view asks: in [`FadeRange::alpha`]
//! and [`instance_lod_scale`].

use std::sync::Arc;

use blam_tags::game::GameFamily;
use blam_tags::math::matrix_math::transform_point;
use blam_tags::math::real_math::{BoundingSphere, length, minus as sub};
use blam_tags::math::{RealBounds, RealPlane3d, RealPoint3d};

use crate::decorators::decorator_draw::decorator_cull_distance;
use crate::physics::collisions::LeafLocator;
use crate::render::render_view::View;
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::scenario::scenario_pvs::ZoneSetPvs;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_seams::SeamMap;
use crate::structures::structure_super_nodes_reach::StructureSuperNodes;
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
    /// The zone set's PVS (Halo 3 onward); `None` when a single BSP is shown.
    pub zone_set_pvs: Option<Arc<ZoneSetPvs>>,
    /// What the read of the BSPs could not use (out-of-range portal clusters,
    /// planes).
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
        if let Some(pvs) = &self.zone_set_pvs {
            return pvs.test(from, to, doors_closed);
        }
        if from.bsp != to.bsp {
            return Some(false);
        }
        self.bsp(from.bsp)?.pvs.as_ref()?.test(from.cluster, to.cluster, doors_closed)
    }

    /// Every cluster of `from`'s stored PVS row (doors open).
    pub fn pvs_row(&self, from: ClusterReference) -> Option<Vec<ClusterReference>> {
        if let Some(pvs) = &self.zone_set_pvs {
            return pvs.row(from);
        }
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

    /// The audio arrays to use: the zone set's.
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
    /// Reach: the supernodes and the portals and seams in them, by which an
    /// object finds its clusters
    /// ([`structure_clusters_in_super_nodes`](crate::structures::cluster_partitions::structure_clusters_in_super_nodes)).
    pub super_nodes: Option<Arc<StructureSuperNodes>>,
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
    /// index`; Halo CE `sky`). The zone set's PVS overwrites
    /// [`Self::attached_sky`]; this stays, and a PVS is made from it (tool
    /// `0x14098F620`).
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

/// The audio clusters (Halo 3, ODST), per BSP of the graph: a cluster is an
/// audio cluster when a scenario `cutscene flags[]` element named
/// `audio_cluster…` lies in it; its neighbors are the audio clusters across
/// its portals (tool `0x14098E0A0`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AudioClusters {
    pub bsps: Vec<BspAudioClusters>,
}

#[derive(Debug, Clone, Default, PartialEq)]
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

/// What a game does where a camera stands and how its walk, its fades and its
/// zone set PVS work: [`GameRules::visibility`](crate::game::game_rules::GameRules::visibility).
#[derive(Clone, Copy, Debug)]
pub struct VisibilityRules {
    pub family: GameFamily,
    pub limits: TraversalLimits,
    pub seams: SeamMode,
    /// The walk goes on into the audio clusters.
    pub audio: bool,
    /// The planes of a volume instance groups are tested against: 6, or 4
    /// (Reach).
    pub instance_volume_planes: u8,
    /// The version a stored PVS must have
    /// ([`zone_set_pvs_validity`](crate::scenario::scenario_pvs::zone_set_pvs_validity)
    /// has each game's test). `None`: the game keeps no zone set PVS.
    pub pvs_version: Option<i16>,
    pub outside: OutsideRule,
    pub instance_fade: InstanceFadeRule,
    /// A cluster's visible sky is the one that weighs most among those it
    /// sees (Halo 3 Sapien `0x140614CF0`). Halo 4 keeps no sky per cluster.
    pub weighted_sky: bool,
}

/// What shows with the camera in no cluster. Every game's Sapien draws the
/// collision outline over it (`debug_structure_automatic` is on in each: ODST
/// `0x1416F730D`), so that is no rule of a game.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutsideRule {
    /// The view stays in the last cluster it was in, and that cluster's sky
    /// and flares with it.
    LastCluster,
    /// The walk goes on from the last cluster, but no sky and no flares draw.
    LastClusterWithoutSky,
}

/// How a level's instances fade.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InstanceFadeRule {
    /// The game has no instances, or draws them at any distance.
    None,
    /// By projected diameter: whole at `start` pixels, gone at `end`, unless
    /// the BSP or the instance has its own ([`instance_fade_pixels`]).
    /// `whole`: the size is cut to whole pixels first.
    Pixels { start: i16, end: i16, whole: bool },
    /// By each instance's own distance ([`instance_fade_by_distance`]).
    Distance,
}

impl VisibilityRules {
    /// 128 rendered clusters and 256 hull points (MCC `0x896530`); the
    /// depth-first walk has no queue. Outside the level Sapien keeps the last
    /// cluster and its sky, and draws the collision outline.
    pub const HALO1: Self = Self {
        family: GameFamily::Halo1,
        limits: TraversalLimits {
            working_portals: usize::MAX,
            queue: usize::MAX,
            points: usize::MAX,
            points_per_hull: 256,
            transformed_portals: usize::MAX,
            region_clusters: 128,
            volumes: 128,
        },
        seams: SeamMode::CopyToMatched,
        audio: false,
        instance_volume_planes: 6,
        pvs_version: None,
        outside: OutsideRule::LastCluster,
        instance_fade: InstanceFadeRule::None,
        weighted_sky: false,
    };

    /// 1,024 working portals and queue, 20,480 points, 64 a polygon, 512
    /// transformed portals, 128 clusters, 512 volumes (MCC `0x679DB0`).
    pub const HALO2: Self = Self {
        family: GameFamily::Halo2,
        limits: TraversalLimits {
            working_portals: 1024,
            queue: 1024,
            points: 20480,
            points_per_hull: 64,
            transformed_portals: 512,
            region_clusters: 128,
            volumes: 512,
        },
        outside: OutsideRule::LastClusterWithoutSky,
        ..Self::HALO1
    };

    /// 256 working portals, 5,120 points, 128 a hull, 512 transformed
    /// portals, 128 clusters, 512 volumes (MCC asm at `0x18025487C`; Ares).
    /// PVS version 8 (tool `0x140991EF0`).
    pub const HALO3: Self = Self {
        family: GameFamily::Halo3,
        limits: TraversalLimits {
            working_portals: 256,
            queue: 256,
            points: 5120,
            points_per_hull: 128,
            transformed_portals: 512,
            region_clusters: 128,
            volumes: 512,
        },
        seams: SeamMode::CopyToMatched,
        audio: true,
        instance_volume_planes: 6,
        pvs_version: Some(8),
        outside: OutsideRule::LastCluster,
        instance_fade: InstanceFadeRule::Pixels {
            start: DEFAULT_INSTANCE_FADE_PIXELS.0,
            end: DEFAULT_INSTANCE_FADE_PIXELS.1,
            whole: true,
        },
        weighted_sky: true,
    };

    /// Halo 3's walk (MCC `0x14082CEA0`); PVS version 9 (MCC `0x1404F8CC0`).
    pub const ODST: Self = Self { pvs_version: Some(9), ..Self::HALO3 };

    /// Halo 3's walk with 75 clusters and 256 volumes (Sapien `0x140A68370`),
    /// over root clusters. Instance groups are tested against a volume's
    /// first 4 planes (`g_visibility_frustum_plane_count`). PVS version 11
    /// (360 `0x83301A60`).
    pub const REACH: Self = Self {
        family: GameFamily::Reach,
        limits: TraversalLimits { region_clusters: 75, volumes: 256, ..Self::HALO3.limits },
        seams: SeamMode::RootCluster,
        audio: false,
        instance_volume_planes: 4,
        pvs_version: Some(11),
        instance_fade: InstanceFadeRule::Distance,
        ..Self::HALO3
    };

    /// Reach's walk (MCC `0x140754E40`), with all 6 planes for instance
    /// groups.
    pub const HALO4: Self = Self { family: GameFamily::Halo4, instance_volume_planes: 6, weighted_sky: false, ..Self::REACH };

    pub const H2A: Self = Self::HALO4;

    /// A game with no Sapien to read, and an unknown one: Halo 3's walk, and a
    /// stored PVS is taken as it is.
    pub const PLAIN: Self = Self { pvs_version: None, ..Self::HALO3 };
}

/// The cluster the walk starts from. Halo CE and Halo 2: `None` before the
/// camera has been in any leaf.
///
/// The camera's point is located in the active BSPs (the first BSP in index
/// order with a leaf wins). Inside, that cluster is remembered. Outside:
/// - Halo CE and Halo 2 keep the last cluster (`structure_visibility_find_camera`,
///   CE MCC `0x896040`; `render_structure_find_camera`, H2 MCC `0x69FC10`),
///   so before any leaf there is none and nothing draws; what of the last
///   cluster shows is [`VisibilityRules::outside`]'s;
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
        GameFamily::Halo1 | GameFamily::Halo2 => st.last.filter(|last| {
            active.contains(last.bsp) && g.bsp(last.bsp).is_some_and(|bsp| usize::from(last.cluster) < bsp.clusters.len())
        }),
        GameFamily::Halo3 | GameFamily::Reach | GameFamily::Halo4 => {
            let pick = |b: &BspPortals, stored: usize| {
                let count = b.clusters.len();
                (count > 0).then(|| ClusterReference { bsp: b.index, cluster: stored.min(count - 1) as u16 })
            };
            match st.last {
                Some(last) => {
                    let b = g.bsp(last.bsp).filter(|b| active.contains(last.bsp) && !b.clusters.is_empty()).or_else(|| first_active(g, active))?;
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
    g.bsps.iter().filter(|b| active.contains(b.index) && !b.clusters.is_empty()).min_by_key(|b| b.index)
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

// ---------------------------------------------------------------------------
// Fades as a view applies them

/// A fade by distance from the camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DistanceFade {
    /// Reach and Halo 4 instances: full until `complete − band`, nothing at
    /// `complete`, with band `min(0.15·complete, 3) + 1e-4`
    /// (`compute_alpha_fade_from_distance`, Reach MCC `0x140364CF0`, Sapien
    /// `0x140840710`; Halo 4 `visibility_instance_fade_or_imposter_r4`
    /// `0x14077E0F0`). `complete` is the instance's `imposter transition
    /// complete distance` as the engine rebuilds it. `lod`: the throttle's
    /// modifier; `complete` is multiplied by [`instance_lod_scale`] before the
    /// band is taken. `None`: the rule without a view's scale.
    Transition { complete: f32, lod: Option<f32> },
    /// Full at `begin`, nothing from `disappear`, by world distance.
    Linear { begin: f32, disappear: f32 },
    /// The [`Self::Linear`] rule over the distance from `center` rather than
    /// from the drawn sphere's center: Halo 3's decal systems, measured from
    /// the system's center, its primary collision's point
    /// (`c_decal_system::get_distance_fade`, MCC halo3.dll `0x1801C1B54`
    /// reading the point `c_decal_system::collide` stores at +0x44,
    /// `0x1801C13E2`; Ares `decals.cpp:2931`).
    LinearFrom { center: [f32; 3], begin: f32, disappear: f32 },
    /// Halo 3 decorator blocks: whole up to `(1 − early_cull)(range·end +
    /// radius)` from the eye, nothing past it ([`decorator_cull_distance`],
    /// `c_structure_renderer::render_decorators`, MCC `0x18027F8B4`). `end` has
    /// the throttle in it.
    Halo3Decorator { end: f32, radius: f32, early_cull: f32 },
    /// The pieces a model places as instances (a brute's straps and plates):
    /// gone at `disappear`, whole nearer than `disappear − band`, by the
    /// distance from the object's own sphere, whichever piece is drawn. They go
    /// with the object too: the smaller of this and the object's own fade
    /// counts. `whole`: a piece draws solid until it is gone.
    ObjectInstance { center: [f32; 3], radius: f32, disappear: f32, band: f32, whole: bool },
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
    /// The sphere both rules measure in place of the drawn one.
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

    /// `Self::transition` with the view's scale ([`instance_lod_scale`]):
    /// `lod` is the throttle's modifier.
    pub fn transition_lod(complete: f32, lod: f32) -> FadeRange {
        FadeRange { distance: Some(DistanceFade::Transition { complete, lod: Some(lod) }), ..FadeRange::default() }
    }

    /// The fade of the pieces a model places as instances, `disappear` the
    /// model's `instance disappear distance` and `object` the object's sphere:
    ///
    /// - Halo 3 and ODST: 7 times the object's radius where the tag has 0,
    ///   fading over the last 30 percent (ODST Sapien `0x14085DFE0`);
    /// - Reach and Halo 4: the distance as the model's load step leaves it,
    ///   fading over the last 70 percent but no more than 4 units
    ///   (`sub_18024B84C`). Reach draws no object through a stipple.
    ///
    /// Halo CE's and Halo 2's models place none.
    pub fn object_instance(family: GameFamily, object: &BoundingSphere, disappear: f32) -> FadeRange {
        let (radius, disappear, band) = match family {
            GameFamily::Halo1 | GameFamily::Halo2 => return FadeRange::default(),
            GameFamily::Halo3 => {
                let disappear = if disappear == 0.0 { 7.0 * object.radius } else { disappear };
                (0.0, disappear, 0.3 * disappear)
            }
            GameFamily::Reach | GameFamily::Halo4 => (object.radius, disappear, (0.7 * disappear).min(4.0)),
        };
        let whole = family == GameFamily::Reach;
        FadeRange { distance: Some(DistanceFade::ObjectInstance { center: object.center, radius, disappear, band, whole }), ..FadeRange::default() }
    }

    /// This fade once `delta` moves what it is measured from.
    pub fn moved(mut self, delta: &[f32; 12]) -> FadeRange {
        self.root = self.root.map(|root| root.transformed(delta));
        match &mut self.distance {
            Some(DistanceFade::LinearFrom { center, .. }) => *center = transform_point(delta, *center),
            Some(DistanceFade::ObjectInstance { center, radius, .. }) => {
                let object = BoundingSphere { center: *center, radius: *radius }.transformed(delta);
                *center = object.center;
                *radius = object.radius;
            }
            None | Some(DistanceFade::Transition { .. } | DistanceFade::Linear { .. } | DistanceFade::Halo3Decorator { .. }) => {}
        }
        self
    }

    /// How much of a draw of something bounded by `sphere` covers from
    /// `view`: [`Self::alpha`], but a Reach object's pieces are drawn whole
    /// until their fade byte is 0 (`(int)(alpha · 255)`, cut, `0x18024BC04`).
    pub fn drawn(&self, view: &View, sphere: &BoundingSphere) -> f32 {
        let alpha = self.alpha(view, sphere);
        match self.distance {
            Some(DistanceFade::ObjectInstance { whole: true, .. }) => {
                if (alpha * 255.0) as u8 == 0 { 0.0 } else { 1.0 }
            }
            _ => alpha,
        }
    }

    /// The alpha of something bounded by `sphere` (world space) seen from
    /// `view`: 0 is not drawn, 1 whole. The view's field of view counts here,
    /// once ([`View::fov_scale`]): no distance in the range holds it.
    pub fn alpha(&self, view: &View, sphere: &BoundingSphere) -> f32 {
        let sphere = self.root.as_ref().unwrap_or(sphere);
        let mut alpha = 1.0;
        if self.start_px > 0.0 && self.start_px >= self.end_px {
            let mut pixels = view.sphere_pixels(sphere);
            if self.whole_pixels {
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
            let d = center_lod_distance(view, sphere.center);
            alpha *= match fade {
                DistanceFade::Transition { complete, lod } => {
                    instance_fade_by_distance(d, complete, lod.map_or(1.0, |lod| instance_lod_scale(view, lod)))
                }
                DistanceFade::Halo3Decorator { end, radius, early_cull } => {
                    let cull = decorator_cull_distance(end, radius, early_cull, instance_lod_scale(view, 1.0));
                    if d > cull { 0.0 } else { 1.0 }
                }
                DistanceFade::Linear { begin, disappear } => linear_fade(d, begin, disappear),
                DistanceFade::LinearFrom { center, begin, disappear } => linear_fade(center_lod_distance(view, center), begin, disappear),
                DistanceFade::ObjectInstance { center, radius, disappear, band, .. } => {
                    let d = object_lod_distance(view, center, radius) * collection_lod_scale(view);
                    ((disappear - d) / (band + 1.0e-4)).clamp(0.0, 1.0)
                }
            };
        }
        alpha
    }
}

/// The distance a Halo 3 or ODST object's fades read: from the eye to its
/// sphere's center (Halo 3 Sapien `0x140815A10`, ODST Sapien `0x1408B19F0`),
/// in world units. The game multiplies it by the camera's
/// [`View::fov_scale`]; so does who calls this, once.
pub fn center_lod_distance(view: &View, center: [f32; 3]) -> f32 {
    length(sub(center, view.position))
}

/// The distance a Reach or Halo 4 object's fades read: from the eye to its
/// sphere, `max(0, |center − eye| − radius)` (`sub_18014E9E0`), in world
/// units. The caller multiplies it by [`View::fov_scale`], as for
/// [`center_lod_distance`].
pub fn object_lod_distance(view: &View, center: [f32; 3], radius: f32) -> f32 {
    (length(sub(center, view.position)) - radius).max(0.0)
}

/// Whole to `begin`, nothing from `disappear`, linear between.
fn linear_fade(d: f32, begin: f32, disappear: f32) -> f32 {
    if d >= disappear {
        0.0
    } else {
        ((disappear - d) / (disappear - begin)).clamp(0.0, 1.0)
    }
}

/// Reach Sapien 0x140B70F50 passes the inverse of projection +0xC0 to
/// collector +0x0C. For a full pane this is vertical FOV / 0.86
/// (0x140B1581B). The observer scale at +0x10 is a different input.
pub fn collection_lod_scale(view: &View) -> f32 {
    view.projection_lod.unwrap_or(view.fov_scale).max(0.001)
}

/// What an instance's transition distance (and an instance group's
/// imposter distance) is multiplied by for `view`: the throttle's modifier
/// `lod` over [`collection_lod_scale`]. The scale stands on this side, not on
/// the measured distance, because the fade's band stops at 3 units. Reach MCC:
/// the collector's `structure instance lod modifier / collection lod`
/// (`sub_18022607C`), read by `compute_alpha_fade_from_distance`
/// (`0x18014EA48`) and the group test (`sub_18022684C`). Halo 4 MCC tag_test:
/// `visibility_instance_fade_or_imposter_r4` `0x14077E0F0`.
pub fn instance_lod_scale(view: &View, lod: f32) -> f32 {
    lod / collection_lod_scale(view)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outside_camera_does_not_reuse_an_inactive_bsp() {
        struct Outside;
        impl LeafLocator for Outside {
            fn cluster_at(&self, _: BspMask, _: RealPoint3d) -> Option<ClusterReference> {
                None
            }
        }
        let bsp = |index, count| BspPortals { index, clusters: vec![ClusterPortals::default(); count], ..Default::default() };
        let active = BspMask::single(2).with(4);
        let stale = ClusterReference { bsp: 1, cluster: 9 };
        for family in [GameFamily::Halo1, GameFamily::Halo2, GameFamily::Halo3, GameFamily::Reach, GameFamily::Halo4] {
            let graph = PortalGraph { family: Some(family), bsps: vec![bsp(1, 10), bsp(2, 0), bsp(4, 2)], ..Default::default() };
            let mut state = CameraClusterState { last: Some(stale) };
            let expected = match family {
                GameFamily::Halo1 | GameFamily::Halo2 => None,
                GameFamily::Halo3 | GameFamily::Reach | GameFamily::Halo4 => Some(ClusterReference { bsp: 4, cluster: 1 }),
            };
            assert_eq!(starting_cluster(&Outside, &graph, active, RealPoint3d::default(), &mut state), expected);
        }
    }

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

    fn at(d: f32, radius: f32) -> BoundingSphere {
        BoundingSphere { center: [d, 0.0, 0.0], radius }
    }

    /// What a fade is measured from moves with the piece.
    #[test]
    fn a_moved_fade_is_measured_from_where_it_was_moved_to() {
        // Twice the size, then 40 along y.
        let delta = [2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 40.0, 0.0];
        let was = BoundingSphere { center: [10.0, 1.0, 0.0], radius: 1.5 };
        let now = BoundingSphere { center: [20.0, 42.0, 0.0], radius: 3.0 };
        let from = |center| FadeRange { distance: Some(DistanceFade::LinearFrom { center, begin: 1.0, disappear: 2.0 }), ..FadeRange::default() };
        assert_eq!(from(was.center).moved(&delta), from(now.center));
        let reach = |sphere: &BoundingSphere| FadeRange::object_instance(GameFamily::Reach, sphere, 30.0);
        assert_eq!(reach(&was).moved(&delta), reach(&now));
        let by_size = |root| FadeRange { root: Some(root), ..FadeRange::halo3_instance((0, 0), (0, 0)) };
        assert_eq!(by_size(was).moved(&delta), by_size(now));
    }

    /// A model's placed pieces: a brute's go between 26 and 37.5 units, and
    /// one without a distance at 7 radii. A narrow view brings them nearer, by
    /// the view's scale once. Reach measures from the sphere and draws a piece
    /// whole until its byte is 0.
    #[test]
    fn a_models_placed_pieces_go_by_their_own_distance() {
        let view = View::default();
        let brute = |d: f32| FadeRange::object_instance(GameFamily::Halo3, &at(d, 1.0), 37.5).alpha(&view, &at(d, 0.1));
        assert_eq!(brute(26.0), 1.0);
        assert!((brute(31.875) - 0.5).abs() < 1e-3);
        assert_eq!(brute(37.5), 0.0);
        let unset = |d: f32| FadeRange::object_instance(GameFamily::Halo3, &at(d, 2.0), 0.0).alpha(&view, &at(d, 0.1));
        assert_eq!((unset(9.0), unset(14.0)), (1.0, 0.0));

        let zoomed = View { fov_scale: 0.5, ..View::default() };
        let far = FadeRange::object_instance(GameFamily::Halo3, &at(63.75, 1.0), 37.5);
        assert!((far.alpha(&zoomed, &at(63.75, 0.1)) - 0.5).abs() < 1e-3);

        let reach = FadeRange::object_instance(GameFamily::Reach, &at(33.0, 5.0), 30.0);
        assert!((reach.alpha(&view, &at(33.0, 0.1)) - 0.5).abs() < 1e-3);
        assert_eq!(reach.drawn(&view, &at(33.0, 0.1)), 1.0);
        assert_eq!(FadeRange::object_instance(GameFamily::Reach, &at(35.0, 5.0), 30.0).drawn(&view, &at(35.0, 0.1)), 0.0);
    }

    /// An instance's transition distance is divided by the view's scale before
    /// its band is taken, so a band at its 3 unit stop stays 3 units wide.
    #[test]
    fn a_transition_distance_is_scaled_before_its_band() {
        let view = View { fov_scale: 0.5, ..View::default() };
        let fade = FadeRange::transition_lod(100.0, 1.0);
        assert_eq!(fade.alpha(&view, &at(196.0, 1.0)), 1.0);
        assert!((fade.alpha(&view, &at(198.5, 1.0)) - 0.5).abs() < 1e-3);
        assert_eq!(fade.alpha(&view, &at(200.0, 1.0)), 0.0);
    }

    #[test]
    fn reach_transitions_follow_vertical_fov_across_pane_sizes() {
        use crate::camera::{camera_rules::CameraRules, flying_camera::FlyingCamera};
        for degrees in [55.0, 78.0, 100.0] {
            let camera = FlyingCamera { field_of_view: degrees, ..Default::default() };
            let vertical = 2.0 * (0.75 * (degrees.to_radians() * 0.5).tan()).atan() * 0.785;
            for size in [[1280, 720], [2460, 1568], [800, 800]] {
                let view = camera.view(&CameraRules::REACH, size);
                assert!((collection_lod_scale(&view) - vertical / 0.86).abs() < 1e-5);
                let end = 30.0 * 0.86 / vertical;
                let fade = FadeRange::transition_lod(30.0, 1.0);
                assert!((fade.alpha(&view, &at(end - 1.5, 1.0)) - 0.5).abs() < 1e-3);
                let other = camera.view(&CameraRules::HALO4, size);
                assert_eq!(collection_lod_scale(&other), other.fov_scale);
            }
        }
    }

    /// Reach and Halo 4 stop at 75 clusters and 256 volumes; the other limits
    /// are Halo 3's.
    #[test]
    fn the_later_games_keep_halo_3s_walk_with_smaller_regions() {
        for rules in [VisibilityRules::REACH, VisibilityRules::HALO4, VisibilityRules::H2A] {
            assert_eq!((rules.limits.region_clusters, rules.limits.volumes), (75, 256));
            assert_eq!(rules.limits.working_portals, VisibilityRules::HALO3.limits.working_portals);
            assert_eq!(rules.seams, SeamMode::RootCluster);
            assert_eq!(rules.pvs_version, Some(11));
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
