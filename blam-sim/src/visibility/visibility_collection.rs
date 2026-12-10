//! The portal graph, the visible region, the starting-cluster rule and
//! instance fade (Ares `visibility/visibility_collection.cpp`). Owned by
//! package E-D.

use blam_tags::TagFile;
use blam_tags::TagStruct;
use blam_tags::math::{RealPlane3d, RealPoint3d};

use crate::physics::collisions::LeafLocator;
use crate::scenario::scenario::ScenarioModel;
use crate::scenario::scenario_constants::{BspIndex, BspMask, LevelFamily, ZoneSetIndex};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_seams::SeamMap;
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
}

/// One BSP's portals. Fields beyond these: E-D.
#[derive(Debug, Clone, Default)]
pub struct BspPortals {
    pub portals: Vec<Portal>,
}

/// The audio clusters (Halo 3, ODST). Fields: E-D.
#[derive(Debug, Clone, Default)]
pub struct AudioClusters {}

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
    pub clusters: Vec<VisibleCluster>,
    pub volumes: Vec<VisibilityVolume>,
    /// A family limit was reached: the region is incomplete.
    pub overflowed: bool,
}

/// One visible cluster. Fields beyond these: E-D.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisibleCluster {
    pub cluster: ClusterReference,
}

/// How seams are walked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeamMode {
    CopyToMatched,
    RootCluster,
}

/// A family's traversal limits. Fields: E-D.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TraversalLimits {}

/// A family's rules for the portal walk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisibilityRules {
    pub family: LevelFamily,
    pub limits: TraversalLimits,
    pub seams: SeamMode,
    pub audio: bool,
    /// 6, or 4 (Reach).
    pub instance_volume_planes: u8,
}

/// The portal graph of zone set `zone_set`'s BSPs: each BSP's index, root
/// struct and collision planes.
pub fn portal_graph_build(
    family: LevelFamily,
    bsps: &[(BspIndex, TagStruct<'_>, &[RealPlane3d])],
    scenario: &ScenarioModel,
    zone_set: ZoneSetIndex,
    seams: Option<&TagFile>,
) -> PortalGraph {
    let _ = (family, bsps, scenario, zone_set, seams);
    todo!("E-D")
}

/// The cluster the walk starts from. Halo CE and Halo 2: `None` before the
/// camera has been in any leaf.
pub fn starting_cluster(
    loc: &dyn LeafLocator,
    g: &PortalGraph,
    active: BspMask,
    eye: RealPoint3d,
    st: &mut CameraClusterState,
) -> Option<ClusterReference> {
    let _ = (loc, g, active, eye, st);
    todo!("E-D")
}

/// An instance's fade, 0 to 1, at a projected diameter of `px_diameter`
/// pixels, from its own fade range or its BSP's (36/30 px by default).
pub fn instance_fade(px_diameter: f32, bsp_default: (i16, i16), own: (i16, i16)) -> f32 {
    let _ = (px_diameter, bsp_default, own);
    todo!("E-D")
}
