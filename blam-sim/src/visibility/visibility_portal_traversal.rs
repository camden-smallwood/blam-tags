//! The per-frame portal walk, Halo 2 onward, within each family's limits
//! (Ares `visibility/visibility_portal_traversal.cpp`): Halo 3 and ODST with
//! audio clusters, Reach and Halo 4 with root clusters and 4-plane instance
//! volumes. Owned by package E-D.

use crate::structures::structure_bsp_constants::ClusterReference;
use crate::visibility::visibility_collection::{PortalGraph, VisibilityRegion, VisibilityRules};
use crate::visibility::visibility_portal_activation::PortalActivity;
use crate::visibility::visibility_projections_and_volumes::VisibilityProjection;

/// The clusters and volumes visible from `start` through open portals.
pub fn visibility_build_region(
    g: &PortalGraph,
    rules: &VisibilityRules,
    proj: &VisibilityProjection,
    start: ClusterReference,
    act: &PortalActivity,
) -> VisibilityRegion {
    let _ = (g, rules, proj, start, act);
    todo!("E-D")
}
