//! Clusters within a sphere, found through portals (Ares
//! `structures/cluster_partitions.cpp`). Owned by package E-D.

use blam_tags::math::RealPoint3d;

use crate::structures::structure_bsp_constants::ClusterReference;
use crate::visibility::visibility_collection::PortalGraph;

/// At most `max` clusters a sphere at `c` of radius `r` touches, walking
/// portals from `start`.
pub fn structure_clusters_in_sphere(g: &PortalGraph, start: ClusterReference, c: RealPoint3d, r: f32, max: usize) -> Vec<ClusterReference> {
    let _ = (g, start, c, r, max);
    todo!("E-D")
}
