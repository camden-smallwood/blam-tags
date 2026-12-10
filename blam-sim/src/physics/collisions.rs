//! The level's collision: every active BSP's structure and instances, and the
//! queries the other level readers use through [`LeafLocator`] and
//! [`BspPointQuery`] (Ares `physics/collisions.cpp`). The traits are frozen
//! (P0); the body is package E-C's.

use blam_tags::math::{RealPoint3d, RealVector3d};

use crate::physics::collision_bsp::CollisionTestFlags;
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::structures::structure_bsp_constants::ClusterReference;

/// Finds the cluster holding a point.
pub trait LeafLocator {
    /// The cluster of the active BSPs holding `p`, or `None` outside them.
    fn cluster_at(&self, active: BspMask, p: RealPoint3d) -> Option<ClusterReference>;
}

/// Finds the BSPs at a point or touching a sphere, for object placement.
pub trait BspPointQuery {
    /// The active BSPs a sphere at `c` of radius `r` touches.
    fn bsps_touching_sphere(&self, active: BspMask, c: RealPoint3d, r: f32) -> BspMask;

    /// The active BSP holding `p`.
    fn bsp_containing(&self, active: BspMask, p: RealPoint3d) -> Option<BspIndex>;
}

/// Per BSP: its collision model, leaf to cluster, and its instances
/// (transform, definition model). Fields: E-C.
#[derive(Debug, Clone, Default)]
pub struct LevelCollision {}

/// Where a vector hit the level.
#[derive(Debug, Clone, Copy)]
pub struct LevelHit {
    pub bsp: BspIndex,
    pub instance: Option<u16>,
    pub surface: u32,
    pub t: f32,
    pub point: RealPoint3d,
    pub normal: RealVector3d,
}

impl LevelCollision {
    /// The first hit along `v` from `p` in the active BSPs and their
    /// instances.
    pub fn test_vector(&self, active: BspMask, p: RealPoint3d, v: RealVector3d, f: CollisionTestFlags) -> Option<LevelHit> {
        let _ = (active, p, v, f);
        todo!("E-C")
    }
}

impl LeafLocator for LevelCollision {
    fn cluster_at(&self, active: BspMask, p: RealPoint3d) -> Option<ClusterReference> {
        let _ = (active, p);
        todo!("E-C")
    }
}

impl BspPointQuery for LevelCollision {
    fn bsps_touching_sphere(&self, active: BspMask, c: RealPoint3d, r: f32) -> BspMask {
        let _ = (active, c, r);
        todo!("E-C")
    }

    fn bsp_containing(&self, active: BspMask, p: RealPoint3d) -> Option<BspIndex> {
        let _ = (active, p);
        todo!("E-C")
    }
}
