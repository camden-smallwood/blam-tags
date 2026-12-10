//! The camera's projection, the volumes the portal walk narrows it into, and
//! sphere tests against them (Ares
//! `visibility/visibility_projections_and_volumes.cpp`). Owned by package
//! E-D.

use blam_tags::math::{RealPoint3d, RealVector3d};

/// The camera, as the portal walk sees it.
#[derive(Debug, Clone, Copy)]
pub struct VisibilityProjection {
    pub position: RealPoint3d,
    pub forward: RealVector3d,
    pub up: RealVector3d,
    /// Tangents of the half angles, horizontal and vertical.
    pub tan_half: [f32; 2],
    pub z_near: f32,
    pub z_far: Option<f32>,
}

/// A volume narrowed through portals. Fields: E-D.
#[derive(Debug, Clone, Default)]
pub struct VisibilityVolume {}

/// Where a sphere lies against a volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SphereTest {
    Outside,
    Partial,
    Inside,
}

/// Where a sphere at `c` of radius `r` lies against `v`.
pub fn visibility_volume_test_sphere(v: &VisibilityVolume, c: RealPoint3d, r: f32) -> SphereTest {
    let _ = (v, c, r);
    todo!("E-D")
}
