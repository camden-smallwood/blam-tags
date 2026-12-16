//! Halo CE's portal walk: depth first, with the PVS pre-test and the 0.1
//! near-side rule. No Ares counterpart. Owned by package E-D.
//!
//! `structure_visibility_compute` (CE MCC `0x895BA0`, HCEX `0x837C5F08`,
//! Sapien `0x66E3F0`) calls `traverse_cluster` (MCC `0x896530`, HCEX
//! `0x837C57D8`) on the camera's cluster with the projection's rectangle:
//!
//! ```text
//! traverse_cluster(c, R):
//!     visited[c] = 1;  rendered[c].clip_rect ∪= bounds(R)
//!     for each portal P of c, o = the other cluster:
//!         skip o when visited (on the current path) or not in the camera cluster's PVS row
//!         s = +1 when c is P's back cluster, else −1
//!         the camera within 0.1 of P's plane     → traverse_cluster(o, R)
//!         the camera behind P (distance·s ≤ 0)   → skip
//!         H = P's vertices in camera space, clipped to the near plane, projected; reversed when s = −1
//!         fewer than 3 points                    → skip
//!         every vertex beyond z_far              → skip (only while no sky model is visible)
//!         Q = R ∩ H (tolerance 0.0003)           → traverse_cluster(o, Q) when Q has points;
//!                                                  on failure traverse_cluster(o, R)
//!     visited[c] = 0
//! ```
//!
//! Each rendered cluster (≤ 128) is then seen through one frustum built from
//! the bounds of every region that reached it; an empty rectangle gives the
//! whole frustum (`render_camera_build_clipped_frustum_bounds`, MCC
//! `0x827B20`). The caller passes `z_far: None` while the camera cluster's
//! sky has a model, which turns the far test off as the game does.

use blam_tags::math::{RealPoint2d, RealRectangle2d};

use crate::structures::structure_bsp_constants::ClusterReference;
use crate::visibility::visibility_collection::{BspPortals, PortalGraph, VisibilityRegion, VisibilityRules, VisibleCluster};
use crate::visibility::visibility_portal_traversal::convex_hull2d_intersect;
use crate::visibility::visibility_projections_and_volumes::{
    NULL_RECTANGLE2D, ProjectionBasis, VisibilityProjection, bounds_of, plane_distance, rectangle_enclose_rectangle,
    visibility_volume_build,
};

/// The camera within this of a portal's plane passes the region through
/// unchanged (`portal_hull_from_points`, MCC `0x894F10`).
pub const PORTAL_NEAR_SIDE_DISTANCE: f32 = 0.1;
/// MCC's hull intersection tolerance in the walk (HCEX: 0.0001).
pub const PORTAL_INTERSECTION_TOLERANCE: f32 = 0.0003;
/// `convex_polygon3d_clip_to_plane`'s tolerance for the near-plane clip.
const NEAR_CLIP_TOLERANCE: f32 = 0.0001;
/// `convex_hull2d_intersect`'s buffer: a longer output fails.
const INTERSECTION_BUFFER: usize = 512;

/// The CE walk from `start`. Only the start's BSP is walked (Halo CE has one
/// BSP loaded at a time).
pub(crate) fn visibility_build_region_halo1(
    g: &PortalGraph,
    rules: &VisibilityRules,
    proj: &VisibilityProjection,
    start: ClusterReference,
) -> VisibilityRegion {
    let mut region = VisibilityRegion::default();
    let Some(b) = g.bsp(start.bsp) else { return region };
    if start.cluster as usize >= b.clusters.len() {
        return region;
    }
    let basis = ProjectionBasis::new(proj);
    let mut walk = Walk {
        g,
        b,
        basis: &basis,
        camera: start,
        visited: vec![false; b.clusters.len()],
        rendered: Vec::new(),
        rendered_index: vec![None; b.clusters.len()],
        max_rendered: rules.limits.region_clusters,
        max_points: rules.limits.points_per_hull,
        overflowed: false,
    };
    walk.traverse_cluster(start.cluster, &basis.hull());
    region.overflowed = walk.overflowed;
    for (cluster, rect) in walk.rendered {
        // An empty or degenerate rectangle becomes the whole frustum.
        let bounds = if rect.x0 < rect.x1 && rect.y0 < rect.y1 { rect } else { basis.bounds };
        let first_volume = region.volumes.len() as u16;
        let mut volume_count = 0;
        if let Some(mut v) = visibility_volume_build(&basis, &bounds) {
            v.region_cluster = region.clusters.len() as u16;
            region.volumes.push(v);
            volume_count = 1;
        }
        region.clusters.push(VisibleCluster { cluster: ClusterReference { bsp: start.bsp, cluster }, first_volume, volume_count });
    }
    region
}

struct Walk<'a> {
    g: &'a PortalGraph,
    b: &'a BspPortals,
    basis: &'a ProjectionBasis,
    camera: ClusterReference,
    visited: Vec<bool>,
    rendered: Vec<(u16, RealRectangle2d)>,
    rendered_index: Vec<Option<usize>>,
    max_rendered: usize,
    max_points: usize,
    overflowed: bool,
}

impl Walk<'_> {
    fn traverse_cluster(&mut self, c: u16, region: &[RealPoint2d]) {
        let ci = c as usize;
        self.visited[ci] = true;
        let index = match self.rendered_index[ci] {
            Some(i) => Some(i),
            None if self.rendered.len() < self.max_rendered => {
                self.rendered.push((c, NULL_RECTANGLE2D));
                self.rendered_index[ci] = Some(self.rendered.len() - 1);
                Some(self.rendered.len() - 1)
            }
            None => {
                self.overflowed = true;
                None
            }
        };
        if let Some(i) = index {
            rectangle_enclose_rectangle(&mut self.rendered[i].1, &bounds_of(region));
        }
        let b = self.b;
        for &p in &b.clusters[ci].portals {
            let portal = &b.portals[p as usize];
            let other = if portal.front == c { portal.back } else { portal.front };
            if other as usize >= self.visited.len() || self.visited[other as usize] {
                continue;
            }
            let to = ClusterReference { bsp: self.camera.bsp, cluster: other };
            if self.g.pvs_test(self.camera, to, false) == Some(false) {
                continue;
            }
            let s = if portal.front != c { 1.0 } else { -1.0 };
            let distance = plane_distance(&portal.plane, self.basis.origin) * s;
            if distance.abs() < PORTAL_NEAR_SIDE_DISTANCE {
                self.traverse_cluster(other, region);
                continue;
            }
            if distance <= 0.0 {
                continue;
            }
            let Some(hull) = self.portal_hull(portal, s) else { continue };
            if let Some(far) = self.basis.far_distance {
                let beyond = portal.vertices.iter().all(|&v| (v - self.basis.origin).dot(self.basis.forward) > far);
                if beyond {
                    continue;
                }
            }
            match convex_hull2d_intersect(region, &hull, INTERSECTION_BUFFER, PORTAL_INTERSECTION_TOLERANCE, true) {
                Some(q) if !q.is_empty() => self.traverse_cluster(other, &q),
                Some(_) => {}
                // "portal intersection failed.": the region passes unclipped.
                None => self.traverse_cluster(other, region),
            }
        }
        self.visited[ci] = false;
    }

    /// `portal_hull_from_points` past the side tests: the portal in camera
    /// space, clipped to the near plane, projected, its order kept for
    /// `s = +1` and reversed for `s = −1`; `None` under 3 points.
    fn portal_hull(&self, portal: &crate::visibility::visibility_collection::Portal, s: f32) -> Option<Vec<RealPoint2d>> {
        let vertices = &portal.vertices[..portal.vertices.len().min(self.max_points)];
        let view: Vec<_> = vertices.iter().map(|&v| self.basis.to_basis(v)).collect();
        // Keep z ≤ −near (the screen plane), within the tolerance.
        let shifted: Vec<_> = view.iter().map(|p| blam_tags::math::RealPoint3d { z: p.z + self.basis.near_distance, ..*p }).collect();
        let clipped = crate::visibility::visibility_portal_traversal::clip_polygon_to_z(&shifted, -NEAR_CLIP_TOLERANCE, self.max_points);
        let mut hull: Vec<RealPoint2d> = clipped
            .iter()
            .map(|p| {
                let z = p.z - self.basis.near_distance;
                RealPoint2d { x: p.x * (-1.0 / z), y: p.y * (-1.0 / z) }
            })
            .collect();
        if s < 0.0 {
            hull.reverse();
        }
        (hull.len() >= 3).then_some(hull)
    }
}

/// The mirror `view` sees (`structure_visibility_find_mirror` MCC
/// `0x896110`): the last mirror whose polygon is not wholly outside one of
/// the view's frustum planes. The game walks the camera cluster's PVS; this
/// takes every cluster of the active BSPs (a mirror behind a wall still
/// renders its view, which only costs time: the reflection pass draws only
/// where a mirror surface is drawn).
pub fn visible_mirror(assembly: &crate::scenario::scenario_level_assembly_halo1::Halo1LevelAssembly, view: &crate::render::render_view::View) -> Option<[f32; 4]> {
    let frustum = view.frustum();
    let mut found = None;
    for cluster in assembly.bsps.iter().flat_map(|bsp| bsp.clusters.iter()) {
        for mirror in &cluster.mirrors {
            if mirror.vertices.is_empty() {
                continue;
            }
            let outside = frustum.iter().any(|p| mirror.vertices.iter().all(|v| p[0] * v[0] + p[1] * v[1] + p[2] * v[2] - p[3] > 0.0));
            if !outside {
                found = Some(mirror.plane);
            }
        }
    }
    found
}
