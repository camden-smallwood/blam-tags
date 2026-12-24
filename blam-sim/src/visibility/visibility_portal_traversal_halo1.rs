//! Halo CE's portal walk: depth first, with the PVS pre-test and the 0.1
//! near-side rule. No Ares counterpart.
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

use std::borrow::Cow;

use blam_tags::math::real_math::{Aabb, BoundingSphere, Plane, SphereTest, plane_distance as array_plane_distance, sphere_test};
use blam_tags::math::{RealPlane3d, RealPoint2d, RealPoint3d, RealRectangle2d};

use crate::render::render_view::View;
use crate::scenario::scenario_level_assembly_halo1::{Halo1Cluster, Halo1Mirror};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::visibility::visibility_collection::{BspPortals, PortalGraph, VisibilityRegion, VisibilityRules, VisibleCluster};
use crate::visibility::visibility_portal_traversal::{clip_polygon_to_plane, clip_polygon_to_z, convex_hull2d_intersect};
use crate::visibility::visibility_projections_and_volumes::{
    NULL_RECTANGLE2D, ProjectionBasis, VisibilityProjection, VisibilityVolume, bounds_of, plane_distance, rectangle_enclose_rectangle,
    visibility_volume_build,
};

/// The camera within this of a portal's plane passes the region through
/// unchanged (`portal_hull_from_points`, MCC `0x894F10`).
pub const PORTAL_NEAR_SIDE_DISTANCE: f32 = 0.1;
/// MCC's hull intersection tolerance in the walk (HCEX: 0.0001).
pub const PORTAL_INTERSECTION_TOLERANCE: f32 = 0.0003;
/// `convex_polygon3d_clip_to_plane`'s tolerance for the near-plane clip.
const NEAR_CLIP_TOLERANCE: f32 = 0.0001;
const MIRROR_INTERSECTION_TOLERANCE: f32 = 0.0001;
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
    walk_region(g, rules, &ProjectionBasis::new(proj), start, None)
}

fn walk_region(
    g: &PortalGraph,
    rules: &VisibilityRules,
    basis: &ProjectionBasis,
    start: ClusterReference,
    mirror_near: Option<Plane>,
) -> VisibilityRegion {
    let mut region = VisibilityRegion::default();
    let Some(b) = g.bsp(start.bsp) else { return region };
    if start.cluster as usize >= b.clusters.len() {
        return region;
    }
    let mut walk = Walk {
        g,
        b,
        basis,
        camera: start,
        mirror_near,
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
        if let Some(mut v) = visibility_volume_build(basis, &bounds) {
            v.region_cluster = region.clusters.len() as u16;
            region.volumes.push(v);
            volume_count = 1;
        }
        region.clusters.push(VisibleCluster { cluster: ClusterReference { bsp: start.bsp, cluster }, first_volume, volume_count });
    }
    region
}

/// Give the clusters' volumes the camera's finite far plane and the box about
/// them. A visible sky model stops only the portals' far test: lights, flares
/// and effects are still collected through finite volumes (Sapien `0x66FC20`
/// builds them, `0x66FAC0` tests spheres in them).
pub fn limit_volumes(region: &mut VisibilityRegion, projection: &VisibilityProjection, far: f32) {
    let basis = ProjectionBasis::new(&VisibilityProjection { z_far: Some(far), ..*projection });
    for volume in &mut region.volumes {
        let Some(limited) = visibility_volume_build(&basis, &volume.frustum_bounds) else { continue };
        let world_bounds = Some(Aabb::from_points(limited.world_vertices.map(|p| [p.x, p.y, p.z])));
        *volume = VisibilityVolume { region_cluster: volume.region_cluster, world_bounds, ..limited };
    }
}

fn view_basis(view: &View, near: f32, far: Option<f32>) -> ProjectionBasis {
    let [i, j, k] = view.forward;
    let mut basis = ProjectionBasis::new(&VisibilityProjection {
        position: point(view.position),
        forward: blam_tags::math::RealVector3d { i, j, k },
        up: blam_tags::math::RealVector3d { i: view.view[0][1], j: view.view[1][1], k: view.view[2][1] },
        tan_half: [view.projection[0][0].recip(), view.projection[1][1].recip()],
        z_near: near,
        z_far: far,
    });
    let [x, y] = [view.projection[2][0] / view.projection[0][0], view.projection[2][1] / view.projection[1][1]];
    basis.bounds.x0 += x;
    basis.bounds.x1 += x;
    basis.bounds.y0 += y;
    basis.bounds.y1 += y;
    basis
}

fn point([x, y, z]: [f32; 3]) -> RealPoint3d {
    RealPoint3d { x, y, z }
}

/// The rendered clusters in order of first visit (`structure_visibility_compute`).
#[derive(Debug, Clone, Default)]
pub struct CeVisibility {
    pub clusters: Vec<CeClusterHit>,
}

impl CeVisibility {
    /// Build the frusta from the CE walk's union of the regions that reached
    /// each cluster. A visible sky model skips the portal far test, but the
    /// rendered clusters still use the camera's finite, fog-clamped `z_far`.
    pub fn from_region(region: &VisibilityRegion, projection: &VisibilityProjection, z_far: f32) -> Self {
        let basis = ProjectionBasis::new(&VisibilityProjection { z_far: Some(z_far), ..*projection });
        Self::from_basis(region, &basis, None)
    }

    fn from_basis(region: &VisibilityRegion, basis: &ProjectionBasis, mirror_near: Option<Plane>) -> Self {
        let clusters = region.clusters.iter().filter_map(|reached| {
            let bounds = region.cluster_volumes(reached).first().map_or(&basis.bounds, |volume| &volume.frustum_bounds);
            let frustum = visibility_volume_build(basis, bounds)?;
            let mut planes = frustum.planes.map(|p| [p.i, p.j, p.k, p.d]);
            if let Some(near) = mirror_near {
                planes[4] = near;
            }
            Some(CeClusterHit {
                cluster: reached.cluster,
                planes,
                // `render_camera_build_frustum` (MCC 0x827C90) encloses just
                // the four far corners and the eye.
                world_bounds: Aabb::from_points(frustum.world_vertices.map(|p| [p.x, p.y, p.z])),
            })
        }).collect();
        Self { clusters }
    }

    pub fn cluster(&self, cluster: ClusterReference) -> Option<&CeClusterHit> {
        self.clusters.iter().find(|hit| hit.cluster == cluster)
    }
}

/// One rendered CE cluster and its clipped frustum.
#[derive(Debug, Clone)]
pub struct CeClusterHit {
    pub cluster: ClusterReference,
    planes: [Plane; 6],
    world_bounds: Aabb,
}

impl CeClusterHit {
    fn overlaps(&self, bounds: &Aabb) -> bool {
        !(0..3).any(|axis| bounds.min[axis] > self.world_bounds.max[axis] || bounds.max[axis] < self.world_bounds.min[axis])
    }

    /// The subcluster test (`render_frustum_cube_visible`, MCC 0x82A660,
    /// third argument false): the frustum AABB and the four side planes.
    pub fn cube_visible(&self, bounds: &Aabb) -> bool {
        !bounds.is_empty() && self.overlaps(bounds) && !self.planes[..4].iter().any(|plane| {
            // All eight corners are outside exactly when the nearest is.
            let nearest = std::array::from_fn(|axis| if plane[axis] < 0.0 { bounds.max[axis] } else { bounds.min[axis] });
            array_plane_distance(plane, nearest) > 0.0
        })
    }

    /// The legacy surface-list test (MCC 0x82AD60). Its point helper
    /// (0x82A000) sets only four side outcodes. Reject only if all three
    /// vertices are strictly outside the same side.
    pub fn triangle_visible(&self, corners: &[[f32; 3]; 3]) -> bool {
        !self.planes[..4].iter().any(|plane| corners.iter().all(|&corner| array_plane_distance(plane, corner) > 0.0))
    }

    /// The object/light test (`render_frustum_sphere_visible`, MCC 0x82AB20):
    /// the frustum AABB and all six planes.
    pub fn sphere_visible(&self, sphere: &BoundingSphere) -> bool {
        let bounds = Aabb {
            min: sphere.center.map(|c| c - sphere.radius),
            max: sphere.center.map(|c| c + sphere.radius),
        };
        self.overlaps(&bounds) && sphere_test(&self.planes, sphere) != SphereTest::Outside
    }
}

struct Walk<'a> {
    g: &'a PortalGraph,
    b: &'a BspPortals,
    basis: &'a ProjectionBasis,
    camera: ClusterReference,
    mirror_near: Option<Plane>,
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
            let Some(portal) = b.portals.get(p as usize) else { continue };
            let other = if portal.front == c { portal.back } else { portal.front };
            if other as usize >= self.visited.len() || self.visited[other as usize] {
                continue;
            }
            let to = ClusterReference { bsp: self.camera.bsp, cluster: other };
            if self.g.pvs_test(self.camera, to, false) == Some(false) {
                continue;
            }
            let s = if portal.front != c { 1.0 } else { -1.0 };
            let hull = match portal_hull(self.basis, &portal.plane, &portal.vertices, s, self.mirror_near, self.max_points) {
                PortalHull::Near => {
                    self.traverse_cluster(other, region);
                    continue;
                }
                PortalHull::Rejected => continue,
                PortalHull::Projected(hull) => hull,
            };
            if let Some(far) = self.basis.far_distance {
                let beyond = portal.vertices.iter().all(|&v| (v - self.basis.origin).dot(self.basis.forward) > far);
                if beyond {
                    continue;
                }
            }
            match convex_hull2d_intersect(region, Cow::Owned(hull), INTERSECTION_BUFFER, PORTAL_INTERSECTION_TOLERANCE, true) {
                Some(q) if !q.is_empty() => self.traverse_cluster(other, &q),
                Some(_) => {}
                // "portal intersection failed.": the region passes unclipped.
                None => self.traverse_cluster(other, region),
            }
        }
        self.visited[ci] = false;
    }
}

enum PortalHull {
    Rejected,
    Near,
    Projected(Vec<RealPoint2d>),
}

/// `portal_hull_from_points` (MCC 0x894F10), shared by portals and mirrors.
fn portal_hull(
    basis: &ProjectionBasis,
    plane: &RealPlane3d,
    vertices: &[RealPoint3d],
    side: f32,
    mirror_near: Option<Plane>,
    max_points: usize,
) -> PortalHull {
    let distance = plane_distance(plane, basis.origin) * side;
    if distance.abs() < PORTAL_NEAR_SIDE_DISTANCE {
        return PortalHull::Near;
    }
    if distance <= 0.0 {
        return PortalHull::Rejected;
    }
    match project_hull(basis, vertices, side, mirror_near, max_points) {
        Some(hull) => PortalHull::Projected(hull),
        None => PortalHull::Rejected,
    }
}

fn project_hull(
    basis: &ProjectionBasis,
    vertices: &[RealPoint3d],
    side: f32,
    mirror_near: Option<Plane>,
    max_points: usize,
) -> Option<Vec<RealPoint2d>> {
    let vertices = &vertices[..vertices.len().min(max_points)];
    let world;
    let vertices = if let Some(near) = mirror_near {
        world = clip_polygon_to_plane(vertices, max_points, |v| {
            NEAR_CLIP_TOLERANCE - array_plane_distance(&near, [v.x, v.y, v.z])
        });
        &world[..]
    } else {
        vertices
    };
    let view: Vec<_> = vertices.iter().map(|&v| basis.to_basis(v)).collect();
    // Even with an oblique near plane, only points in front of the eye
    // can be projected into tangent space.
    let near = (basis.near_distance - NEAR_CLIP_TOLERANCE).max(NEAR_CLIP_TOLERANCE);
    let clipped = clip_polygon_to_z(&view, near, max_points);
    if clipped.len() < 3 {
        return None;
    }
    let mut hull: Vec<_> = clipped.iter().map(|p| RealPoint2d { x: p.x / -p.z, y: p.y / -p.z }).collect();
    if (side < 0.0) != mirror_near.is_some() {
        hull.reverse();
    }
    Some(hull)
}

/// The last mirror in the real camera cluster's PVS whose hull intersects the
/// projection rectangle, or whose plane the eye is on
/// (`structure_visibility_find_mirror`, MCC 0x896110).
pub fn visible_mirror<'a>(
    clusters: &'a [Halo1Cluster],
    graph: &PortalGraph,
    camera: ClusterReference,
    view: &View,
    z_near: f32,
) -> Option<(ClusterReference, &'a Halo1Mirror)> {
    let basis = view_basis(view, z_near, None);
    let screen = basis.hull();
    let max_points = VisibilityRules::HALO1.limits.points_per_hull;
    let mut found = None;
    for (index, cluster) in clusters.iter().enumerate() {
        let reference = ClusterReference { bsp: camera.bsp, cluster: index as u16 };
        // The game has no BSP without its rows (tag_test `0x8915D0` asserts
        // them); one here hides nothing, as in the portal walk.
        if graph.pvs_test(camera, reference, false) == Some(false) {
            continue;
        }
        for mirror in &cluster.mirrors {
            if mirror.vertices.len() < 3 {
                continue;
            }
            let [i, j, k, d] = mirror.plane;
            let vertices: Vec<_> = mirror.vertices.iter().copied().map(point).collect();
            let taken = match portal_hull(&basis, &RealPlane3d { i, j, k, d }, &vertices, 1.0, None, max_points) {
                PortalHull::Rejected => false,
                // An eye on the mirror's plane, on either side of it, takes
                // the mirror with no test against the screen.
                PortalHull::Near => true,
                PortalHull::Projected(hull) => {
                    convex_hull2d_intersect(&screen, Cow::Owned(hull), INTERSECTION_BUFFER, MIRROR_INTERSECTION_TOLERANCE, true)
                        .is_some_and(|points| !points.is_empty())
                }
            };
            if taken {
                found = Some((reference, mirror));
            }
        }
    }
    found
}

/// Walk from the mirror's owning cluster. `near` faces out of the visible
/// half-space; sky and far distance come from the real camera.
pub fn mirrored_visibility(
    graph: &PortalGraph,
    start: ClusterReference,
    view: &View,
    near: Plane,
    z_far: f32,
    sky_visible: bool,
) -> CeVisibility {
    let mut basis = view_basis(view, 0.0, (!sky_visible).then_some(z_far));
    // The reflected walk reverses winding. Its tangent-space up axis is
    // reflected without the target's vertical storage flip.
    basis.up = basis.up * -1.0;
    (basis.bounds.y0, basis.bounds.y1) = (-basis.bounds.y1, -basis.bounds.y0);
    let region = walk_region(graph, &VisibilityRules::HALO1, &basis, start, Some(near));
    basis.far_distance = Some(z_far);
    CeVisibility::from_basis(&region, &basis, Some(near))
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::math::RealVector3d;
    use crate::render::render_view::{look_along, reversed_projection};
    use crate::visibility::visibility_collection::{ClusterPortals, ClusterPvs, Portal};

    fn cluster(cluster: u16) -> ClusterReference {
        ClusterReference { bsp: 0, cluster }
    }

    fn graph(rows: &[u32], portals: Vec<Portal>) -> PortalGraph {
        let mut clusters = vec![ClusterPortals::default(); rows.len()];
        for (index, portal) in portals.iter().enumerate() {
            clusters[usize::from(portal.front)].portals.push(index as u16);
            clusters[usize::from(portal.back)].portals.push(index as u16);
        }
        let pvs = ClusterPvs { cluster_count: rows.len(), rows: rows.to_vec(), doors_closed: None };
        PortalGraph {
            bsps: vec![BspPortals { clusters, portals, pvs: Some(pvs), ..Default::default() }],
            ..Default::default()
        }
    }

    fn view(x: f32, forward: [f32; 3], up: [f32; 3]) -> View {
        let position = [x, 0.0, 0.0];
        View {
            position,
            forward,
            view: look_along(position, forward, up),
            projection: reversed_projection(std::f32::consts::FRAC_PI_2, 1.0, 0.01, None),
            size: [256; 2],
            fov_scale: 1.0,
            observer_scale: 1.0,
            projection_lod: None,
        }
    }

    fn quad(x: f32, y: f32) -> Vec<[f32; 3]> {
        [(y - 0.25, -0.25), (y + 0.25, -0.25), (y + 0.25, 0.25), (y - 0.25, 0.25)]
            .map(|(y, z)| [x, y, z]).to_vec()
    }

    #[test]
    fn mirror_discovery_uses_the_real_pvs_and_the_last_facing_screen_hull() {
        let mirror = |x, y, normal| Halo1Mirror {
            plane: [normal, 0.0, 0.0, x * normal],
            shader: None,
            vertices: quad(x, y),
        };
        let clusters = [
            Halo1Cluster { mirrors: vec![mirror(0.0, 0.0, 1.0)], ..Default::default() },
            Halo1Cluster { mirrors: vec![
                mirror(0.5, 0.0, 1.0),
                mirror(0.75, 0.0, -1.0),
                mirror(1.0, 20.0, 1.0),
            ], ..Default::default() },
            Halo1Cluster { mirrors: vec![mirror(1.5, 0.0, 1.0)], ..Default::default() },
        ];
        let graph = graph(&[0b011, 0b011, 0b100], Vec::new());
        let camera = view(2.0, [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        let (owner, selected) = visible_mirror(&clusters, &graph, cluster(0), &camera, 0.01).unwrap();
        assert_eq!(owner, cluster(1));
        assert_eq!(selected.plane[3], 0.5);

        // Without its rows a BSP hides no mirror: cluster 2's is the last.
        let mut unlisted = graph;
        unlisted.bsps[0].pvs = None;
        let (owner, _) = visible_mirror(&clusters, &unlisted, cluster(0), &camera, 0.01).unwrap();
        assert_eq!(owner, cluster(2));
    }

    #[test]
    fn an_eye_on_a_mirrors_plane_takes_it_wherever_it_is_on_the_screen() {
        // A mirror far off to the side, facing up x, and an eye `distance`
        // in front of its plane.
        let clusters = [Halo1Cluster {
            mirrors: vec![Halo1Mirror { plane: [1.0, 0.0, 0.0, 0.0], shader: None, vertices: quad(0.0, 20.0) }],
            ..Default::default()
        }];
        let graph = graph(&[0b1], Vec::new());
        for (distance, taken) in [(0.05, true), (-0.05, true), (0.2, false), (-0.2, false)] {
            let camera = view(distance, [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
            let found = visible_mirror(&clusters, &graph, cluster(0), &camera, 0.01);
            assert_eq!(found.is_some(), taken, "{distance}");
        }
    }

    #[test]
    fn mirror_walk_uses_its_own_pvs_and_clips_later_portals_to_the_reached_region() {
        let portal = |front, back, x, y| Portal {
            front, back,
            plane: RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: x },
            vertices: quad(x, y).into_iter().map(point).collect(),
            flags: Default::default(),
            centroid: point([x, y, 0.0]),
            radius: 0.36,
        };
        let graph = graph(&[0b00011, 0b10111, 0b11110, 0b01100, 0b10110], vec![
            portal(1, 2, 1.0, 0.0),
            portal(2, 3, 2.0, 0.0), // Inside the first hull, excluded by the mirror's PVS.
            portal(2, 4, 2.0, 1.5), // In the PVS but outside the first hull.
            portal(1, 0, -0.5, 0.0), // Between the reflected eye and the mirror plane.
        ]);
        let reflected = view(-1.0, [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]);
        let near = [-1.0, 0.0, 0.0, 0.0];
        let walk = |graph: &PortalGraph| mirrored_visibility(graph, cluster(1), &reflected, near, 20.0, false);
        let visibility = walk(&graph);
        let reached = |visibility: &CeVisibility| visibility.clusters.iter().map(|hit| hit.cluster.cluster).collect::<Vec<_>>();
        assert_eq!(reached(&visibility), [1, 2]);
        let hit = visibility.cluster(cluster(1)).unwrap();
        assert!(!hit.sphere_visible(&BoundingSphere { center: [-0.3, 0.0, 0.0], radius: 0.05 }));

        let mut graph = graph;
        graph.bsps[0].pvs.as_mut().unwrap().rows[1] |= 1 << 3;
        assert_eq!(reached(&walk(&graph)), [1, 2, 3], "a portal inside the first hull survives the reflected winding");
        let short_walk = |sky| mirrored_visibility(&graph, cluster(1), &reflected, near, 1.5, sky);
        assert_eq!(reached(&short_walk(false)), [1]);
        let with_sky = short_walk(true);
        assert_eq!(reached(&with_sky), [1, 2, 3]);
        assert!(!with_sky.cluster(cluster(2)).unwrap().sphere_visible(&BoundingSphere { center: [1.2, 0.0, 0.0], radius: 0.05 }));
    }

    #[test]
    fn rendered_cluster_uses_its_clip_rectangle_and_finite_camera_range() {
        let projection = VisibilityProjection {
            position: RealPoint3d::default(),
            forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
            up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            tan_half: [1.0, 1.0],
            z_near: 1.0,
            z_far: None, // The sky suppresses the far test during the walk.
        };
        let basis = ProjectionBasis::new(&projection);
        let bounds = RealRectangle2d { x0: 0.0, x1: 0.5, y0: -0.5, y1: 0.5 };
        let cluster = ClusterReference { bsp: 0, cluster: 1 };
        let mut region = VisibilityRegion::default();
        region.clusters.push(VisibleCluster { cluster, first_volume: 0, volume_count: 1 });
        region.volumes.push(visibility_volume_build(&basis, &bounds).unwrap());

        let visibility = CeVisibility::from_region(&region, &projection, 20.0);
        let hit = visibility.cluster(cluster).unwrap();
        let cube = |point| Aabb::from_points([point]);
        let sphere = |center| BoundingSphere { center, radius: 0.05 };
        let inside = [10.0, -2.0, 0.0];
        assert!(hit.cube_visible(&cube(inside)));
        assert!(hit.sphere_visible(&sphere(inside)));
        for outside in [[10.0, -7.0, 0.0], [21.0, -2.0, 0.0]] {
            assert!(!hit.cube_visible(&cube(outside)));
            assert!(!hit.sphere_visible(&sphere(outside)));
        }
        let before_near = [0.5, -0.1, 0.0];
        assert!(hit.cube_visible(&cube(before_near)));
        assert!(!hit.sphere_visible(&sphere(before_near)));
        let triangle = |[x, y, z]: [f32; 3]| [[x, y, z], [x, y - 0.01, z], [x, y, z + 0.01]];
        assert!(hit.triangle_visible(&triangle(before_near)));
        assert!(hit.triangle_visible(&triangle([21.0, -2.0, 0.0])));
        assert!(!hit.triangle_visible(&triangle([10.0, -7.0, 0.0])));
        // This sphere reaches each plane's half-space individually, but
        // falls outside the frustum's world AABB on the y axis.
        let beyond_corner = BoundingSphere { center: [20.0, -10.08, 0.0], radius: 0.075 };
        assert_ne!(sphere_test(&hit.planes, &beyond_corner), SphereTest::Outside);
        assert!(!hit.sphere_visible(&beyond_corner));
    }
}
