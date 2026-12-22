//! The per-frame portal walk, Halo 2 onward, within each family's limits
//! (Ares `visibility/visibility_portal_traversal.cpp`): Halo 3 and ODST with
//! audio clusters, Reach and Halo 4 with root clusters. Owned by package
//! E-D.
//!
//! The walk (`visibility_build_region_from_projections`, H3 MCC
//! `0x18025487C`, ODST `0x14082CEA0`, Reach 360 `0x830493D8`, Halo 4 MCC
//! `0x140758D70`, Halo 2 MCC `0x679DB0`) is breadth first over *working
//! portals*, each a convex hull in the camera's tangent space:
//!
//! 1. The seed is the camera's cluster with the projection's hull.
//! 2. For each portal of a dequeued working portal's cluster, the portal is
//!    transformed into camera space, clipped to `z ≤ −1/128` and projected;
//!    its *facing* comes from the camera's distance to the portal's plane.
//!    A portal is crossed when its facing and one-way flags allow it, its
//!    bounds overlap the working portal's, it is not already on the working
//!    portal's parent chain, it is active (doors), and the two hulls meet in
//!    at least three points. The far cluster gets a new working portal with
//!    the intersection.
//! 3. Per cluster, working portals whose bounds are nearly one rectangle
//!    merge (`visibility_merge_fudge_factor` 1.5).
//! 4. Each cluster reached becomes a region cluster, with one volume per
//!    surviving working portal, built from its bounds rectangle.
//!
//! The families differ in what the step-2 tests read (see
//! [`visibility_build_region`]).

use std::borrow::Cow;
use std::collections::{HashMap, hash_map::Entry};

use blam_tags::math::{RealPoint2d, RealPoint3d, RealRectangle2d};

use crate::scenario::scenario_constants::BspIndex;
use blam_tags::game::GameFamily;
use crate::structures::cluster_partitions::{project_point3d, projection_from_vector3d};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::visibility::visibility_collection::{
    Portal, PortalGraph, SeamMode, VisibilityRegion, VisibilityRules, VisibleCluster,
};
use crate::visibility::visibility_portal_activation::PortalActivity;
use crate::visibility::visibility_projections_and_volumes::{
    NULL_RECTANGLE2D, ProjectionBasis, VisibilityProjection, bounds_of, plane_distance, polygon2d_from_bounds,
    rectangle_area, rectangle_enclose_rectangle, rectangle_expand, rectangles_intersect, visibility_volume_build,
};

/// `visibility_merge_fudge_factor` (H3 MCC `0x180E39000`; Halo 4 MCC
/// `0x14234CE80`).
pub const VISIBILITY_MERGE_FUDGE_FACTOR: f32 = 1.5;

/// The camera-space clip of a portal: `z ≤ −1/128` (`s_transformed_portal_cache`).
const PORTAL_CLIP_EPSILON: f32 = 0.0078125;
/// Within this of a portal's plane the camera is "in" the portal.
const PORTAL_FACING_EPSILON: f32 = 0.015625;
/// A degenerate portal's bounds grow by this.
const DEGENERATE_PORTAL_EXPANSION: f32 = 0.00390625;
/// `k_real_epsilon`: the hull intersection's and point tests' tolerance.
const REAL_EPSILON: f32 = 0.0001;

/// The clusters and volumes visible from `start` through open portals.
///
/// Per family:
/// - Halo 3 and ODST skip `no-way` portals; when audio clusters are on, a
///   walk starting in an audio cluster starts from its first non-audio
///   neighbour (`visiblility_find_best_initial_cluster_reference`), no
///   portal leads from a non-audio cluster into an audio one, and each
///   cluster reached also seeds non-traversed copies into its audio
///   neighbours. Working portals are copied across seams.
/// - Reach skips `no-way` portals; Halo 4 skips those that are not also
///   `door` portals (`traverse_portal`, Halo 4 360 `0x8385F4E8`). Both walk
///   root clusters: a root holds the portals of its whole seam-connected
///   set, a portal leading back into the same root is skipped, and every
///   member of a reached root joins the region with the root's volumes.
/// - Halo 2 tests no `no-way` flag (its activation closes those portals),
///   and crosses a degenerate portal whatever its one-way flags
///   (`build_working_portal_stack_traverse_portals`, MCC `0x677B70`).
/// - Halo CE runs its own walk
///   ([`crate::visibility::visibility_portal_traversal_halo1`]).
pub fn visibility_build_region(
    g: &PortalGraph,
    rules: &VisibilityRules,
    proj: &VisibilityProjection,
    start: ClusterReference,
    act: &PortalActivity,
) -> VisibilityRegion {
    if rules.family == GameFamily::Halo1 {
        return crate::visibility::visibility_portal_traversal_halo1::visibility_build_region_halo1(g, rules, proj, start);
    }
    let basis = ProjectionBasis::new(proj);
    let mut walk = Walk::new(g, rules, &basis, act);
    let start = if rules.audio { find_best_initial_cluster(g, start) } else { start };
    let start = if rules.seams == SeamMode::RootCluster { g.seams.root(start) } else { start };
    if g.bsp(start.bsp).is_none_or(|b| start.cluster as usize >= b.clusters.len()) {
        return VisibilityRegion::default();
    }
    walk.seed(start);
    walk.traverse();
    walk.merge();
    walk.build_region()
}

/// One step of a traced walk: the portal crossed, the cluster it led to,
/// how the portal faced the camera, and the hull's bounds after the step.
#[derive(Debug, Clone, PartialEq)]
pub struct TracedStep {
    pub bsp: BspIndex,
    pub portal: u16,
    pub to: ClusterReference,
    pub facing: &'static str,
    pub bounds: RealRectangle2d,
}

/// The portal chain of the first working portal the walk pushed into
/// `target` (from the start, or from a seam or audio copy), for debugging a
/// region; `None` when the walk never reaches it. Halo 2 onward.
pub fn visibility_trace_path(
    g: &PortalGraph,
    rules: &VisibilityRules,
    proj: &VisibilityProjection,
    start: ClusterReference,
    act: &PortalActivity,
    target: ClusterReference,
) -> Option<Vec<TracedStep>> {
    let basis = ProjectionBasis::new(proj);
    let mut walk = Walk::new(g, rules, &basis, act);
    let start = if rules.audio { find_best_initial_cluster(g, start) } else { start };
    let start = if rules.seams == SeamMode::RootCluster { g.seams.root(start) } else { start };
    g.bsp(start.bsp).filter(|b| (start.cluster as usize) < b.clusters.len())?;
    walk.seed(start);
    walk.traverse();
    let mut i = walk.stack.iter().position(|w| w.cluster == target)?;
    let mut steps = Vec::new();
    loop {
        let w = &walk.stack[i];
        if let Some((bsp, p)) = w.portal {
            let facing = match walk.cache.get(&(bsp, p)).map(|t| t.facing) {
                Some(Facing::Above) => "above",
                Some(Facing::Below) => "below",
                Some(Facing::Degenerate) => "degenerate",
                Some(Facing::None) => "none",
                None => "?",
            };
            steps.push(TracedStep { bsp, portal: p, to: w.cluster, facing, bounds: w.bounds });
        }
        match w.parent {
            Some(parent) => i = parent,
            None => break,
        }
    }
    steps.reverse();
    Some(steps)
}

/// A start in an audio cluster moves to the first neighbour across its
/// portals that is not one (H3 MCC `0x18025464C`, ODST `0x14082DDA0`).
fn find_best_initial_cluster(g: &PortalGraph, start: ClusterReference) -> ClusterReference {
    if !g.audio.is_audio(start) {
        return start;
    }
    let Some(b) = g.bsp(start.bsp) else { return start };
    let Some(cluster) = b.clusters.get(start.cluster as usize) else { return start };
    for &p in &cluster.portals {
        let portal = &b.portals[p as usize];
        let other = if portal.front == start.cluster { portal.back } else { portal.front };
        let other = ClusterReference { bsp: start.bsp, cluster: other };
        if !g.audio.is_audio(other) {
            return other;
        }
    }
    start
}

/// `_portal_facing_*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Facing {
    None,
    /// The camera is on the plane's negative side.
    Below,
    /// The camera is on the plane's positive side.
    Above,
    Degenerate,
}

/// `s_transformed_portal`.
#[derive(Debug)]
struct TransformedPortal {
    facing: Facing,
    nearest_z: f32,
    hull: Vec<RealPoint2d>,
    bounds: RealRectangle2d,
}

/// `s_working_portal`.
#[derive(Debug, Clone)]
struct WorkingPortal {
    parent: Option<usize>,
    portal: Option<(BspIndex, u16)>,
    cluster: ClusterReference,
    do_not_traverse: bool,
    hull: Vec<RealPoint2d>,
    bounds: RealRectangle2d,
    nearest_z: f32,
    killed: bool,
}

struct Walk<'a> {
    g: &'a PortalGraph,
    rules: &'a VisibilityRules,
    basis: &'a ProjectionBasis,
    act: &'a PortalActivity,
    stack: Vec<WorkingPortal>,
    points_used: usize,
    /// Each cluster's working portals, in insertion order (the game keeps a
    /// list with the newest first).
    by_cluster: HashMap<ClusterReference, Vec<usize>>,
    queue: std::collections::VecDeque<usize>,
    cache: HashMap<(BspIndex, u16), TransformedPortal>,
    cache_points: usize,
    overflowed: bool,
}

impl<'a> Walk<'a> {
    fn new(g: &'a PortalGraph, rules: &'a VisibilityRules, basis: &'a ProjectionBasis, act: &'a PortalActivity) -> Self {
        Walk {
            g,
            rules,
            basis,
            act,
            stack: Vec::new(),
            points_used: 0,
            by_cluster: HashMap::new(),
            queue: Default::default(),
            cache: HashMap::new(),
            cache_points: 0,
            overflowed: false,
        }
    }

    fn enqueue(&mut self, i: usize) {
        // A ring of `queue` entries holds one fewer.
        if self.queue.len() + 1 < self.rules.limits.queue {
            self.queue.push_back(i);
        } else {
            self.overflowed = true;
        }
    }

    fn insert(&mut self, c: ClusterReference, i: usize) {
        self.by_cluster.entry(c).or_default().push(i);
    }

    /// `copy_working_portal`.
    fn copy(&mut self, i: usize, cluster: ClusterReference, do_not_traverse: bool) -> Option<usize> {
        if self.stack.len() >= self.rules.limits.working_portals {
            self.overflowed = true;
            return None;
        }
        let mut copy = self.stack[i].clone();
        copy.cluster = cluster;
        copy.do_not_traverse = do_not_traverse;
        self.stack.push(copy);
        Some(self.stack.len() - 1)
    }

    /// The seed and its copies (`build_working_portal_stack_setup_seed_working_portal`
    /// and the seam and audio copies after it).
    fn seed(&mut self, start: ClusterReference) {
        let g = self.g;
        let hull = self.basis.hull();
        self.points_used += hull.len();
        self.stack.push(WorkingPortal {
            parent: None,
            portal: None,
            cluster: start,
            do_not_traverse: false,
            hull,
            bounds: self.basis.bounds,
            nearest_z: 0.0,
            killed: false,
        });
        self.insert(start, 0);
        self.enqueue(0);
        if self.rules.seams == SeamMode::CopyToMatched {
            for s in g.seams.connected_cluster_references(start, false) {
                if let Some(i) = self.copy(0, s, false) {
                    self.insert(s, i);
                    self.enqueue(i);
                }
            }
        }
        if self.rules.audio {
            for &n in g.audio.neighbors(start) {
                let n = ClusterReference { bsp: start.bsp, cluster: u16::from(n) };
                if let Some(i) = self.copy(0, n, true) {
                    self.insert(n, i);
                    self.enqueue(i);
                }
            }
        }
    }

    /// `build_working_portal_stack_traverse_portals`.
    fn traverse(&mut self) {
        let g = self.g;
        let rules = self.rules;
        while let Some(wi) = self.queue.pop_front() {
            if self.stack[wi].do_not_traverse {
                continue;
            }
            let current = self.stack[wi].cluster;
            let members = (rules.seams == SeamMode::RootCluster).then(|| g.seams.members(current));
            let portals = members
                .as_deref()
                .unwrap_or(std::slice::from_ref(&current))
                .iter()
                .filter_map(|m| {
                    let b = g.bsp(m.bsp)?;
                    let k = b.clusters.get(m.cluster as usize)?;
                    Some((b, k, m.cluster))
                })
                .flat_map(|(b, k, side)| k.portals.iter().map(move |&p| (b, p, side)));
            for (b, p, this_cluster) in portals {
                let bsp = b.index;
                let portal = &b.portals[p as usize];
                let other_cluster = if portal.back == this_cluster { portal.front } else { portal.back };
                let other = ClusterReference { bsp, cluster: other_cluster };
                match rules.family {
                    GameFamily::Halo3 => {
                        if portal.flags.no_way {
                            continue;
                        }
                        if rules.audio {
                            let here = g.audio.is_audio(ClusterReference { bsp, cluster: this_cluster });
                            if g.audio.is_audio(other) && !here {
                                continue;
                            }
                        }
                    }
                    GameFamily::Reach => {
                        if portal.flags.no_way || g.seams.root(other) == current {
                            continue;
                        }
                    }
                    GameFamily::Halo4 => {
                        if (portal.flags.no_way && !portal.flags.door) || g.seams.root(other) == current {
                            continue;
                        }
                    }
                    GameFamily::Halo2 | GameFamily::Halo1 => {}
                }
                let limits = rules.limits;
                // Consult the cap only on a miss: previously transformed
                // portals still traverse after the cache reaches its limit.
                let cache_count = self.cache.len();
                let t = match self.cache.entry((bsp, p)) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => {
                        if cache_count >= limits.transformed_portals
                            || limits.points.saturating_sub(self.cache_points) < limits.points_per_hull
                        {
                            self.overflowed = true;
                            continue;
                        }
                        let t = transform_portal(self.basis, portal, limits.points_per_hull);
                        self.cache_points += t.hull.len();
                        entry.insert(t)
                    }
                };
                let above = portal.front == this_cluster;
                let f = portal.flags;
                let pass = match t.facing {
                    Facing::Below => !above && !f.one_way,
                    Facing::Above => above && !f.one_way_reversed,
                    Facing::Degenerate => {
                        rules.family == GameFamily::Halo2
                            || (!f.one_way && !f.one_way_reversed)
                            || (f.one_way && above)
                            || (f.one_way_reversed && !above)
                    }
                    Facing::None => false,
                };
                if !pass
                    || !rectangles_intersect(&self.stack[wi].bounds, &t.bounds)
                    || Self::on_parent_chain(&self.stack, wi, (bsp, p))
                    || !self.act.portal_is_active(self.g, bsp, p)
                {
                    continue;
                }
                if self.stack.len() >= limits.working_portals || limits.points.saturating_sub(self.points_used) < limits.points_per_hull {
                    self.overflowed = true;
                    continue;
                }
                let hull = portal_hulls_intersect(&self.stack[wi].hull, &t.hull, limits.points_per_hull);
                if hull.len() < 3 {
                    continue;
                }
                let new_cluster = match rules.seams {
                    SeamMode::RootCluster => g.seams.root(other),
                    SeamMode::CopyToMatched => other,
                };
                self.points_used += hull.len();
                let bounds = bounds_of(&hull);
                let hull = hull.into_owned();
                let nearest_z = t.nearest_z;
                self.stack.push(WorkingPortal {
                    parent: Some(wi),
                    portal: Some((bsp, p)),
                    cluster: new_cluster,
                    do_not_traverse: false,
                    hull,
                    bounds,
                    nearest_z,
                    killed: false,
                });
                let ni = self.stack.len() - 1;
                self.insert(new_cluster, ni);
                self.enqueue(ni);
                if rules.seams == SeamMode::CopyToMatched {
                    for s in g.seams.connected_cluster_references(new_cluster, false) {
                        if let Some(i) = self.copy(ni, s, false) {
                            self.insert(s, i);
                            self.enqueue(i);
                        }
                    }
                }
                if rules.audio {
                    for &n in g.audio.neighbors(new_cluster) {
                        let n = ClusterReference { bsp: new_cluster.bsp, cluster: u16::from(n) };
                        if !self.cluster_on_parent_chain(ni, n)
                            && let Some(i) = self.copy(ni, n, true)
                        {
                            self.insert(n, i);
                            self.enqueue(i);
                        }
                    }
                }
            }
        }
    }

    /// `search_working_portal_parents`.
    fn on_parent_chain(stack: &[WorkingPortal], mut i: usize, portal: (BspIndex, u16)) -> bool {
        loop {
            let w = &stack[i];
            if w.portal == Some(portal) {
                return true;
            }
            match w.parent {
                Some(p) => i = p,
                None => return false,
            }
        }
    }

    /// `search_working_portal_parents_0`.
    fn cluster_on_parent_chain(&self, mut i: usize, cluster: ClusterReference) -> bool {
        loop {
            let w = &self.stack[i];
            if w.cluster == cluster {
                return true;
            }
            match w.parent {
                Some(p) => i = p,
                None => return false,
            }
        }
    }

    /// `build_working_portal_stack_merge_working_portals`: each working portal
    /// merges into the first later one of its cluster (newest first) whose
    /// combined bounds are under 1.5 times their summed areas.
    fn merge(&mut self) {
        let mut clusters: Vec<ClusterReference> = self.by_cluster.keys().copied().collect();
        clusters.sort_by_key(|c| (c.bsp, c.cluster));
        for c in clusters {
            let list = &self.by_cluster[&c];
            for (k, &wi) in list.iter().enumerate().rev() {
                for &oi in list[..k].iter().rev() {
                    let mut merged = self.stack[oi].bounds;
                    rectangle_enclose_rectangle(&mut merged, &self.stack[wi].bounds);
                    let summed = rectangle_area(&self.stack[wi].bounds) + rectangle_area(&self.stack[oi].bounds);
                    if rectangle_area(&merged) < summed * VISIBILITY_MERGE_FUDGE_FACTOR {
                        self.stack[wi].killed = true;
                        let z = self.stack[wi].nearest_z.min(self.stack[oi].nearest_z);
                        self.stack[oi].nearest_z = z;
                        self.stack[oi].bounds = merged;
                        break;
                    }
                }
            }
        }
    }

    /// `build_working_portal_stack_build_region`: working portals in push
    /// order; a cluster joins the region at its newest working portal, with
    /// a volume per surviving working portal.
    ///
    /// Reach and Halo 4 (root clusters; Reach Sapien `sub_140A68870` →
    /// `sub_140A68370`): the root's seam members are added at *every*
    /// working portal of the root, so each joins the region at the root's
    /// first working portal in push order (before the root itself when the
    /// root has more than one), with no volumes; they take the root's
    /// volumes once the root joins at its newest.
    fn build_region(self) -> VisibilityRegion {
        let mut region = VisibilityRegion { overflowed: self.overflowed, ..VisibilityRegion::default() };
        let limits = &self.rules.limits;
        let mut volume_slots = 0usize;
        let mut index_of: HashMap<ClusterReference, usize> = HashMap::new();
        'walk: for (wi, w) in self.stack.iter().enumerate() {
            let list = &self.by_cluster[&w.cluster];
            let members = (self.rules.seams == SeamMode::RootCluster)
                .then(|| self.g.seams.members(w.cluster))
                .into_iter()
                .flatten()
                .filter(|&m| m != w.cluster);
            if list.last() != Some(&wi) {
                // An older working portal of a root: its members join here
                // (the first call creates them; later ones find them).
                for m in members {
                    if index_of.contains_key(&m) {
                        continue;
                    }
                    if region.clusters.len() >= limits.region_clusters {
                        region.overflowed = true;
                        break 'walk;
                    }
                    region.clusters.push(VisibleCluster { cluster: m, first_volume: region.volumes.len() as u16, volume_count: 0 });
                    index_of.insert(m, region.clusters.len() - 1);
                }
                continue;
            }
            let ri = match index_of.get(&w.cluster) {
                Some(&ri) => ri,
                None => {
                    if region.clusters.len() >= limits.region_clusters {
                        region.overflowed = true;
                        break 'walk;
                    }
                    region.clusters.push(VisibleCluster { cluster: w.cluster, first_volume: region.volumes.len() as u16, volume_count: 0 });
                    index_of.insert(w.cluster, region.clusters.len() - 1);
                    region.clusters.len() - 1
                }
            };
            for &vi in list.iter().rev() {
                if volume_slots >= limits.volumes {
                    region.overflowed = true;
                    break;
                }
                let v = &self.stack[vi];
                if v.killed {
                    continue;
                }
                volume_slots += 1;
                if let Some(mut volume) = visibility_volume_build(self.basis, &v.bounds) {
                    volume.region_cluster = ri as u16;
                    volume.portal_nearest_z = v.nearest_z;
                    volume.portal_plane = v.portal.and_then(|(bsp, p)| {
                        let _ = self.g.bsp(bsp)?.portals.get(p as usize)?;
                        Some((bsp, u32::from(p)))
                    });
                    if region.clusters[ri].volume_count == 0 {
                        region.clusters[ri].first_volume = region.volumes.len() as u16;
                    }
                    region.clusters[ri].volume_count += 1;
                    region.volumes.push(volume);
                }
            }
            // Reach and Halo 4: every member of the root's set is visible
            // through the root's volumes; one that joined at an older
            // working portal keeps its place.
            let seen = region.clusters[ri];
            for m in members {
                if let Some(&mi) = index_of.get(&m) {
                    region.clusters[mi] = VisibleCluster { cluster: m, ..seen };
                    continue;
                }
                if region.clusters.len() >= limits.region_clusters {
                    region.overflowed = true;
                    break 'walk;
                }
                region.clusters.push(VisibleCluster { cluster: m, ..seen });
                index_of.insert(m, region.clusters.len() - 1);
            }
        }
        region
    }
}

/// Transform, clip, project and classify one portal.
fn transform_portal(basis: &ProjectionBasis, portal: &Portal, max_points: usize) -> TransformedPortal {
    let vertices = &portal.vertices[..portal.vertices.len().min(max_points)];
    let basis_points: Vec<RealPoint3d> = vertices.iter().map(|&v| basis.to_basis(v)).collect();
    let clipped = clip_polygon_to_z(&basis_points, PORTAL_CLIP_EPSILON, max_points);
    let distance = plane_distance(&portal.plane, basis.origin);
    let mut origin_in_portal = false;
    let mut facing = if distance.abs() > PORTAL_FACING_EPSILON {
        if clipped.is_empty() {
            Facing::None
        } else if clipped.len() < 3 {
            Facing::Degenerate
        } else if distance >= 0.0 {
            Facing::Above
        } else {
            Facing::Below
        }
    } else {
        origin_in_portal = projection_origin_in_portal(basis.origin, portal, distance);
        if origin_in_portal || !clipped.is_empty() { Facing::Degenerate } else { Facing::None }
    };
    let mut nearest_z = f32::MAX;
    let mut bounds = NULL_RECTANGLE2D;
    let mut hull = Vec::new();
    if facing != Facing::None {
        hull = clipped
            .iter()
            .map(|p| {
                let scale = -1.0 / p.z;
                nearest_z = nearest_z.min(-p.z);
                RealPoint2d { x: p.x * scale, y: p.y * scale }
            })
            .collect();
        if facing == Facing::Below {
            hull.reverse();
        }
        bounds = bounds_of(&hull);
        if facing == Facing::Degenerate {
            if origin_in_portal {
                nearest_z = nearest_z.min(PORTAL_FACING_EPSILON);
                bounds = basis.bounds;
                hull = basis.hull();
            } else {
                bounds = rectangle_expand(&bounds, DEGENERATE_PORTAL_EXPANSION);
                hull = polygon2d_from_bounds(&bounds);
            }
        }
        if basis.far_distance.is_some_and(|far| nearest_z > far) {
            facing = Facing::None;
        }
    }
    TransformedPortal { facing, nearest_z, hull, bounds }
}

/// `projection_origin_in_portal`: the camera dropped onto the portal's plane
/// lies inside its polygon (in the plane's dominant projection).
fn projection_origin_in_portal(origin: RealPoint3d, portal: &Portal, distance: f32) -> bool {
    let n = [portal.plane.i, portal.plane.j, portal.plane.k];
    let axis = projection_from_vector3d(n);
    let sign = n[axis] > 0.0;
    let on_plane = RealPoint3d { x: origin.x - n[0] * distance, y: origin.y - n[1] * distance, z: origin.z - n[2] * distance };
    let o = project_point3d(on_plane, axis, sign);
    let points: Vec<RealPoint2d> = portal.vertices.iter().map(|&v| project_point3d(v, axis, sign)).collect();
    convex_hull2d_test_point(&points, o, REAL_EPSILON)
}

/// `plane3d_clip_polygon` with the plane `z = 0` (normal −z) clipping above
/// by `epsilon`: keeps the part at `z ≤ −epsilon`.
pub(crate) fn clip_polygon_to_z(points: &[RealPoint3d], epsilon: f32, max: usize) -> Vec<RealPoint3d> {
    clip_polygon_to_plane(points, max, |p| -p.z - epsilon)
}

/// Keep the positive side of a plane given its signed distance function.
pub(crate) fn clip_polygon_to_plane(
    points: &[RealPoint3d],
    max: usize,
    distance: impl Fn(RealPoint3d) -> f32,
) -> Vec<RealPoint3d> {
    let mut out = Vec::new();
    let Some(&last) = points.last() else { return out };
    let mut last_point = last;
    let mut last_distance = distance(last);
    let mut last_above = last_distance >= 0.0;
    for &point in points {
        let d = distance(point);
        let above = d >= 0.0;
        if above != last_above {
            if out.len() >= max {
                break;
            }
            let t = last_distance / (last_distance - d);
            out.push(RealPoint3d {
                x: last_point.x + (point.x - last_point.x) * t,
                y: last_point.y + (point.y - last_point.y) * t,
                z: last_point.z + (point.z - last_point.z) * t,
            });
        }
        if above {
            if out.len() >= max {
                break;
            }
            out.push(point);
        }
        last_point = point;
        last_distance = d;
        last_above = above;
    }
    out
}

/// `portal_hulls_intersect`: the intersection of two convex hulls, or the
/// first hull when the intersection fails.
fn portal_hulls_intersect<'a>(a: &'a [RealPoint2d], b: &'a [RealPoint2d], max: usize) -> Cow<'a, [RealPoint2d]> {
    convex_hull2d_intersect(a, Cow::Borrowed(b), max, REAL_EPSILON, false).unwrap_or(Cow::Borrowed(a))
}

/// `convex_hull2d_intersect_new` (H3 MCC `0x1804E0DC0`): `points` clipped by the
/// line of every edge of `p` (Sutherland–Hodgman; `p` counter-clockwise).
/// With `fail_on_overflow` (Halo CE's `convex_hull2d_intersect`, MCC
/// `0x7ACD60`), an output past `max` points fails (`None`); otherwise the
/// output is cut at `max`. An unchanged input can stay borrowed, and owned
/// input can be reused as scratch once it has been clipped.
pub(crate) fn convex_hull2d_intersect<'a>(
    p: &[RealPoint2d],
    mut points: Cow<'a, [RealPoint2d]>,
    max: usize,
    epsilon: f32,
    fail_on_overflow: bool,
) -> Option<Cow<'a, [RealPoint2d]>> {
    let mut clipped = Vec::new();
    let mut samples = Vec::new();
    let n = p.len();
    for i in 0..n {
        if points.is_empty() {
            break;
        }
        let i1 = if i != 0 { i - 1 } else { n - 1 };
        if let Some(plane) = plane2d_from_points(p[i], p[i1])
            && clip_polygon2d_to_plane(&points, plane, max, epsilon, fail_on_overflow, &mut samples, &mut clipped)?
        {
            // Only a plane that clips the hull needs a new output. After
            // the first clip, alternate the two owned point buffers.
            clipped = match std::mem::replace(&mut points, Cow::Owned(clipped)) {
                Cow::Owned(previous) => previous,
                Cow::Borrowed(_) => Vec::new(),
            };
        }
    }
    Some(points)
}

/// `plane2d_from_points`: the line through two points, normal
/// `(y1 − y0, x0 − x1)` normalised; `None` for coincident points.
fn plane2d_from_points(p0: RealPoint2d, p1: RealPoint2d) -> Option<([f32; 2], f32)> {
    let n = [p1.y - p0.y, p0.x - p1.x];
    let length = (n[0] * n[0] + n[1] * n[1]).sqrt();
    if length == 0.0 {
        return None;
    }
    let n = [n[0] / length, n[1] / length];
    Some((n, n[0] * p0.x + n[1] * p0.y))
}

#[derive(Clone, Copy, PartialEq)]
enum Side {
    In,
    Out,
    Boundary,
}

/// `convex_polygon2d_clip_to_plane_cpp` (H3 MCC `0x1804E4820`): keeps the
/// part on the plane's positive side. `Some(false)` keeps the input as-is;
/// `Some(true)` uses `out`; `None` signals a hard overflow.
fn clip_polygon2d_to_plane(
    points: &[RealPoint2d],
    (n, d): ([f32; 2], f32),
    max: usize,
    epsilon: f32,
    fail_on_overflow: bool,
    samples: &mut Vec<(Side, f32)>,
    out: &mut Vec<RealPoint2d>,
) -> Option<bool> {
    samples.clear();
    samples.reserve(points.len());
    let mut has_in = false;
    let mut has_out = false;
    for p in points {
        let distance = n[0] * p.x + n[1] * p.y - d;
        let side = if distance > epsilon {
            has_in = true;
            Side::In
        } else if distance < -epsilon {
            has_out = true;
            Side::Out
        } else {
            Side::Boundary
        };
        samples.push((side, distance));
    }
    if !has_out {
        return Some(false);
    }
    out.clear();
    if !has_in {
        return Some(true);
    }
    let push = |out: &mut Vec<RealPoint2d>, p: RealPoint2d| -> bool {
        if out.len() < max {
            out.push(p);
            true
        } else {
            !fail_on_overflow
        }
    };
    let count = points.len();
    let mut previous = count - 1;
    for index in 0..count {
        let (loc, distance) = samples[index];
        let (previous_loc, previous_distance) = samples[previous];
        if loc == Side::Out {
            if previous_loc == Side::In {
                let (v2, v1) = (points[previous], points[index]);
                let dv = [v1.x - v2.x, v1.y - v2.y];
                let dot = n[0] * dv[0] + n[1] * dv[1];
                if !(-REAL_EPSILON..=REAL_EPSILON).contains(&dot) {
                    let t = distance / dot;
                    if !push(out, RealPoint2d { x: v1.x - dv[0] * t, y: v1.y - dv[1] * t }) {
                        return None;
                    }
                }
            }
        } else {
            let v1 = points[index];
            if loc == Side::In && previous_loc == Side::Out {
                let v2 = points[previous];
                let dv = [v2.x - v1.x, v2.y - v1.y];
                let dot = n[0] * dv[0] + n[1] * dv[1];
                if !(-REAL_EPSILON..=REAL_EPSILON).contains(&dot) {
                    let t = previous_distance / dot;
                    if !push(out, RealPoint2d { x: v2.x - dv[0] * t, y: v2.y - dv[1] * t }) {
                        return None;
                    }
                }
            }
            if !push(out, v1) {
                return None;
            }
        }
        previous = index;
    }
    Some(true)
}

/// `convex_hull2d_test_point`: a point is outside when it lies right of an
/// edge by more than `epsilon` (counter-clockwise hull).
pub(crate) fn convex_hull2d_test_point(points: &[RealPoint2d], p: RealPoint2d, epsilon: f32) -> bool {
    let n = points.len();
    for i in 0..n {
        let p0 = points[i];
        let p1 = points[(i + 1) % n];
        let e = [p1.x - p0.x, p1.y - p0.y];
        let t = [p.x - p0.x, p.y - p0.y];
        if e[0] * t[1] - e[1] * t[0] < -epsilon {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pt(x: f32, y: f32) -> RealPoint2d {
        RealPoint2d { x, y }
    }

    #[test]
    fn two_overlapping_squares_meet_in_their_shared_square_and_disjoint_ones_in_nothing() {
        let a = vec![pt(0.0, 0.0), pt(2.0, 0.0), pt(2.0, 2.0), pt(0.0, 2.0)];
        let b = vec![pt(1.0, 1.0), pt(3.0, 1.0), pt(3.0, 3.0), pt(1.0, 3.0)];
        let r = convex_hull2d_intersect(&a, Cow::Borrowed(&b), 128, REAL_EPSILON, false).unwrap();
        let bounds = bounds_of(&r);
        assert_eq!(r.len(), 4);
        assert!((bounds.x0 - 1.0).abs() < 1e-5 && (bounds.x1 - 2.0).abs() < 1e-5);
        assert!((bounds.y0 - 1.0).abs() < 1e-5 && (bounds.y1 - 2.0).abs() < 1e-5);
        let far = vec![pt(5.0, 5.0), pt(6.0, 5.0), pt(6.0, 6.0), pt(5.0, 6.0)];
        assert!(convex_hull2d_intersect(&a, Cow::Borrowed(&far), 128, REAL_EPSILON, false).unwrap().len() < 3);
    }

    fn hull_bits(hull: &[RealPoint2d]) -> Vec<[u32; 2]> {
        hull.iter().map(|p| [p.x.to_bits(), p.y.to_bits()]).collect()
    }

    #[test]
    fn intersection_keeps_vertex_bits_and_order_across_multiple_planes() {
        let screen = [pt(0.0, 0.0), pt(2.0, 0.0), pt(2.0, 2.0), pt(0.0, 2.0)];
        let portal = [pt(-1.0, -1.0), pt(3.0, -1.0), pt(3.0, 3.0), pt(-1.0, 3.0)];
        let clipped = convex_hull2d_intersect(&screen, Cow::Owned(portal.to_vec()), 4, REAL_EPSILON, true).unwrap();
        assert_eq!(hull_bits(&clipped), hull_bits(&[pt(0.0, 2.0), pt(0.0, 0.0), pt(2.0, 0.0), pt(2.0, 2.0)]));
    }

    #[test]
    fn intersection_caps_only_clipped_output_and_respects_hard_overflow() {
        let screen = [pt(0.0, 0.0), pt(2.0, 0.0), pt(2.0, 2.0), pt(0.0, 2.0)];
        let crossing = [pt(-1.0, 0.5), pt(1.0, 0.5), pt(1.0, 1.5), pt(-1.0, 1.5)];
        assert!(convex_hull2d_intersect(&screen, Cow::Borrowed(&crossing), 3, REAL_EPSILON, true).is_none());
        let clipped = convex_hull2d_intersect(&screen, Cow::Borrowed(&crossing), 3, REAL_EPSILON, false).unwrap();
        assert_eq!(hull_bits(&clipped), hull_bits(&[pt(0.0, 0.5), pt(1.0, 0.5), pt(1.0, 1.5)]));

        let inside = [pt(-0.0, 0.5), pt(1.0, 0.5), pt(1.0, 1.5), pt(-0.0, 1.5)];
        let unclipped = convex_hull2d_intersect(&screen, Cow::Borrowed(&inside), 0, REAL_EPSILON, true).unwrap();
        assert_eq!(hull_bits(&unclipped), hull_bits(&inside));

        let boundary_only = [pt(-1.0, 0.5), pt(0.0, 0.5), pt(0.0, 1.5), pt(-1.0, 1.5)];
        let empty = convex_hull2d_intersect(&screen, Cow::Borrowed(&boundary_only), 0, REAL_EPSILON, true).unwrap();
        assert!(empty.is_empty());
    }

    /// The region order of a hand-built Reach walk whose working portals
    /// lead, in push order, into `clusters`. BSP 0's cluster 0 and BSP 1's
    /// cluster 0 share a seam: root (0, 0), member (1, 0).
    fn seam_region(clusters: &[u16]) -> VisibilityRegion {
        use crate::structures::structure_seams::{SeamBspInput, SeamIdentifierInput};
        let at = RealPoint3d { x: 1.0, y: 2.0, z: 3.0 };
        let seam = |bsp, count| SeamBspInput {
            bsp,
            seams: vec![SeamIdentifierInput { identifier: [1, 2, 3, 4], clusters: vec![(0, at)] }],
            cluster_seam_indices: (0..count).map(|c| if c == 0 { vec![0] } else { Vec::new() }).collect(),
        };
        let g = PortalGraph { seams: crate::structures::structure_seams::SeamMap::build(&[seam(0, 4), seam(1, 1)], None), ..PortalGraph::default() };
        let rules = VisibilityRules::for_family(GameFamily::Reach);
        let proj = VisibilityProjection {
            position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
            forward: blam_tags::math::RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
            up: blam_tags::math::RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            tan_half: [1.0, 1.0],
            z_near: 0.1,
            z_far: None,
        };
        let basis = ProjectionBasis::new(&proj);
        let act = PortalActivity::default();
        let mut walk = Walk::new(&g, &rules, &basis, &act);
        for (i, &cluster) in clusters.iter().enumerate() {
            let cluster = ClusterReference { bsp: 0, cluster };
            // Disjoint bounds, so nothing merges.
            let x = i as f32 * 0.1 - 0.5;
            let bounds = RealRectangle2d { x0: x, x1: x + 0.05, y0: -0.1, y1: 0.1 };
            walk.stack.push(WorkingPortal {
                parent: i.checked_sub(1),
                portal: None,
                cluster,
                do_not_traverse: false,
                hull: polygon2d_from_bounds(&bounds),
                bounds,
                nearest_z: 1.0,
                killed: false,
            });
            walk.insert(cluster, i);
        }
        walk.build_region()
    }

    /// Reach Sapien `sub_140A68870`: a seam root's members join the region
    /// at the root's first working portal (before the root, which joins at
    /// its newest) and see through the root's volumes. Control: with one
    /// working portal the root comes first and its member right after.
    #[test]
    fn seam_members_join_at_the_roots_first_working_portal() {
        let r = |bsp, cluster| ClusterReference { bsp, cluster };
        let order = |region: &VisibilityRegion| region.clusters.iter().map(|c| c.cluster).collect::<Vec<_>>();
        // Root 0 (stack 0 and 2), cluster 1 (stack 1).
        let region = seam_region(&[0, 1, 0]);
        assert_eq!(order(&region), [r(1, 0), r(0, 1), r(0, 0)]);
        let root = region.clusters[2];
        let member = region.clusters[0];
        assert_eq!((member.first_volume, member.volume_count), (root.first_volume, root.volume_count));
        assert_eq!(root.volume_count, 2);
        // Control: one working portal of the root.
        let region = seam_region(&[0, 1]);
        assert_eq!(order(&region), [r(0, 0), r(1, 0), r(0, 1)]);
        assert_eq!(region.clusters[1].volume_count, region.clusters[0].volume_count);
    }

    #[test]
    fn the_clip_keeps_what_lies_in_front_of_the_camera() {
        let quad = [
            RealPoint3d { x: -1.0, y: 0.0, z: -2.0 },
            RealPoint3d { x: 1.0, y: 0.0, z: -2.0 },
            RealPoint3d { x: 1.0, y: 0.0, z: 2.0 },
            RealPoint3d { x: -1.0, y: 0.0, z: 2.0 },
        ];
        let clipped = clip_polygon_to_z(&quad, PORTAL_CLIP_EPSILON, 128);
        assert_eq!(clipped.len(), 4);
        assert!(clipped.iter().all(|p| p.z <= -PORTAL_CLIP_EPSILON + 1e-6));
    }
}
