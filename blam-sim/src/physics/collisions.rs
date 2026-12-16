//! The level's collision: every active BSP's structure and instances, and the
//! queries the other level readers use through [`LeafLocator`] and
//! [`BspPointQuery`] (Ares `physics/collisions.cpp`). The traits are frozen
//! (P0); the body is package E-C's.

use blam_tags::TagStruct;
use blam_tags::tag_files::tag_fields::TagFieldType;
use blam_tags::game::GameId;
use blam_tags::math::{RealMatrix4x3, RealPoint3d, RealVector3d};

use crate::objects::object_placement::ObjectKinds;
use crate::physics::collision_bsp::{CollisionBspModel, CollisionError, CollisionSurface, CollisionTestFlags};
use crate::physics::collision_instanced_geometry::InstancedGeometry;
use crate::physics::havok_environment_halo4::{HavokGroupFilter, HavokHit};
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use blam_tags::math::real_math::{cross, dot, minus as sub};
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

/// A leaf with no cluster in [`BspCollision::leaf_clusters`].
pub const NO_CLUSTER: u16 = u16::MAX;

/// One BSP's collision: its structure, leaf to cluster, and its instances.
#[derive(Debug, Clone)]
pub struct BspCollision {
    pub index: BspIndex,
    pub structure: CollisionBspModel,
    /// Per collision leaf, the structure BSP `leaves[leaf].cluster`
    /// ([`NO_CLUSTER`] for none). The structure and collision leaves are one
    /// block apiece with the same count (5-ce §A.1, 5-h2 §A1).
    pub leaf_clusters: Vec<u16>,
    pub instances: InstancedGeometry,
}

impl BspCollision {
    /// Everything a level's queries need from one structure BSP tag: its
    /// collision, its `leaves` block's clusters, and its instances.
    pub fn from_structure_bsp(index: BspIndex, root: TagStruct<'_>, game: GameId) -> Result<BspCollision, CollisionError> {
        Ok(BspCollision {
            index,
            structure: CollisionBspModel::from_structure_bsp(root, game)?,
            leaf_clusters: structure_leaf_clusters(root),
            instances: InstancedGeometry::from_structure_bsp(root, game),
        })
    }

    /// The cluster of a collision leaf.
    pub fn cluster_of_leaf(&self, leaf: u32) -> Option<u16> {
        self.leaf_clusters.get(leaf as usize).copied().filter(|&c| c != NO_CLUSTER)
    }
}

/// A structure BSP's `leaves[].cluster`, read at the field's width and
/// unsigned (Halo 3 onward store a byte; CE and Halo 2 a word, where `-1`
/// is none).
pub fn structure_leaf_clusters(root: TagStruct<'_>) -> Vec<u16> {
    let Some(leaves) = root.field("leaves").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    leaves
        .iter()
        .map(|leaf| {
            let Some(field) = leaf.field("cluster") else {
                return NO_CLUSTER;
            };
            match (field.field_type(), leaf.read_int_any("cluster")) {
                (TagFieldType::CharInteger | TagFieldType::ByteInteger, Some(v)) => (v as i64 & 0xFF) as u16,
                (_, Some(v)) if v < 0 => NO_CLUSTER,
                (_, Some(v)) => u16::try_from(v).unwrap_or(NO_CLUSTER),
                (_, None) => NO_CLUSTER,
            }
        })
        .collect()
}

/// Per BSP: its collision model, leaf to cluster, and its instances
/// (transform, definition model).
#[derive(Debug, Clone, Default)]
pub struct LevelCollision {
    /// In BSP index order.
    pub bsps: Vec<BspCollision>,
    /// Halo 4: the world's Havok group filter (from the globals'
    /// `havok collision filter`), which a ray's layer is tested against.
    pub havok_filter: Option<HavokGroupFilter>,
}

/// Where a segment met a placed object ([`ObjectColliders`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectHit {
    /// Along the segment: `point = p + t·v`.
    pub t: f32,
    pub point: [f32; 3],
    /// The surface's normal in the world, facing the segment.
    pub normal: [f32; 3],
    /// The object's [`crate::scenario::scenario_zone_state::Level::objects`] index.
    pub object: u32,
}

/// The level's placed objects as `collision_test_vector` meets them when its
/// flags hold object bits (Halo 2 halo2_tag_test 0x503440; Halo 3
/// `geometry_test_vector`, halo3.dll 0x1802289E4): each object's collision
/// model at its nodes. [`LevelCollision`] holds the structure and its
/// instances only; the caller that reads the objects' models places them.
pub trait ObjectColliders: Send + Sync + std::fmt::Debug {
    /// The nearest hit of `p + t·v` (`t` in `[0, 1]`, the world) on objects
    /// of `kinds`.
    fn test_vector(&self, p: [f32; 3], v: [f32; 3], kinds: ObjectKinds) -> Option<ObjectHit> {
        self.test_vector_ignoring(p, v, kinds, None)
    }

    /// [`Self::test_vector`] passing through object `ignore`
    /// (`collision_test_vector`'s ignored object).
    fn test_vector_ignoring(&self, p: [f32; 3], v: [f32; 3], kinds: ObjectKinds, ignore: Option<u32>) -> Option<ObjectHit>;
}

/// Where a vector hit the level.
#[derive(Debug, Clone, Copy)]
pub struct LevelHit {
    pub bsp: BspIndex,
    pub instance: Option<u16>,
    pub surface: u32,
    pub t: f32,
    pub point: RealPoint3d,
    pub normal: RealVector3d,
    /// Halo 4: the Havok hit (its render triangles through
    /// [`crate::physics::havok_environment_halo4::HavokEnvironment::render_triangles`]).
    pub havok: Option<HavokHit>,
}

impl LevelCollision {
    pub fn new() -> Self {
        LevelCollision::default()
    }

    /// Add a BSP, keeping them in index order (a BSP added twice replaces the
    /// first).
    pub fn insert(&mut self, bsp: BspCollision) {
        match self.bsps.binary_search_by_key(&bsp.index, |b| b.index) {
            Ok(i) => self.bsps[i] = bsp,
            Err(i) => self.bsps.insert(i, bsp),
        }
    }

    /// BSP `index`, if loaded.
    pub fn bsp(&self, index: BspIndex) -> Option<&BspCollision> {
        self.bsps.binary_search_by_key(&index, |b| b.index).ok().map(|i| &self.bsps[i])
    }

    fn active(&self, active: BspMask) -> impl Iterator<Item = &BspCollision> {
        self.bsps.iter().filter(move |b| active.contains(b.index))
    }

    /// The first hit along `v` from `p` in the active BSPs and their
    /// instances.
    ///
    /// `v` is the whole segment (`p + t·v`, `t` in `[0, 1]`), as
    /// `collision_test_vector` takes it (CE `[read M:0x81EE60]`). Each active
    /// BSP's structure and then its instances are tested with the nearest
    /// hit so far as the limit, so the nearest of all wins.
    pub fn test_vector(&self, active: BspMask, p: RealPoint3d, v: RealVector3d, f: CollisionTestFlags) -> Option<LevelHit> {
        self.test_vector_layer(active, p, v, f, None)
    }

    /// [`Self::test_vector`] for a ray of Havok layer `layer` (Halo 4's
    /// `PhysicsRayCast`). A BSP with Havok environment shapes is then met
    /// through them alone, filtered by [`Self::havok_filter`]; the structure
    /// collision BSP is not in Halo 4's Havok world (see
    /// [`crate::physics::havok_environment_halo4`]). Without a layer, or for
    /// a BSP without Havok shapes, the structure and the instances'
    /// collision BSPs are tested as before.
    pub fn test_vector_layer(&self, active: BspMask, p: RealPoint3d, v: RealVector3d, f: CollisionTestFlags, layer: Option<u8>) -> Option<LevelHit> {
        let mut best: Option<LevelHit> = None;
        let mut best_t = 1.0f32;
        for bsp in self.active(active) {
            if let (Some(layer), Some(filter)) = (layer, self.havok_filter.as_ref())
                && !bsp.instances.havok.is_empty()
            {
                let from = [p.x, p.y, p.z];
                let to = [p.x + v.i, p.y + v.j, p.z + v.k];
                if let Some(h) = bsp.instances.havok.cast(from, to, best_t, filter.mask_for(layer)) {
                    best_t = h.t;
                    best = Some(LevelHit {
                        bsp: bsp.index,
                        instance: u16::try_from(h.instance).ok(),
                        surface: h.triangle,
                        t: h.t,
                        point: RealPoint3d { x: h.point[0], y: h.point[1], z: h.point[2] },
                        normal: RealVector3d { i: h.normal[0], j: h.normal[1], k: h.normal[2] },
                        havok: Some(h),
                    });
                }
                continue;
            }
            if let Some(hit) = bsp.structure.test_vector(p, v, best_t, f)
                && best.is_none_or(|b| hit.t < b.t)
            {
                best_t = hit.t;
                best = Some(LevelHit {
                    bsp: bsp.index,
                    instance: None,
                    surface: hit.surface,
                    t: hit.t,
                    point: hit.point,
                    normal: bsp.structure.hit_normal(&hit),
                    havok: None,
                });
            }
            if let Some(hit) = bsp.instances.test_vector(p, v, best_t, f)
                && best.is_none_or(|b| hit.local.t < b.t)
            {
                best_t = hit.local.t;
                best = Some(LevelHit {
                    bsp: bsp.index,
                    instance: Some(hit.instance),
                    surface: hit.local.surface,
                    t: hit.local.t,
                    point: hit.point,
                    normal: hit.normal,
                    havok: None,
                });
            }
        }
        best
    }

    /// The first active BSP with a leaf at `p`, and the leaf: BSPs in index
    /// order, the first that answers wins (`scenario_leaf_index_from_point`
    /// `[read halo3.dll 0x18009BDB8]`, 5-h3 §A2; Halo 4 the same, 5-h4 §A.2).
    pub fn leaf_at(&self, active: BspMask, p: RealPoint3d) -> Option<(BspIndex, u32)> {
        self.active(active).find_map(|b| b.structure.bsp3d_test_point(p).map(|leaf| (b.index, leaf)))
    }
}

impl LeafLocator for LevelCollision {
    /// `scenario_cluster_reference_from_point`: the first active BSP with a
    /// leaf at `p`, and that leaf's cluster (`[read ODST atlas_tag_test 0x1402F5380]`
    /// in ODST, 5-odst §A.2; CE and Halo 2 read their one BSP the same way,
    /// 5-ce §A.2, 5-h2 §A2). A leaf with no cluster gives none.
    fn cluster_at(&self, active: BspMask, p: RealPoint3d) -> Option<ClusterReference> {
        let (bsp, leaf) = self.leaf_at(active, p)?;
        let cluster = self.bsp(bsp)?.cluster_of_leaf(leaf)?;
        Some(ClusterReference { bsp, cluster })
    }
}

impl BspPointQuery for LevelCollision {
    /// `object_placement_find_initial_location_bsp_mask`: a BSP's bit is set
    /// when the centre is in one of its leaves, or the sphere touches its
    /// collision geometry (`collision_bsp_test_sphere`, flags 5) `[read
    /// X:0x82BDA030, M:0x140D32630]` (3-reach §2.2, 2-h3 §1.7). Instances are
    /// not tested, as the game's call tests the structure BSP only.
    fn bsps_touching_sphere(&self, active: BspMask, c: RealPoint3d, r: f32) -> BspMask {
        let mut mask = BspMask::EMPTY;
        for bsp in self.active(active) {
            if bsp.structure.bsp3d_test_point(c).is_some() || bsp.structure.sphere_touches_geometry(c, r) {
                mask = mask.with(bsp.index);
            }
        }
        mask
    }

    fn bsp_containing(&self, active: BspMask, p: RealPoint3d) -> Option<BspIndex> {
        self.leaf_at(active, p).map(|(bsp, _)| bsp)
    }
}

// ---------------------------------------------------- unobstructed point
//
// `collision_get_unobstructed_point` (REACH-FX-AUDIT): where an effect part
// marked `offset origin away from geometry (lights)` is moved to.
//
// `event_generate_parts` (Reach's 0x82EB4108; Halo 3's Ares
// `effects.cpp:6170`) draws a radius from the part's `radius modifier
// bounds`, gathers the collision features in that sphere about the part's
// origin (`collision_get_features_in_sphere`: structure and instanced
// geometry, both faces, invisible and breakable surfaces ignored), and asks
// `collision_get_unobstructed_point` (Reach 0x82F8C538, Ares
// `collisions.cpp:1813`) for a new centre; the part is then made
// unattached at it. Per prism (surface) the centre is dropped onto its plane
// and the nearest point of the polygon found; a prism the sphere reaches
// brackets a midpoint between two casts (along the plane's normal when the
// centre lies on the surface, else toward and away from the nearest point),
// and the new centre is the mean of the midpoints of the surfaces under it,
// else of the clear ones. Prisms are the surfaces `collision_bsp_test_sphere`
// lists (`surfaces_in_sphere`), their planes facing as the
// surface does; a cast hits a prism only front on (`collision_prism_test_vector`
// at height 0, `collision_features_test_vector`'s `v·n < −ε`).

/// `k_obstructed_by_plane_tolerance`.
const PLANE_TOLERANCE: f32 = 0.01;
/// `k_real_epsilon`.
const EPSILON: f32 = 1.0e-6;

/// One collision prism of height 0: a surface's polygon and its plane.
#[derive(Debug, Clone, PartialEq)]
pub struct Prism {
    pub normal: [f32; 3],
    pub d: f32,
    pub points: Vec<[f32; 3]>,
}

fn along(p: [f32; 3], v: [f32; 3], t: f32) -> [f32; 3] {
    [p[0] + v[0] * t, p[1] + v[1] * t, p[2] + v[2] * t]
}

fn xyz(p: RealPoint3d) -> [f32; 3] {
    [p.x, p.y, p.z]
}

/// `collision_features_from_surface`: surface `s` of `bsp`, carried by
/// `matrix` (an instance's) where given.
fn prism_of(bsp: &CollisionBspModel, s: u32, matrix: Option<&RealMatrix4x3>) -> Option<Prism> {
    let surface = bsp.surfaces.get(s as usize)?;
    if surface.flags & (CollisionSurface::INVISIBLE | CollisionSurface::BREAKABLE) != 0 {
        return None;
    }
    let plane = bsp.planes.get(surface.plane_index() as usize)?;
    let sign = if surface.faces_back() { -1.0 } else { 1.0 };
    let mut normal = [plane.i * sign, plane.j * sign, plane.k * sign];
    let mut points: Vec<[f32; 3]> = bsp.surface_polygon(s).into_iter().map(xyz).collect();
    if points.len() < 3 {
        return None;
    }
    if let Some(m) = matrix {
        let turn = |v: [f32; 3]| {
            let (f, l, u) = (m.forward, m.left, m.up);
            [f.i * v[0] + l.i * v[1] + u.i * v[2], f.j * v[0] + l.j * v[1] + u.j * v[2], f.k * v[0] + l.k * v[1] + u.k * v[2]]
        };
        points = points.into_iter().map(|p| along(xyz(m.position), turn(p), m.scale)).collect();
        normal = turn(normal);
    }
    let d = dot(normal, points[0]);
    Some(Prism { normal, d, points })
}

/// The prisms in the sphere about `c` of radius `r` (`collision_get_features_in_sphere`
/// with the effect's flags): each active BSP's structure, then its
/// instances whose bounds reach the sphere, tested in their own space.
pub fn prisms_in_sphere(collision: &LevelCollision, active: BspMask, c: [f32; 3], r: f32) -> Vec<Prism> {
    let mut out = Vec::new();
    for bsp in collision.bsps.iter().filter(|bsp| active.contains(bsp.index)) {
        let model = &bsp.structure;
        for s in model.surfaces_in_sphere(RealPoint3d { x: c[0], y: c[1], z: c[2] }, r) {
            out.extend(prism_of(model, s, None));
        }
        let instances = &bsp.instances;
        for instance in &instances.instances {
            let Some(Some(model)) = instances.definitions.get(instance.definition as usize) else { continue };
            let to_center = sub(c, instance.center);
            if instance.radius < 0.0 || dot(to_center, to_center) > (r + instance.radius).powi(2) {
                continue;
            }
            let m = &instance.transform;
            let scale = if m.scale.abs() > EPSILON { m.scale } else { 1.0 };
            let rel = sub(c, xyz(m.position));
            let local = [
                (m.forward.i * rel[0] + m.forward.j * rel[1] + m.forward.k * rel[2]) / scale,
                (m.left.i * rel[0] + m.left.j * rel[1] + m.left.k * rel[2]) / scale,
                (m.up.i * rel[0] + m.up.j * rel[1] + m.up.k * rel[2]) / scale,
            ];
            for s in model.surfaces_in_sphere(RealPoint3d { x: local[0], y: local[1], z: local[2] }, r / scale) {
                out.extend(prism_of(model, s, Some(m)));
            }
        }
    }
    out
}

/// `collision_prism_test_vector` at height 0: where along `v` (0 to 1) from
/// `p` the segment crosses the prism's polygon, front on.
fn prism_test_vector(prism: &Prism, p: [f32; 3], v: [f32; 3]) -> Option<f32> {
    let d = dot(prism.normal, p) - prism.d;
    let vn = dot(v, prism.normal);
    if vn >= -EPSILON {
        return None;
    }
    let t = -d / vn;
    if !(0.0..=1.0).contains(&t) {
        return None;
    }
    let hit = along(p, v, t);
    // Inside every edge, the polygon's winding about its normal.
    let count = prism.points.len();
    (0..count)
        .all(|at| {
            let (a, b) = (prism.points[at], prism.points[(at + 1) % count]);
            dot(cross(sub(b, a), sub(hit, a)), prism.normal) >= 0.0
        })
        .then_some(t)
}

/// `collision_features_test_vector`: the nearest front-on crossing of the
/// prisms along `v` from `p`, its point.
fn features_test_vector(prisms: &[Prism], p: [f32; 3], v: [f32; 3]) -> Option<[f32; 3]> {
    prisms.iter().filter_map(|prism| prism_test_vector(prism, p, v)).fold(None, |best: Option<f32>, t| Some(best.map_or(t, |b| b.min(t)))).map(|t| along(p, v, t))
}

/// `collision_get_unobstructed_point` over `prisms`: the new centre and
/// radius, and whether it moved (module doc).
pub fn unobstructed_point(prisms: &[Prism], center: [f32; 3], radius: f32) -> ([f32; 3], f32, bool) {
    if radius <= 0.0 {
        return (center, radius, false);
    }
    let (mut surface_sum, mut surface_count, mut surface_radius) = ([0.0f32; 3], 0usize, radius);
    let (mut clear_sum, mut clear_count, mut clear_radius) = ([0.0f32; 3], 0usize, radius);
    for prism in prisms {
        let plane_distance = dot(prism.normal, center) - prism.d;
        let test_point = along(center, prism.normal, -plane_distance);
        let mut inside = true;
        let mut closest = test_point;
        let mut closest_distance = f32::MAX;
        let count = prism.points.len().min(8);
        for at in 0..count {
            let point = prism.points[at];
            let other = prism.points[(at + 1) % prism.points.len()];
            let to_point = sub(test_point, point);
            let edge = sub(other, point);
            if dot(cross(edge, to_point), prism.normal) < 0.0 {
                inside = false;
                continue;
            }
            // Sic: the game's perpendicular is not unit length.
            let perpendicular = cross(edge, prism.normal);
            let edge_point = along(test_point, perpendicular, -dot(to_point, perpendicular));
            let distance_along = dot(sub(edge_point, point), edge);
            let length2 = dot(edge, edge);
            let possible = if distance_along <= 0.0 {
                point
            } else if distance_along >= length2 {
                other
            } else {
                edge_point
            };
            let gap = sub(test_point, possible);
            let distance2 = dot(gap, gap);
            if distance2 < closest_distance {
                closest_distance = distance2;
                closest = possible;
            }
        }
        if inside {
            closest_distance = 0.0;
            closest = test_point;
        }
        if closest_distance >= radius * radius {
            continue;
        }
        let mut on_surface = true;
        let mut ray = [0.0f32; 3];
        if plane_distance.abs() >= PLANE_TOLERANCE || !inside {
            ray = sub(closest, center);
            let length = dot(ray, ray).sqrt();
            if length > 0.0 {
                ray = ray.map(|axis| axis / length);
            }
            if length > PLANE_TOLERANCE {
                on_surface = false;
            }
        }
        let (bracket0, bracket1) = if on_surface {
            let reach = prism.normal.map(|axis| axis * radius);
            (features_test_vector(prisms, center, reach).unwrap_or_else(|| along(center, reach, 1.0)), center)
        } else {
            let out = ray.map(|axis| axis * radius);
            let back = ray.map(|axis| -axis * radius);
            (
                features_test_vector(prisms, center, out).unwrap_or_else(|| along(center, out, 1.0)),
                features_test_vector(prisms, center, back).unwrap_or_else(|| along(center, back, 1.0)),
            )
        };
        let midpoint = std::array::from_fn(|axis| (bracket0[axis] + bracket1[axis]) * 0.5);
        let gap = sub(bracket0, midpoint);
        let midpoint_radius = dot(gap, gap).sqrt();
        if on_surface {
            surface_sum = along(surface_sum, midpoint, 1.0);
            surface_radius = surface_radius.min(midpoint_radius);
            surface_count += 1;
        } else {
            clear_sum = along(clear_sum, midpoint, 1.0);
            clear_radius = clear_radius.min(midpoint_radius);
            clear_count += 1;
        }
    }
    if surface_count > 0 {
        (surface_sum.map(|axis| axis / surface_count as f32), surface_radius, true)
    } else if clear_count > 0 {
        (clear_sum.map(|axis| axis / clear_count as f32), clear_radius, true)
    } else {
        (center, radius, false)
    }
}

/// [`unobstructed_point`] against the level about `center`.
pub fn level_unobstructed_point(collision: &LevelCollision, active: BspMask, center: [f32; 3], radius: f32) -> ([f32; 3], f32, bool) {
    if radius <= 0.0 {
        return (center, radius, false);
    }
    unobstructed_point(&prisms_in_sphere(collision, active, center, radius), center, radius)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unit floor square at z = 0 facing up, wound about +z.
    fn floor() -> Prism {
        Prism { normal: [0.0, 0.0, 1.0], d: 0.0, points: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]] }
    }

    /// A light 0.1 above a floor, pushed with radius 0.5: the floor is clear
    /// of the centre (0.1 off its plane), so the casts toward it (down) and
    /// away (up, nothing hit) bracket the midpoint of the floor and 0.6
    /// up, 0.3 above the floor, radius 0.3. Controls: a sphere that reaches
    /// no point of the floor (2 past its edge) stays where it was; no
    /// radius, no move. (A sphere above the floor's middle is kept out by
    /// the gather, `collision_get_features_in_sphere`, not here: the game's
    /// loop measures from the centre dropped onto the plane.)
    #[test]
    fn a_light_by_a_floor_moves_off_it() {
        let (center, radius, moved) = unobstructed_point(&[floor()], [0.0, 0.0, 0.1], 0.5);
        assert!(moved);
        assert!((center[2] - 0.3).abs() < 1e-5 && center[0].abs() < 1e-6 && center[1].abs() < 1e-6, "{center:?}");
        assert!((radius - 0.3).abs() < 1e-5, "{radius}");
        assert_eq!(unobstructed_point(&[floor()], [3.0, 0.0, 0.1], 0.5), ([3.0, 0.0, 0.1], 0.5, false), "the control: out of reach");
        assert_eq!(unobstructed_point(&[floor()], [0.0, 0.0, 0.1], 0.0), ([0.0, 0.0, 0.1], 0.0, false), "the control: no radius");
    }

    /// A centre on the floor casts along the floor's normal: the bracket is
    /// the centre and the radius above it, so it moves up half the radius.
    /// A cast meets a prism only front on (control: from below, the floor's
    /// back, no hit).
    #[test]
    fn a_centre_on_a_surface_moves_along_its_normal_and_casts_hit_front_on() {
        let (center, _, moved) = unobstructed_point(&[floor()], [0.2, 0.2, 0.0], 0.4);
        assert!(moved);
        assert!((center[2] - 0.2).abs() < 1e-5 && (center[0] - 0.2).abs() < 1e-6, "{center:?}");
        assert_eq!(features_test_vector(&[floor()], [0.0, 0.0, 1.0], [0.0, 0.0, -2.0]), Some([0.0, 0.0, 0.0]));
        assert_eq!(features_test_vector(&[floor()], [0.0, 0.0, -1.0], [0.0, 0.0, 2.0]), None, "the control: its back");
    }
}
