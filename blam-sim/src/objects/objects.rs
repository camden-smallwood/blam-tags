//! Bounding spheres and structure contact for placed objects.

use blam_tags::math::real_math::{BoundingSphere, length, minus};

/// How much wider an object's attached sphere is than its bounding sphere
/// (`k_object_bounding_sphere_motion_distance`, Ares `objects.cpp:643`).
pub const OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE: f32 = 0.1;

/// The sphere the game lists and locates an object by
/// (`object_compute_bounding_sphere`, Ares `objects.cpp:9586`, and
/// `object_compute_bounding_sphere_recursive` `:9663`): its bounding sphere
/// grown to hold each of its `descendants`' about the same centre, then
/// wider by [`OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE`].
pub fn object_attached_sphere(root: &BoundingSphere, descendants: impl IntoIterator<Item = BoundingSphere>) -> BoundingSphere {
    let radius = descendants
        .into_iter()
        .fold(root.radius, |radius, child| radius.max(length(minus(child.center, root.center)) + child.radius));
    BoundingSphere { center: root.center, radius: radius + OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE }
}

/// How far off a surface's plane [`sphere_contact_cluster`] looks for the
/// leaf beside it.
pub const SURFACE_LEAF_OFFSET: f32 = 1.0e-3;

/// `object_placement_find_initial_location` (H3 MCC Sapien `0x14095ECE0`):
/// in each active BSP in index order, the first structure surface a sphere
/// about `centre` of `radius` touches (`collision_bsp_test_sphere` with flags
/// 5, early out and test geometry: `surfaces_in_sphere`'s first, the
/// same walk), and the cluster of the leaf the walk found it in
/// (`surface_leaf_indices[0]`, `scenario_location_from_leaf`). The first BSP
/// with a surface decides.
///
/// Where a placed object is first found (CANNON, fix round 16): Avalanche's
/// man cannon cores (`machines[0]` to `[3]`, `avalanche_man_cannon_01`)
/// have their bounding sphere's centre under the ground, in no cluster, and
/// so does the centre raised by the reconnect's soft-surface retry; this
/// sphere test finds the ground the cannon stands in.
///
/// The leaf is taken as the one holding the surface's centre just off its
/// plane, the back side first (the walk descends a straddled plane's back
/// child first), since a leaf lists the surfaces on its own boundary.
pub fn sphere_contact_cluster(
    collision: &crate::physics::collisions::LevelCollision,
    active: crate::scenario::scenario_constants::BspMask,
    centre: [f32; 3],
    radius: f32,
) -> Option<crate::structures::structure_bsp_constants::ClusterReference> {
    let structures = collision.bsps.iter().filter(|(bsp, _)| active.contains(*bsp))
        .map(|(bsp, collision)| (*bsp, collision.structure.as_ref(), collision.leaf_clusters.as_ref()));
    structure_contact_cluster(structures, centre, radius)
}

/// [`sphere_contact_cluster`] over `structures`: each active BSP's index,
/// collision and per-leaf clusters, in index order.
pub fn structure_contact_cluster<'a>(
    mut structures: impl Iterator<Item = (crate::scenario::scenario_constants::BspIndex, &'a crate::physics::collision_bsp::CollisionBspModel, &'a [u16])>,
    centre: [f32; 3],
    radius: f32,
) -> Option<crate::structures::structure_bsp_constants::ClusterReference> {
    use crate::structures::cluster_partitions::engine_point;
    let c = engine_point(centre);
    let (bsp, model, leaf_clusters, surface) =
        structures.find_map(|(bsp, model, leaf_clusters)| Some((bsp, model, leaf_clusters, *model.surfaces_in_sphere(c, radius).first()?)))?;
    let polygon = model.surface_polygon(surface);
    let plane = model.planes.get(model.surfaces.get(surface as usize)?.plane_index() as usize)?;
    if polygon.is_empty() {
        return None;
    }
    let n = polygon.len() as f32;
    let middle = polygon.iter().fold([0.0f32; 3], |m, p| [m[0] + p.x / n, m[1] + p.y / n, m[2] + p.z / n]);
    let leaf = [-SURFACE_LEAF_OFFSET, SURFACE_LEAF_OFFSET].into_iter().find_map(|t| {
        model.bsp3d_test_point(engine_point([middle[0] + plane.i * t, middle[1] + plane.j * t, middle[2] + plane.k * t]))
    })?;
    let cluster = leaf_clusters.get(leaf as usize).copied().filter(|&c| c != crate::physics::collisions::NO_CLUSTER)?;
    Some(crate::structures::structure_bsp_constants::ClusterReference { bsp, cluster })
}
