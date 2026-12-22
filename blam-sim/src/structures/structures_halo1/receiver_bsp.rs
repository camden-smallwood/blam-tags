//! CE's collision BSP walk for current-view light and shadow receivers.

use std::ops::Range;
use std::sync::Arc;

use blam_tags::collision_codec::{NONE, ref_index};
use blam_tags::math::real_math::{Aabb, BoundingSphere, Plane, plane_distance};
use blam_tags::{Reads, TagStruct, Want};

use crate::physics::bsp3d::{bsp3d_test_point, plane3d_distance};
use crate::physics::collision_bsp::CollisionBspModel;
use crate::physics::collisions::{BspCollision, NO_CLUSTER};
use crate::structures::structures::{filled_block, int_rows};

type QuantizedBounds = [u8; 6];

/// CE Tag Test `dequantize_byte_to_real_rectangle3d` (0x894BE0).
fn dequantize(parent: Aabb, bytes: QuantizedBounds) -> Aabb {
    let axis = |k: usize, byte| {
        let lo = parent.min[k];
        let hi = parent.max[k];
        if byte == u8::MAX { hi } else { (hi - lo) * (f32::from(byte) / 255.0) + lo }
    };
    Aabb {
        min: std::array::from_fn(|k| axis(k, bytes[2 * k])),
        max: std::array::from_fn(|k| axis(k, bytes[2 * k + 1])),
    }
}

#[derive(Debug, Clone)]
struct Leaf {
    bounds: QuantizedBounds,
    surfaces: Range<usize>,
}

/// Baked render bounds and leaf surface references paired with the collision BSP's
/// splitting nodes. The receiver query uses original render surface IDs.
#[derive(Clone, Default)]
pub struct Halo1ReceiverBsp {
    world: Aabb,
    /// The splitting nodes and their planes: the BSP's own collision, shared.
    structure: Arc<CollisionBspModel>,
    node_bounds: Vec<QuantizedBounds>,
    leaves: Vec<Option<Leaf>>,
    leaf_clusters: Arc<[u16]>,
    leaf_surfaces: Vec<u32>,
}

impl std::fmt::Debug for Halo1ReceiverBsp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Halo1ReceiverBsp")
            .field("nodes", &self.node_bounds.len())
            .field("leaves", &self.leaves.len())
            .field("leaf_surfaces", &self.leaf_surfaces.len())
            .finish()
    }
}

struct LeafFields;

impl Reads for LeafFields {
    const FIELDS: &'static [Want] = &[Want::new("surface reference count"), Want::new("surface references")];
}

struct LeafSurfaceFields;

impl Reads for LeafSurfaceFields {
    const FIELDS: &'static [Want] = &[Want::new("surface")];
}

/// The first six bytes of a node or a leaf: a byte rectangle, declared as a
/// skip field. Its coordinates are relative to the parent's box.
fn quantized(row: &TagStruct<'_>) -> Option<QuantizedBounds> {
    row.raw().first_chunk().copied()
}

/// The `leaves` block's boxes and runs of `leaf surfaces`.
fn read_leaves(root: &TagStruct<'_>) -> Vec<Option<Leaf>> {
    let Some(block) = filled_block(root, "leaves") else { return Vec::new() };
    let plan = block.plan::<LeafFields>();
    let [counts, firsts] = [0, 1].map(|field| block.column(&plan, field));
    block
        .iter()
        .enumerate()
        .map(|(row, leaf)| {
            let count = usize::try_from(counts?.int(row)).ok()?;
            let surfaces = match usize::try_from(firsts.map_or(-1, |first| first.int(row))) {
                Ok(first) => first..first.checked_add(count)?,
                Err(_) => 0..0,
            };
            Some(Leaf { bounds: quantized(&leaf)?, surfaces })
        })
        .collect()
}

impl Halo1ReceiverBsp {
    /// `collision`: of the same BSP. Without its nodes the walk finds nothing.
    pub(crate) fn read(root: &TagStruct<'_>, collision: &BspCollision) -> Self {
        let world = ["world bounds x", "world bounds y", "world bounds z"].map(|name| root.bounds(name));
        Self {
            world: Aabb { min: world.map(|[min, _]| min), max: world.map(|[_, max]| max) },
            structure: Arc::clone(&collision.structure),
            // A node too short for its box ends the list: every later one is
            // cut off as well.
            node_bounds: filled_block(root, "nodes").map(|block| block.iter().map_while(|node| quantized(&node)).collect()).unwrap_or_default(),
            leaves: read_leaves(root),
            leaf_clusters: Arc::clone(&collision.leaf_clusters),
            leaf_surfaces: int_rows::<LeafSurfaceFields>(root, "leaf surfaces")
                .into_iter()
                .map(|surface| u32::try_from(surface).unwrap_or(u32::MAX))
                .collect(),
        }
    }

    /// What it holds beside the collision it shares.
    pub(crate) fn heap_bytes(&self) -> usize {
        size_of_val(&*self.node_bounds) + size_of_val(&*self.leaves) + size_of_val(&*self.leaf_surfaces)
    }

    /// The render cluster containing `point`, or `None` outside the BSP.
    pub fn cluster_at(&self, point: [f32; 3]) -> Option<u16> {
        let leaf = bsp3d_test_point(&self.structure.nodes, &self.structure.planes, 0, point)?;
        self.leaf_clusters.get(leaf as usize).copied().filter(|&cluster| cluster != NO_CLUSTER)
    }

    /// Visit candidate receiver surface IDs in native order. The caller's
    /// `append` filters current-view visibility and duplicates and returns
    /// `false` when the receiver list reaches its 4,096-surface cap.
    /// Use for radii `< 2.0` or when the cluster path falls back to the BSP walk.
    /// Culling planes point out of the receiver volume.
    ///
    /// CE Tag Test `structure_visibility_build_surfaces_traverse_node` (0x895850)
    /// and `…_traverse_leaf` (0x8955B0).
    pub fn gather(&self, sphere: BoundingSphere, bounds: Aabb, planes: &[Plane], append: &mut dyn FnMut(u32) -> bool) {
        let nodes = &self.structure.nodes;
        // There are at most 2n child links in a tree of n splitting nodes.
        // Bound the walk even if a corrupt tag links a node back to an ancestor.
        let mut remaining = nodes.len().saturating_mul(2).saturating_add(1);
        let mut stack = vec![(0, self.world, false, planes)];
        while let Some((child, parent, inside, planes)) = stack.pop() {
            if remaining == 0 {
                break;
            }
            remaining -= 1;
            if child == NONE {
                continue;
            }
            let index = ref_index(child);
            if child < 0 {
                let Some(Some(leaf)) = self.leaves.get(index) else { continue };
                if !inside && intersection(dequantize(parent, leaf.bounds), bounds, planes).is_none() {
                    continue;
                }
                let Some(surfaces) = self.leaf_surfaces.get(leaf.surfaces.clone()) else { continue };
                for &id in surfaces {
                    if id != u32::MAX && !append(id) {
                        return;
                    }
                }
                continue;
            }
            let (Some(bytes), Some((plane, back, front))) = (self.node_bounds.get(index), nodes.node(index)) else { continue };
            let Some(plane) = self.structure.planes.get(plane as usize) else { continue };
            let node_bounds = dequantize(parent, *bytes);
            let (inside, planes) = if inside {
                (true, planes)
            } else {
                let Some(intersection) = intersection(node_bounds, bounds, planes) else { continue };
                intersection
            };
            let distance = plane3d_distance(plane, sphere.center);
            // Stack is LIFO: the native walk visits back before front.
            if distance > -sphere.radius {
                stack.push((front, node_bounds, inside, planes));
            }
            if distance < sphere.radius {
                stack.push((back, node_bounds, inside, planes));
            }
        }
    }
}

/// The complete containment flag and receiver planes still needed in children.
/// Like CE Tag Test `planes_intersect_rectangle` (0x894D10), an AABB is out
/// only if all corners are outside one plane. Our planes face outward, so the
/// outside comparison is opposite to the game's inward plane convention.
fn intersection(bounds: Aabb, cull: Aabb, planes: &[Plane]) -> Option<(bool, &[Plane])> {
    if (0..3).any(|k| bounds.min[k] > cull.max[k] || bounds.max[k] < cull.min[k]) {
        return None;
    }
    let mut inside_planes = true;
    for plane in planes {
        let nearest = std::array::from_fn(|k| if plane[k] < 0.0 { bounds.max[k] } else { bounds.min[k] });
        if plane_distance(plane, nearest) > 0.0 {
            return None;
        }
        let farthest = std::array::from_fn(|k| if plane[k] < 0.0 { bounds.min[k] } else { bounds.max[k] });
        inside_planes &= plane_distance(plane, farthest) <= 0.0;
    }
    let inside = inside_planes && (0..3).all(|k| cull.min[k] <= bounds.min[k] && bounds.max[k] <= cull.max[k]);
    Some((inside, if inside_planes { &[] } else { planes }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::collision_codec::flag_ref;
    use blam_tags::math::RealPlane3d;

    use crate::physics::collision_bsp::Bsp3dNodes;

    #[test]
    fn receivers_keep_leaf_order_and_apply_volume_filters() {
        let bsp = Halo1ReceiverBsp {
            world: Aabb { min: [-4.0; 3], max: [4.0; 3] },
            structure: Arc::new(CollisionBspModel {
                nodes: Bsp3dNodes::Classic(vec![[0, flag_ref(0), flag_ref(1)]]),
                planes: vec![RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: 0.0 }],
                ..CollisionBspModel::default()
            }),
            node_bounds: vec![[64, 192, 64, 192, 64, 192]],
            leaves: vec![
                Some(Leaf { bounds: [0, 126, 0, 255, 0, 255], surfaces: 0..4 }),
                Some(Leaf { bounds: [128, 255, 0, 255, 0, 255], surfaces: 4..6 }),
            ],
            leaf_clusters: vec![7, 9].into(),
            leaf_surfaces: vec![3, 1, 2, 3, 3, 0],
        };
        assert_eq!(bsp.cluster_at([-1.0, 0.0, 0.0]), Some(7));
        assert_eq!(bsp.cluster_at([0.0; 3]), Some(9));
        let sphere = BoundingSphere { center: [0.0; 3], radius: 1.0 };
        let bounds = Aabb { min: [-1.0; 3], max: [1.0; 3] };
        let gather = |sphere, bounds, planes: &[Plane], limit| {
            let mut ids = Vec::new();
            bsp.gather(sphere, bounds, planes, &mut |id| {
                ids.push(id);
                ids.len() < limit
            });
            ids
        };
        assert_eq!(gather(sphere, bounds, &[], usize::MAX), [3, 1, 2, 3, 3, 0]);
        assert_eq!(gather(sphere, bounds, &[], 2), [3, 1]);
        let tangent = BoundingSphere { center: [1.0, 0.0, 0.0], ..sphere };
        assert_eq!(gather(tangent, bounds, &[], usize::MAX), [3, 0]);
        assert_eq!(gather(sphere, bounds, &[[-1.0, 0.0, 0.0, 0.0]], usize::MAX), [3, 0]);
        let back_only = Aabb { max: [-0.5, 1.0, 1.0], ..bounds };
        assert_eq!(gather(sphere, back_only, &[], usize::MAX), [3, 1, 2, 3]);
    }
}
