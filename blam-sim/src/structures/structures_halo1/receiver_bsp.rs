//! CE's collision BSP walk for current-view light and shadow receivers.

use std::ops::Range;

use blam_tags::TagStruct;
use blam_tags::collision_codec::{NONE, ref_index};
use blam_tags::math::RealPlane3d;
use blam_tags::math::real_math::{Aabb, BoundingSphere, Plane, plane_distance};

use crate::physics::bsp3d::{bsp3d_test_point, plane3d_distance};
use crate::physics::collision_bsp::Bsp3dNodes;
use crate::physics::collisions::{BspCollision, NO_CLUSTER};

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
    nodes: Option<Bsp3dNodes>,
    planes: Vec<RealPlane3d>,
    node_bounds: Vec<Option<QuantizedBounds>>,
    leaves: Vec<Option<Leaf>>,
    leaf_clusters: Vec<u16>,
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

impl Halo1ReceiverBsp {
    pub(crate) fn read(root: &TagStruct<'_>, collision: &BspCollision) -> Self {
        // The first six bytes of both blocks are a byte rectangle, declared
        // as a skip field. Its coordinates are relative to the parent's box.
        let quantized = |e: TagStruct<'_>| -> Option<QuantizedBounds> { e.raw().get(..6)?.try_into().ok() };
        let world = ["world bounds x", "world bounds y", "world bounds z"].map(|name| root.read_real_bounds(name));
        Self {
            world: Aabb { min: world.map(|b| b.lower), max: world.map(|b| b.upper) },
            nodes: Some(collision.structure.nodes.clone()),
            planes: collision.structure.planes.clone(),
            node_bounds: root
                .field("nodes")
                .and_then(|f| f.as_block())
                .map(|block| block.iter().map(quantized).collect())
                .unwrap_or_default(),
            leaves: root
                .field("leaves")
                .and_then(|f| f.as_block())
                .map(|block| {
                    block
                        .iter()
                        .map(|e| {
                            let count = usize::try_from(e.read_int_any("surface reference count")?).ok()?;
                            let first = usize::try_from(e.read_int_any("surface references").unwrap_or(-1)).ok();
                            let surfaces = match first {
                                Some(first) => first..first.checked_add(count)?,
                                None => 0..0,
                            };
                            Some(Leaf { bounds: quantized(e)?, surfaces })
                        })
                        .collect()
                })
                .unwrap_or_default(),
            leaf_clusters: collision.leaf_clusters.clone(),
            leaf_surfaces: root
                .field("leaf surfaces")
                .and_then(|f| f.as_block())
                .map(|block| {
                    block.iter().map(|e| e.read_int_any("surface").and_then(|id| u32::try_from(id).ok()).unwrap_or(u32::MAX)).collect()
                })
                .unwrap_or_default(),
        }
    }

    /// The render cluster containing `point`, or `None` outside the BSP.
    pub fn cluster_at(&self, point: [f32; 3]) -> Option<u16> {
        let leaf = bsp3d_test_point(self.nodes.as_ref()?, &self.planes, 0, point)?;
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
        let Some(nodes) = &self.nodes else { return };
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
            let (Some(Some(bytes)), Some((plane, back, front))) = (self.node_bounds.get(index), nodes.node(index)) else { continue };
            let Some(plane) = self.planes.get(plane as usize) else { continue };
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

    #[test]
    fn receivers_keep_leaf_order_and_apply_volume_filters() {
        let bsp = Halo1ReceiverBsp {
            world: Aabb { min: [-4.0; 3], max: [4.0; 3] },
            nodes: Some(Bsp3dNodes::Classic(vec![[0, flag_ref(0), flag_ref(1)]])),
            planes: vec![RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: 0.0 }],
            node_bounds: vec![Some([64, 192, 64, 192, 64, 192])],
            leaves: vec![
                Some(Leaf { bounds: [0, 126, 0, 255, 0, 255], surfaces: 0..4 }),
                Some(Leaf { bounds: [128, 255, 0, 255, 0, 255], surfaces: 4..6 }),
            ],
            leaf_clusters: vec![7, 9],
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
