//! Reach's structure super node tree: which cluster portals and seams lie in
//! each part of a BSP's kd supernodes, and the walk that finds them for a box.
//!
//! The supernodes are the structure collision's (`bsp3d supernodes` of the
//! resource's `collision bsp`, else its `large collision bsp`; Reach Sapien
//! `0x14044E030`). The sbsp's `super node parent mappings` say, per supernode,
//! which of its fifteen splits and sixteen child slots carry traversal
//! geometry (`has_traversal_geometry_mask`) and where the first of them is in
//! `structure_super_node_traversal_geometry_block`
//! (`first_traversal_geometry_index`); each of those lists the
//! `portal_indices` and `seam_indices` met there. Sapien keeps the three
//! blocks with each BSP's context (`0x14057E160` copies sbsp `+0x7C`, `+0x88`
//! and `+0x94` to context `+0x28`, `+0x34` and `+0x40`); the walk reads the
//! mappings and the traversal geometry. The `super node recursable_masks`
//! and the mappings' other fields steer only where the walk registers its
//! volume in the collision hierarchy (`0x1407992E0`), never which geometry
//! it reaches, and are not read.
//!
//! An object joins the clusters whose portals and seams the walk reaches
//! ([`structure_clusters_in_super_nodes`](crate::structures::cluster_partitions::structure_clusters_in_super_nodes)).

use blam_tags::TagStruct;
use blam_tags::math::RealBounds;

use crate::physics::bsp3d::{KdSupernode, SUPER_NODE_UNUSED_CHILD};
use crate::physics::collision_bsp::read_supernodes;

/// What the walk reads of one `super node parent mappings` element
/// (`s_structure_super_node_mapping`, 20 bytes).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SuperNodeMapping {
    /// `has_traversal_geometry_mask`: bit `n` for split `n` (0..15), bit
    /// `15 + k` for child slot `k`.
    pub has_traversal_geometry_mask: u32,
    /// `first_traversal_geometry_index`: the geometry of the lowest set bit;
    /// each higher bit takes the next.
    pub first_traversal_geometry_index: i16,
}

/// One `structure_super_node_traversal_geometry_block` element.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SuperNodeTraversalGeometry {
    /// `portal_indices`: into the BSP's `cluster portals`.
    pub portal_indices: Vec<i16>,
    /// `seam_indices`: the seam slots, as `seam identifiers` counts them.
    pub seam_indices: Vec<i16>,
}

/// A Reach BSP's supernodes with their traversal geometry.
#[derive(Debug, Clone, Default)]
pub struct StructureSuperNodes {
    pub super_nodes: Vec<KdSupernode>,
    /// One per supernode.
    pub mappings: Vec<SuperNodeMapping>,
    pub traversal_geometry: Vec<SuperNodeTraversalGeometry>,
}

impl StructureSuperNodes {
    /// The tree of an sbsp's root, or `None` where its structure collision has
    /// no supernodes.
    pub fn read(root: &TagStruct<'_>) -> Option<Self> {
        let block = |path: &str| root.field_path(path).and_then(|f| f.as_block()).filter(|b| b.len() == 1);
        let collision = block("resource interface/raw_resources[0]/raw_items/collision bsp")
            .or_else(|| block("resource interface/raw_resources[0]/raw_items/large collision bsp"))?;
        let super_nodes = read_supernodes(&collision.element(0)?)?;
        if super_nodes.is_empty() {
            return None;
        }
        let mappings = root
            .elements("super node parent mappings")
            .iter()
            .map(|mapping| SuperNodeMapping {
                has_traversal_geometry_mask: mapping.int("has_traversal_geometry_mask") as u32,
                first_traversal_geometry_index: mapping.int("first_traversal_geometry_index") as i16,
            })
            .collect();
        let traversal_geometry = root
            .elements("structure_super_node_traversal_geometry_block")
            .iter()
            .map(|geometry| SuperNodeTraversalGeometry {
                portal_indices: indices(geometry, "portal_indices"),
                seam_indices: indices(geometry, "seam_indices"),
            })
            .collect();
        Some(Self { super_nodes, mappings, traversal_geometry })
    }

    /// The traversal geometry at split or child slot `node` of supernode
    /// `super_node`, if its bit is set: the first index plus the set bits
    /// below it (Reach Sapien `0x14079B210`).
    pub fn traversal_geometry(&self, super_node: usize, node: usize) -> Option<&SuperNodeTraversalGeometry> {
        let mapping = self.mappings.get(super_node)?;
        let bit = 1u32.checked_shl(u32::try_from(node).ok()?)?;
        if mapping.has_traversal_geometry_mask & bit == 0 {
            return None;
        }
        let index = i32::from(mapping.first_traversal_geometry_index) + (mapping.has_traversal_geometry_mask & (bit - 1)).count_ones() as i32;
        self.traversal_geometry.get(usize::try_from(index).ok()?)
    }

    /// The traversal geometry the box `bounds` reaches, in the walk's order
    /// (Reach Sapien `0x140798AA0`).
    ///
    /// From supernode 0, each place is asked for its geometry first; a place
    /// with some ends the walk below it. Otherwise a split takes the side the
    /// box lies on, `bounds − split >= 0` being above (child `2n + 2`), or
    /// both sides when the box crosses it; after four splits the child slot
    /// goes on in another supernode, and ends at a leaf, a bsp3d node or an
    /// unused child.
    pub fn reached_geometry(&self, bounds: &[RealBounds; 3]) -> Vec<&SuperNodeTraversalGeometry> {
        let mut out = Vec::new();
        self.walk(bounds, 0, 0, 0, &mut out);
        out
    }

    fn walk<'s>(&'s self, bounds: &[RealBounds; 3], mut super_node: usize, mut node: usize, mut hops: usize, out: &mut Vec<&'s SuperNodeTraversalGeometry>) {
        loop {
            let Some(s) = self.super_nodes.get(super_node) else { return };
            if let Some(geometry) = self.traversal_geometry(super_node, node) {
                out.push(geometry);
                return;
            }
            if node >= 15 {
                // 0x14079905C: a child with bit 31 or 30 is a leaf or a bsp3d
                // node, 0 is unused; any other is the next supernode.
                let child = s.child(node - 15);
                if child == SUPER_NODE_UNUSED_CHILD || (child as u32) & 0xC000_0000 != 0 {
                    return;
                }
                // A tree whose children lead back up is malformed.
                hops += 1;
                if hops > self.super_nodes.len() {
                    return;
                }
                super_node = child as usize;
                node = 0;
                continue;
            }
            let axis = s.axis(node);
            let split = s.planes[node];
            let lower_above = bounds[axis].lower - split >= 0.0;
            let upper_above = bounds[axis].upper - split >= 0.0;
            if lower_above != upper_above {
                self.walk(bounds, super_node, 2 * node + 1, hops, out);
                self.walk(bounds, super_node, 2 * node + 2, hops, out);
                return;
            }
            node = 2 * node + 1 + usize::from(lower_above);
        }
    }
}

/// The `index` of each element of a geometry's index block.
fn indices(geometry: &TagStruct<'_>, block: &str) -> Vec<i16> {
    geometry.elements(block).iter().map(|element| element.int("index") as i16).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bounds(x: [f32; 2]) -> [RealBounds; 3] {
        [RealBounds { lower: x[0], upper: x[1] }, RealBounds { lower: 0.0, upper: 1.0 }, RealBounds { lower: 0.0, upper: 1.0 }]
    }

    /// Supernode 0 splits x at 15 (axis word 0: every split along x); the
    /// side below carries geometry 0, the side above runs on through its
    /// splits to child slot 15 + 15, which is supernode 1, whose root
    /// carries geometry 1.
    fn tree() -> StructureSuperNodes {
        let mut root = KdSupernode::default();
        root.planes[0] = 15.0;
        // Above 15 the splits at 2, 6 and 14 send x >= 15 to slot 30.
        for node in [2, 6, 14] {
            root.planes[node] = 15.0;
        }
        root.children[14] = 1;
        StructureSuperNodes {
            super_nodes: vec![root, KdSupernode::default()],
            mappings: vec![
                SuperNodeMapping { has_traversal_geometry_mask: 1 << 1, first_traversal_geometry_index: 0 },
                SuperNodeMapping { has_traversal_geometry_mask: 1, first_traversal_geometry_index: 1 },
            ],
            traversal_geometry: vec![
                SuperNodeTraversalGeometry { portal_indices: vec![0], seam_indices: Vec::new() },
                SuperNodeTraversalGeometry { portal_indices: vec![1], seam_indices: vec![3] },
            ],
        }
    }

    /// A box on one side of a split reaches that side's geometry alone; one
    /// across it reaches both, below first; the way above goes through child
    /// slot 30 into supernode 1.
    #[test]
    fn a_box_reaches_the_geometry_of_the_sides_it_lies_on() {
        let tree = tree();
        let portals = |x| tree.reached_geometry(&bounds(x)).iter().flat_map(|g| g.portal_indices.clone()).collect::<Vec<_>>();
        assert_eq!(portals([2.0, 9.0]), [0]);
        assert_eq!(portals([16.0, 20.0]), [1]);
        assert_eq!(portals([14.0, 16.0]), [0, 1]);
        // At the split itself a box counts as above.
        assert_eq!(portals([15.0, 15.0]), [1]);
    }

    /// The geometry of a set bit is the first index plus the set bits below
    /// it; a clear bit has none.
    #[test]
    fn a_bit_takes_the_geometry_after_the_bits_below_it() {
        let tree = StructureSuperNodes {
            mappings: vec![SuperNodeMapping { has_traversal_geometry_mask: (1 << 2) | (1 << 5) | (1 << 30), first_traversal_geometry_index: 1 }],
            traversal_geometry: (0..4).map(|i| SuperNodeTraversalGeometry { portal_indices: vec![i], seam_indices: Vec::new() }).collect(),
            ..StructureSuperNodes::default()
        };
        let at = |node| tree.traversal_geometry(0, node).map(|g| g.portal_indices[0]);
        assert_eq!([at(2), at(5), at(30), at(3)], [Some(1), Some(2), Some(3), None]);
    }
}
