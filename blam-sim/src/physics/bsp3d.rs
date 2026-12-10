//! Point tests through a 3D BSP over its three node encodings, and Halo 4's
//! kd supernodes (Ares `physics/bsp3d.cpp`). Owned by package E-C.
//!
//! # The three node encodings
//!
//! | Encoding | Games | Node | Leaf child |
//! |---|---|---|---|
//! | [`Bsp3dNodes::Classic`] | Halo CE; Halo 2 version-0 tags | `long plane, back, front` (12 bytes) | negative; `-1` none, else `child & 0x7FFFFFFF` |
//! | [`Bsp3dNodes::Small`] | Halo 2 (version 2), Halo 3 onward `collision bsp` | packed: `plane` s16 in bits 0–15, `back` 24 bits at 16–39, `front` 24 bits at 40–63 | bit 23 of the child; `0xFFFFFF` none |
//! | [`Bsp3dNodes::Large`] | MCC Halo 3 and ODST `large collision bsp` | `long plane, back, front` (12 bytes) | as Classic |
//!
//! Every encoding is read here into one convention, the codec's: a child
//! `>= 0` is a node, `-1` none, any other negative value a leaf flagged in
//! bit 31.

use blam_tags::collision_codec::unpack_node3d;
use blam_tags::math::{RealPlane3d, RealPoint3d};

use crate::physics::collision_bsp::Bsp3dNodes;

/// "No child": outside the BSP.
pub const NONE: i32 = -1;

/// The deepest a point walk goes before the tree is taken to be malformed.
/// Tool builds trees at most `MAXIMUM_BSP3D_DEPTH` (128) deep (Ares
/// `bsp3d.h`); a node naming an ancestor would otherwise loop forever.
pub const MAXIMUM_BSP3D_WALK: usize = 1024;

/// A Halo Reach / Halo 4 kd supernode: fifteen axis-aligned split values
/// over sixteen children, an acceleration structure built beside the bsp3d
/// nodes (`bsp3d_kd_supdernodes_block`). The point walk here runs over the
/// nodes, which every layout keeps; supernodes are decoded for completeness
/// and not walked.
#[derive(Debug, Clone, Default)]
pub struct KdSupernode {
    pub planes: [f32; 15],
    pub plane_dimensions: u32,
    pub children: [i32; 16],
}

impl Bsp3dNodes {
    /// How many nodes there are.
    pub fn len(&self) -> usize {
        match self {
            Bsp3dNodes::Classic(n) | Bsp3dNodes::Large(n) => n.len(),
            Bsp3dNodes::Small(n) => n.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Node `index` as `(plane, back, front)`, children in the codec's
    /// convention; `None` past the end.
    pub fn node(&self, index: usize) -> Option<(u32, i32, i32)> {
        match self {
            Bsp3dNodes::Classic(n) | Bsp3dNodes::Large(n) => n.get(index).map(|&[plane, back, front]| (plane as u32, back, front)),
            // The plane is a signed word in the game (`(__int16)node`), so an
            // index past 0x7FFF reads negative and names no plane.
            Bsp3dNodes::Small(n) => n.get(index).map(|&packed| {
                let (plane, back, front) = unpack_node3d(packed);
                (if plane & 0x8000 != 0 { u32::MAX } else { plane }, back, front)
            }),
        }
    }
}

/// `n·p − d` (`plane3d_distance_to_point`).
pub fn plane3d_distance(plane: &RealPlane3d, p: [f32; 3]) -> f32 {
    plane.i * p[0] + plane.j * p[1] + plane.k * p[2] - plane.d
}

/// `[x, y, z]` of a point.
pub fn xyz(p: RealPoint3d) -> [f32; 3] {
    [p.x, p.y, p.z]
}

/// The leaf holding `p`, walking down from node `root`; `None` outside the
/// BSP (the walk ends on "no child"), or when the tree names a node or plane
/// it does not have.
///
/// `bsp3d_test_point`: a node sends the point to its front child when `n·p −
/// d >= 0`, else to its back child, until a child is a leaf. Read in CE MCC
/// `[read M:0x814480]` (5-ce §A.2), Halo 2 MCC `[read H2 tag_test
/// 0x4BFE90]` (children are the signed 24 bits at bytes 2–4 and 5–7),
/// Halo 3 MCC `bsp3d_test_point_compact_or_large_mcc` `[read halo3.dll
/// 0x18016A4C4]` (both the packed and the 12-byte large node), and Ares
/// `bsp3d.cpp` (`0x1803342E0`).
pub fn bsp3d_test_point(nodes: &Bsp3dNodes, planes: &[RealPlane3d], root: i32, p: [f32; 3]) -> Option<u32> {
    let mut child = root;
    let mut steps = 0;
    while child >= 0 {
        let (plane, back, front) = nodes.node(child as usize)?;
        let plane = planes.get(plane as usize)?;
        child = if plane3d_distance(plane, p) >= 0.0 { front } else { back };
        steps += 1;
        if steps > MAXIMUM_BSP3D_WALK {
            return None;
        }
    }
    (child != NONE).then_some(child as u32 & 0x7FFF_FFFF)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::collision_codec::{flag_ref, pack_node3d};

    fn plane(i: f32, j: f32, k: f32, d: f32) -> RealPlane3d {
        RealPlane3d { i, j, k, d }
    }

    /// Two planes: z = 0 then x = 0 above it. Leaves: 0 below the floor, 1
    /// above it with x < 0, none above it with x >= 0.
    fn tree(nodes: impl Fn(&[(u32, i32, i32)]) -> Bsp3dNodes) -> (Bsp3dNodes, Vec<RealPlane3d>) {
        let raw = [(0, flag_ref(0), 1), (1, flag_ref(1), NONE)];
        (nodes(&raw), vec![plane(0.0, 0.0, 1.0, 0.0), plane(1.0, 0.0, 0.0, 0.0)])
    }

    fn every_encoding() -> Vec<(&'static str, Bsp3dNodes, Vec<RealPlane3d>)> {
        let classic = tree(|r| Bsp3dNodes::Classic(r.iter().map(|&(p, b, f)| [p as i32, b, f]).collect()));
        let large = tree(|r| Bsp3dNodes::Large(r.iter().map(|&(p, b, f)| [p as i32, b, f]).collect()));
        let small = tree(|r| Bsp3dNodes::Small(r.iter().map(|&(p, b, f)| pack_node3d(p, b, f)).collect()));
        vec![("classic", classic.0, classic.1), ("large", large.0, large.1), ("small", small.0, small.1)]
    }

    #[test]
    fn a_point_lands_in_the_same_leaf_through_every_encoding() {
        for (name, nodes, planes) in every_encoding() {
            assert_eq!(bsp3d_test_point(&nodes, &planes, 0, [5.0, 5.0, -1.0]), Some(0), "{name}");
            assert_eq!(bsp3d_test_point(&nodes, &planes, 0, [-5.0, 5.0, 1.0]), Some(1), "{name}");
            // On a plane counts as in front of it.
            assert_eq!(bsp3d_test_point(&nodes, &planes, 0, [-5.0, 0.0, 0.0]), Some(1), "{name}");
            // The disagreeing case: the front of x = 0 above the floor is
            // outside the BSP.
            assert_eq!(bsp3d_test_point(&nodes, &planes, 0, [5.0, 5.0, 1.0]), None, "{name}");
        }
    }

    #[test]
    fn a_tree_that_names_what_it_lacks_or_itself_gives_no_leaf() {
        let planes = vec![plane(0.0, 0.0, 1.0, 0.0)];
        let missing_plane = Bsp3dNodes::Classic(vec![[4, NONE, NONE]]);
        assert_eq!(bsp3d_test_point(&missing_plane, &planes, 0, [0.0; 3]), None);
        let missing_node = Bsp3dNodes::Classic(vec![[0, 7, 7]]);
        assert_eq!(bsp3d_test_point(&missing_node, &planes, 0, [0.0; 3]), None);
        let own_child = Bsp3dNodes::Classic(vec![[0, 0, 0]]);
        assert_eq!(bsp3d_test_point(&own_child, &planes, 0, [0.0; 3]), None);
    }
}
