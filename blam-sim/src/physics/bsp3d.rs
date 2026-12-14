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

/// A Halo Reach / Halo 4 kd supernode (`bsp3d_kd_supdernodes_block`, 128
/// bytes): a four-level heap of fifteen axis-aligned splits over sixteen
/// children, walked before the bsp3d nodes whenever a BSP has any.
///
/// The fields hold the tag's values under the tag's field names, but the
/// game does not read them by those names: it reads the struct as dwords,
/// the splits from dwords 0–14, the sixteen children from dwords 15–30 and
/// the 2-bit axes from dword 31 (Reach MCC `bsp3d_test_point` `[read
/// reach_tag_test 0x140123650]`: `axis = (dword[31] >> 2n) & 3`, child =
/// `dword[n]` for `n` in 15..30; Halo 4 360 `0x82A2C220`, read by package
/// E-D). So the tag's `plane dimensions` is child 0, its `child index 0..14`
/// are children 1..15, and its `child index15` is the axis word. Read them
/// through [`KdSupernode::child`] and [`KdSupernode::axis_word`].
#[derive(Debug, Clone, Default)]
pub struct KdSupernode {
    /// The fifteen splits, heap order.
    pub planes: [f32; 15],
    /// Tag field `plane dimensions`: the game's child 0.
    pub plane_dimensions: u32,
    /// Tag fields `child index 0..15`: the game's children 1..15, then the
    /// axis word.
    pub children: [i32; 16],
}

impl KdSupernode {
    /// Child `k` (0..16) as the game reads it (dword `15 + k`).
    pub fn child(&self, k: usize) -> i32 {
        match k {
            0 => self.plane_dimensions as i32,
            1..=15 => self.children[k - 1],
            _ => 0,
        }
    }

    /// The 2-bit split axes, split `n` in bits `2n..2n+1` (dword 31).
    pub fn axis_word(&self) -> u32 {
        self.children[15] as u32
    }

    /// Split `n`'s axis (0 x, 1 y, 2 z). The field has room for 3, which no
    /// game writes; it is read as z.
    pub fn axis(&self, n: usize) -> usize {
        (((self.axis_word() >> (2 * n)) & 3) as usize).min(2)
    }
}

/// `k_super_node_unused_super_node_child_index`: asserted never reached.
pub const SUPER_NODE_UNUSED_CHILD: i32 = 0;

/// Whether a supernode child is another supernode (neither top bit), a leaf
/// or none (bit 31), or a bsp3d node (bit 30,
/// `BSP3D_KD_SUPER_NODE_CHILD_INDEX_IS_BSP_NODE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SuperNodeChild {
    SuperNode(usize),
    Leaf(u32),
    Outside,
    Node(i32),
}

/// A supernode child, with the leaf index masked as the layout masks it:
/// the low 23 bits for the small layout, 31 for the large (Reach MCC
/// `0x140123650` takes `& 0x7FFFFF` on the small branch, `& 0x7FFFFFFF` on
/// the large).
pub fn super_node_child(child: i32, large: bool) -> SuperNodeChild {
    if (child as u32) & 0xC000_0000 == 0 {
        SuperNodeChild::SuperNode(child as usize)
    } else if child < 0 {
        if child == NONE {
            SuperNodeChild::Outside
        } else {
            SuperNodeChild::Leaf(child as u32 & if large { 0x7FFF_FFFF } else { 0x7F_FFFF })
        }
    } else {
        SuperNodeChild::Node((child as u32 & 0xBFFF_FFFF) as i32)
    }
}

/// Where a point leaves the supernode tree: the walk from supernode 0, four
/// splits a supernode (`p[axis] − split >= 0` goes right, child `2n + 2`),
/// until a child is not a supernode. `None` for a malformed tree (an unused
/// child, a supernode past the block, or a loop).
///
/// Reach MCC `bsp3d_test_point` `[read reach_tag_test 0x140123650]`.
pub fn bsp3d_super_nodes_test_point(supernodes: &[KdSupernode], p: [f32; 3], large: bool) -> Option<SuperNodeChild> {
    let mut index = 0usize;
    for _ in 0..=supernodes.len() {
        let s = supernodes.get(index)?;
        let mut n = 0usize;
        for _ in 0..4 {
            n = 2 * n + 1 + usize::from(p[s.axis(n)] - s.planes[n] >= 0.0);
        }
        let child = s.child(n - 15);
        if child == SUPER_NODE_UNUSED_CHILD {
            return None;
        }
        match super_node_child(child, large) {
            SuperNodeChild::SuperNode(next) => index = next,
            exit => return Some(exit),
        }
    }
    None
}

/// The leaf holding `p`: through the supernodes when there are any, then
/// the bsp3d nodes from where they leave off (from node 0 when there are
/// none). Reach MCC `[read reach_tag_test 0x140123650]`; without
/// supernodes, [`bsp3d_test_point`].
pub fn bsp3d_test_point_with_super_nodes(nodes: &Bsp3dNodes, planes: &[RealPlane3d], supernodes: Option<&[KdSupernode]>, p: [f32; 3]) -> Option<u32> {
    match supernodes {
        Some(s) if !s.is_empty() => match bsp3d_super_nodes_test_point(s, p, matches!(nodes, Bsp3dNodes::Large(_)))? {
            SuperNodeChild::Leaf(leaf) => Some(leaf),
            SuperNodeChild::Outside | SuperNodeChild::SuperNode(_) => None,
            SuperNodeChild::Node(root) => bsp3d_test_point(nodes, planes, root, p),
        },
        _ => bsp3d_test_point(nodes, planes, 0, p),
    }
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
            // The plane is the node's unsigned word: Reach and Halo 4 read it
            // with `movzx` (Reach MCC sapien `0x140532FB1`, Halo 4 MCC sapien
            // `0x14060B691`), and Reach ships packed nodes past 0x7FFF planes
            // (35_island: 43541). Halo 3 and ODST read it signed (`movsx`,
            // halo3.dll `0x18016A51D`, ODST sapien `0x1404DD224`), but no
            // packed-node BSP in their kits reaches 0x8000 planes (at most
            // 31322), so the unsigned read is theirs as well.
            Bsp3dNodes::Small(n) => n.get(index).map(|&packed| unpack_node3d(packed)),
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

    /// A supernode whose fifteen splits are all `x = 0` (axis word 0): x < 0
    /// ends in child 0, x >= 0 in child 15, stored as the tag stores them
    /// (child 0 in `plane dimensions`, child 15 in `child index 14`, the axis
    /// word in `child index15`).
    fn super_node(child0: i32, child15: i32) -> KdSupernode {
        let mut s = KdSupernode { planes: [0.0; 15], plane_dimensions: child0 as u32, children: [0; 16] };
        s.children[14] = child15;
        s.children[15] = 0;
        s
    }

    #[test]
    fn the_supernodes_lead_to_a_leaf_or_into_the_nodes() {
        let (_, nodes, planes) = every_encoding().remove(2);
        // x < 0 → leaf 5 directly; x >= 0 → bsp3d node 0.
        let s = [super_node((0x8000_0005u32) as i32, 0x4000_0000)];
        let at = |p: [f32; 3]| bsp3d_test_point_with_super_nodes(&nodes, &planes, Some(&s), p);
        assert_eq!(at([-5.0, 5.0, -1.0]), Some(5));
        assert_eq!(at([5.0, 5.0, -1.0]), Some(0));
        assert_eq!(at([5.0, 5.0, 1.0]), None);
        // The disagreeing case: the same point without the supernodes walks
        // from node 0 and lands elsewhere.
        assert_eq!(bsp3d_test_point_with_super_nodes(&nodes, &planes, None, [-5.0, 5.0, -1.0]), Some(0));
        // A child that is another supernode is followed; an unused child or
        // a supernode past the block is no answer.
        let chained = [super_node(1, 0x4000_0000), super_node((0x8000_0007u32) as i32, 0)];
        assert_eq!(bsp3d_test_point_with_super_nodes(&nodes, &planes, Some(&chained), [-5.0, 0.0, 0.0]), Some(7));
        // x >= 0 leaves supernode 0 into bsp3d node 0: below the floor, leaf 0.
        assert_eq!(bsp3d_test_point_with_super_nodes(&nodes, &planes, Some(&chained), [5.0, 0.0, -1.0]), Some(0));
        let unused = [super_node(0, 0)];
        assert_eq!(bsp3d_test_point_with_super_nodes(&nodes, &planes, Some(&unused), [-5.0, 0.0, 0.0]), None);
        let dangling = [super_node(9, 0)];
        assert_eq!(bsp3d_test_point_with_super_nodes(&nodes, &planes, Some(&dangling), [-5.0, 0.0, 0.0]), None);
    }

    /// A packed node's plane past 0x7FFF is a plane (Reach MCC sapien
    /// `0x140532FB1`, `movzx`): plane 0x8000, `z = 0`, front leaf 1, back
    /// leaf 0. Control: plane 0x8001 is past the block, no leaf.
    #[test]
    fn a_packed_plane_past_0x7fff_is_a_plane() {
        let mut planes = vec![plane(1.0, 0.0, 0.0, 0.0); 0x8000];
        planes.push(plane(0.0, 0.0, 1.0, 0.0));
        let nodes = Bsp3dNodes::Small(vec![pack_node3d(0x8000, flag_ref(0), flag_ref(1))]);
        assert_eq!(bsp3d_test_point(&nodes, &planes, 0, [0.0, 0.0, 1.0]), Some(1));
        assert_eq!(bsp3d_test_point(&nodes, &planes, 0, [0.0, 0.0, -1.0]), Some(0));
        let past = Bsp3dNodes::Small(vec![pack_node3d(0x8001, flag_ref(0), flag_ref(1))]);
        assert_eq!(bsp3d_test_point(&past, &planes, 0, [0.0, 0.0, 1.0]), None);
    }

    #[test]
    fn a_super_node_leaf_is_masked_by_the_layout() {
        let c = 0x8080_0005u32 as i32;
        assert_eq!(super_node_child(c, false), SuperNodeChild::Leaf(5));
        assert_eq!(super_node_child(c, true), SuperNodeChild::Leaf(0x80_0005));
        assert_eq!(super_node_child(NONE, false), SuperNodeChild::Outside);
        assert_eq!(super_node_child(0x4000_0003, false), SuperNodeChild::Node(3));
        assert_eq!(super_node_child(12, false), SuperNodeChild::SuperNode(12));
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
