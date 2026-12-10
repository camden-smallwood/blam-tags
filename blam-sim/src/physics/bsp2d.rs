//! The 2D BSP inside a leaf, which finds a point's surface (Ares
//! `physics/bsp2d.cpp`). Owned by package E-C.
//!
//! A leaf names its surfaces through *bsp2d references*: one per plane the
//! leaf has surfaces on, each the root of a 2D BSP over the surfaces'
//! projections onto that plane. A point projected onto the plane walks the
//! 2D tree to the surface it lies in.
//!
//! # References in memory
//!
//! Every layout's children are kept here in one convention, the one
//! `blam_tags::collision_codec` documents: `>= 0` a node, `-1` none, and any
//! other negative value a *flagged* index (bit 31 over the index), which for
//! a 2D child is a surface and for a reference's plane says the surfaces face
//! the plane's back. The small layouts' words (bit 15 the flag, `0xFFFF`
//! none) are widened through `collision_codec::unpack_s15`; the classic and
//! large layouts' longs already carry the flag in bit 31.

use blam_tags::math::RealPlane2d;

/// "No child", "no surface", "no reference".
pub const NONE: i32 = -1;

/// A leaf's reference into the 2D BSPs: the plane its surfaces lie on, and
/// the root of the 2D tree over them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bsp2dRef {
    /// The plane's index, flagged (bit 31) when the surfaces face its back.
    pub plane: i32,
    /// The 2D tree's root: a node, a flagged surface, or [`NONE`].
    pub node: i32,
}

impl Default for Bsp2dRef {
    fn default() -> Self {
        Bsp2dRef { plane: NONE, node: NONE }
    }
}

impl Bsp2dRef {
    /// The plane's index, without the facing flag.
    pub fn plane_index(&self) -> u32 {
        self.plane as u32 & 0x7FFF_FFFF
    }

    /// Whether the surfaces face the plane's back.
    pub fn faces_back(&self) -> bool {
        self.plane < 0 && self.plane != NONE
    }
}

/// One 2D BSP node: a line in the projected plane and its two children.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bsp2dNode {
    /// The line `n·q − d = 0`; a point goes right when `n·q − d >= 0`.
    pub plane: RealPlane2d,
    pub left: i32,
    pub right: i32,
}

impl Default for Bsp2dNode {
    fn default() -> Self {
        Bsp2dNode { plane: RealPlane2d::default(), left: NONE, right: NONE }
    }
}

/// How many nodes a 2D walk may visit before the tree is taken to be
/// malformed (a node that names an ancestor would loop forever).
pub const MAXIMUM_BSP2D_WALK: usize = 1024;

/// Which axes of a 3D point make its 2D projection onto a plane, `(u, w)`,
/// indexed by the plane normal's dominant axis and the projection sign.
///
/// MCC CE's table `[read M:0xB14104]` (5-ce §C.1) and the pair Halo 2 reads in
/// its leaf test (`word_BABF14`/`word_BABF16`, H2 tag_test `0x600CE0`).
pub const PROJECTION_AXES: [[(usize, usize); 2]; 3] = [[(2, 1), (1, 2)], [(0, 2), (2, 0)], [(1, 0), (0, 1)]];

/// The dominant axis of a plane normal: z when `|z|` is at least `|x|` and
/// `|y|`, else y when `|y| >= |x|`, else x (`projection_from_vector3d`, in
/// the order the H2 leaf test `0x600CE0` inlines it).
pub fn projection_axis(n: [f32; 3]) -> usize {
    let (x, y, z) = (n[0].abs(), n[1].abs(), n[2].abs());
    if z < y || z < x { usize::from(y >= x) } else { 2 }
}

/// The projection sign: whether the normal's dominant component is
/// positive, flipped when the surfaces face the plane's back
/// (`projection_sign_from_vector3d` against the designator's flag; CE
/// `[read M:0x815AA0]`, Halo 3 `[read halo3_cache_debug 0x82A92AD0]`).
pub fn projection_sign(n: [f32; 3], axis: usize, faces_back: bool) -> bool {
    (n[axis] > 0.0) != faces_back
}

/// `p` projected through `(axis, sign)` (`project_point3d`).
pub fn project_point(p: [f32; 3], axis: usize, sign: bool) -> [f32; 2] {
    let (u, w) = PROJECTION_AXES[axis][usize::from(sign)];
    [p[u], p[w]]
}

/// `n·q − d` (`plane2d_distance_to_point`).
pub fn plane2d_distance(plane: &RealPlane2d, q: [f32; 2]) -> f32 {
    plane.i * q[0] + plane.j * q[1] - plane.d
}

/// The surface the projected point `q` lies in, walking down from `child`;
/// `None` when the walk ends on no surface (or the tree is malformed).
///
/// `bsp2d_test_point`: CE MCC `[read M:0x813D20]`, Halo 3 `[read
/// halo3_cache_debug 0x82D18378]`, Ares `bsp2d.cpp` (`0x180576A50`). A node
/// sends the point right when `n·q − d >= 0`. A reference root that is
/// already a flagged surface (or none) is answered without a node, as the
/// small layouts' sign-extended roots are in the game.
pub fn bsp2d_test_point(nodes: &[Bsp2dNode], q: [f32; 2], mut child: i32) -> Option<u32> {
    let mut steps = 0;
    while child >= 0 {
        let node = nodes.get(child as usize)?;
        child = if plane2d_distance(&node.plane, q) >= 0.0 { node.right } else { node.left };
        steps += 1;
        if steps > MAXIMUM_BSP2D_WALK {
            return None;
        }
    }
    (child != NONE).then_some(child as u32 & 0x7FFF_FFFF)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(i: f32, j: f32, d: f32) -> RealPlane2d {
        RealPlane2d { i, j, d }
    }

    fn surface(i: u32) -> i32 {
        (i | 0x8000_0000) as i32
    }

    #[test]
    fn a_point_goes_right_on_and_in_front_of_the_line_and_left_behind_it() {
        // x >= 1 → surface 7, else surface 3.
        let nodes = [Bsp2dNode { plane: line(1.0, 0.0, 1.0), left: surface(3), right: surface(7) }];
        assert_eq!(bsp2d_test_point(&nodes, [2.0, 0.0], 0), Some(7));
        assert_eq!(bsp2d_test_point(&nodes, [1.0, 5.0], 0), Some(7));
        assert_eq!(bsp2d_test_point(&nodes, [0.5, 0.0], 0), Some(3));
    }

    #[test]
    fn a_root_that_is_a_surface_or_none_needs_no_node() {
        assert_eq!(bsp2d_test_point(&[], [0.0, 0.0], surface(9)), Some(9));
        assert_eq!(bsp2d_test_point(&[], [0.0, 0.0], NONE), None);
        // The disagreeing case: a node index past the block is no answer,
        // not a surface.
        assert_eq!(bsp2d_test_point(&[], [0.0, 0.0], 4), None);
    }

    #[test]
    fn a_node_that_names_itself_ends_the_walk() {
        let nodes = [Bsp2dNode { plane: line(0.0, 0.0, 0.0), left: 0, right: 0 }];
        assert_eq!(bsp2d_test_point(&nodes, [0.0, 0.0], 0), None);
    }

    #[test]
    fn the_projection_drops_the_dominant_axis_and_keeps_the_winding() {
        // A floor (+z): dominant z, sign +, so (u, w) = (0, 1).
        let n = [0.0, 0.1, 0.99];
        let axis = projection_axis(n);
        assert_eq!(axis, 2);
        assert!(projection_sign(n, axis, false));
        assert_eq!(project_point([1.0, 2.0, 3.0], axis, true), [1.0, 2.0]);
        // Facing the back flips the sign and so swaps the axes.
        assert!(!projection_sign(n, axis, true));
        assert_eq!(project_point([1.0, 2.0, 3.0], axis, false), [2.0, 1.0]);
        // Ties go to z, then to y.
        assert_eq!(projection_axis([1.0, 1.0, 1.0]), 2);
        assert_eq!(projection_axis([1.0, 1.0, 0.0]), 1);
        assert_eq!(projection_axis([-2.0, 1.0, 0.0]), 0);
    }
}
