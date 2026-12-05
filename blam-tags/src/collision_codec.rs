//! The small collision BSP's packed fields, in one place.
//!
//! [`collision_import`](crate::collision_import) writes these fields and
//! [`collision_verify`](crate::collision_verify) reads them back. They used
//! to carry their own encoders and decoders, with two conventions for a
//! leaf (a set bit on the way out, a complement on the way in) and two for
//! "no child", so the writer and the checker could only agree by care. Both
//! now go through this module, and the tests here pin `unpack(pack(x)) == x`
//! for every encoding.
//!
//! # The reference convention
//!
//! In memory a reference is an `i32`:
//!
//! * `>= 0` is a node index;
//! * [`NONE`] (`-1`) is "no child";
//! * anything else negative is a **flagged** index: bit 31 set over a plain
//!   index ([`flag_ref`] / [`ref_index`]). A bsp3d child flagged this way is
//!   a leaf, a bsp2d child is a surface, a surface's or bsp2d reference's
//!   plane is one the surface faces the back of. It is a set bit, **not** a
//!   bitwise complement.
//!
//! On disk the flag moves to the top bit of the field that carries it: bit
//! 15 of the s15 word ([`pack_s15`]), bit 23 of a 24-bit bsp3d child
//! ([`pack_child24`]). A field's all-ones pattern is [`NONE`], which is why
//! the largest index a field can flag is one less than its mask.
//!
//! # The 2D plane convention
//!
//! A bsp2d node's plane is the line `n·q − d = 0`, and a point goes to the
//! right child when `n·q − d >= 0` — the game's `plane2d_distance_to_point`.
//! The importer builds its lines as `n·q + d = 0`, so [`plane2d_from_line`]
//! negates the constant on the way into the tag and [`plane2d_distance`]
//! evaluates the tag's form; nothing else spells either sign out.
//!
//! Points reach that 2D space through [`PROJECTION`], chosen per plane and
//! facing by [`projection_of`].

use crate::math::RealPlane2d;

/// "No child" / "no reference", in memory. Every packed field's all-ones
/// pattern unpacks to this.
pub const NONE: i32 = -1;

/// Flag a reference as a leaf or a surface rather than a node.
///
/// Bit 31 in memory, which becomes bit 23 inside a packed `bsp3d_node`
/// child and bit 15 through the s15 transport. The low bits stay a plain
/// index — this is **not** a bitwise complement.
pub fn flag_ref(index: usize) -> i32 {
    ((index as u32) | 0x8000_0000) as i32
}

/// The index inside a reference, flagged or not.
pub fn ref_index(encoded: i32) -> usize {
    (encoded as u32 & 0x7FFF_FFFF) as usize
}

/// The index of a flagged reference: `None` for a node index and for
/// [`NONE`].
pub fn flagged(encoded: i32) -> Option<usize> {
    (encoded < 0 && encoded != NONE).then(|| ref_index(encoded))
}

/// The shared s15 + bit15 transport, used by surface planes, bsp2d
/// references and bsp2d children. [`NONE`] is `0xFFFF`; bit 15 carries the
/// flag and maps from bit 31.
pub fn pack_s15(v: i32) -> i16 {
    if v == NONE {
        return -1i16; // 0xFFFF
    }
    // Past fifteen bits the mask would alias another index (or, flagged,
    // the 0xFFFF sentinel); the builders refuse such BSPs before writing.
    debug_assert!((v as u32 & 0x7FFF_FFFF) <= 0x7FFF, "{v:#x} does not fit fifteen bits");
    debug_assert!(v != flag_ref(0x7FFF), "a flagged 0x7FFF is the 0xFFFF sentinel");
    let u = (v as u32) & 0x7FFF;
    let flag = if v < 0 { 0x8000u32 } else { 0 };
    (u | flag) as u16 as i16
}

/// The inverse of [`pack_s15`]: `0xFFFF` is [`NONE`], bit 15 a flagged
/// index.
///
/// A tag field holding the word may come back from the field API as any
/// integer width; its low sixteen bits are the word, so `value as i16` is
/// the argument.
pub fn unpack_s15(word: i16) -> i32 {
    let u = word as u16;
    if u == 0xFFFF {
        return NONE;
    }
    let index = (u & 0x7FFF) as usize;
    if u & 0x8000 != 0 { flag_ref(index) } else { index as i32 }
}

/// A 24-bit child inside the packed `bsp3d_node`. [`NONE`] is `0xFFFFFF`;
/// a leaf sets bit 23.
pub fn pack_child24(c: i32) -> u64 {
    // NONE has to be tested before the flag bit — `flag_ref(0)` is
    // `0x80000000`, which is a perfectly ordinary flagged leaf and must not
    // be mistaken for absence.
    if c == NONE {
        return 0xFF_FFFF;
    }
    if c < 0 {
        // A flagged leaf: keep the index, move the flag from bit 31 to
        // bit 23 where this field carries it.
        let leaf = (c as u32) & 0x7FFF_FFFF;
        return ((leaf & 0x7F_FFFF) | 0x80_0000) as u64;
    }
    (c as u32 & 0xFF_FFFF) as u64
}

/// The inverse of [`pack_child24`], from the field's low 24 bits.
pub fn unpack_child24(c: u64) -> i32 {
    let c = c & 0xFF_FFFF;
    if c == 0xFF_FFFF {
        return NONE;
    }
    if c & 0x80_0000 != 0 {
        return flag_ref((c & 0x7F_FFFF) as usize);
    }
    c as i32
}

/// A `bsp3d_node`'s `node data designator`: plane in bits 0..15, back child
/// in 16..39, front child in 40..63.
pub fn pack_node3d(plane: u32, back: i32, front: i32) -> i64 {
    let plane = (plane as u64) & 0xFFFF;
    (plane | (pack_child24(back) << 16) | (pack_child24(front) << 40)) as i64
}

/// The inverse of [`pack_node3d`]: `(plane, back, front)`.
pub fn unpack_node3d(packed: i64) -> (u32, i32, i32) {
    let v = packed as u64;
    ((v & 0xFFFF) as u32, unpack_child24(v >> 16), unpack_child24(v >> 40))
}

/// The tag's 2D plane for a builder line `n·q + d = 0`: the same line in
/// the game's `n·q − d` form.
pub fn plane2d_from_line(n: [f64; 2], d: f64) -> RealPlane2d {
    RealPlane2d { i: n[0] as f32, j: n[1] as f32, d: -d as f32 }
}

/// A tag 2D plane's signed distance to `q`, as the game reads it: `n·q − d`.
/// A point goes to the right child when this is `>= 0`.
pub fn plane2d_distance(plane: &RealPlane2d, q: [f32; 2]) -> f32 {
    plane.i * q[0] + plane.j * q[1] - plane.d
}

/// The axis a plane most nearly faces: the largest normal component, the
/// first on a tie.
pub fn dominant_axis(n: [f64; 3]) -> usize {
    let a = [n[0].abs(), n[1].abs(), n[2].abs()];
    if a[0] >= a[1] && a[0] >= a[2] {
        0
    } else if a[1] >= a[2] {
        1
    } else {
        2
    }
}

/// The projection table: `(u, v, discarded)` per (axis, sign). The swap
/// between the two sign rows keeps the 2D winding consistent when the
/// plane faces the negative direction.
pub const PROJECTION: [[usize; 3]; 6] = [
    [2, 1, 0], // axis 0, sign 0
    [1, 2, 0], // axis 0, sign 1
    [0, 2, 1], // axis 1, sign 0
    [2, 0, 1], // axis 1, sign 1
    [1, 0, 2], // axis 2, sign 0
    [0, 1, 2], // axis 2, sign 1
];

/// `(axis, sign)` selecting a [`PROJECTION`] row for surfaces on the plane
/// with normal `n`, facing its back when `flipped`.
pub fn projection_of(n: [f64; 3], flipped: bool) -> (usize, bool) {
    let axis = dominant_axis(n);
    (axis, (n[axis] > 0.0) != flipped)
}

/// The [`PROJECTION`] row for `(axis, sign)`.
pub fn projection_row(axis: usize, sign: bool) -> [usize; 3] {
    PROJECTION[2 * axis + usize::from(sign)]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic generator, so the round trips below cover a
    /// spread of values without a dependency.
    struct XorShift(u64);
    impl XorShift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// Every reference a field of `bits` index bits can carry: node
    /// indices, flagged indices below the all-ones mask, and NONE, with
    /// the boundaries and `flag_ref(0)` always included.
    fn references(bits: u32, node_bits: u32) -> Vec<i32> {
        let flag_max = (1u32 << bits) - 2;
        let node_max = (1u32 << node_bits) - 1;
        let mut out = vec![NONE, 0, 1, node_max as i32, flag_ref(0), flag_ref(1), flag_ref(flag_max as usize)];
        let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
        for _ in 0..10_000 {
            let r = rng.next();
            out.push(if r & 1 == 0 {
                ((r >> 1) as u32 % (node_max + 1)) as i32
            } else {
                flag_ref(((r >> 1) as u32 % (flag_max + 1)) as usize)
            });
        }
        out
    }

    #[test]
    fn s15_round_trips_including_the_flag_and_the_sentinel() {
        // Fifteen index bits, flagged or not; 0x7FFF flagged is the sentinel.
        for v in references(15, 15) {
            assert_eq!(unpack_s15(pack_s15(v)), v, "{v:#x}");
        }
        assert_eq!(pack_s15(NONE) as u16, 0xFFFF);
        assert_eq!(pack_s15(flag_ref(0)) as u16, 0x8000, "flagged 0 is a flag, not none");
    }

    #[test]
    fn a_24_bit_child_unpacks_what_it_packs() {
        // A node uses all 24 bits only below the flag; the flag leaves 23.
        for v in references(23, 23) {
            assert_eq!(unpack_child24(pack_child24(v)), v, "{v:#x}");
        }
    }

    #[test]
    fn the_no_child_sentinel_is_all_ones_and_leaf_zero_is_not() {
        assert_eq!(pack_child24(NONE), 0xFF_FFFF, "NONE is the absence sentinel");
        // `flag_ref(0)` is `0x80000000`, which is a real flagged leaf.
        // Testing absence with a sign check instead of `== NONE` would
        // silently turn leaf 0 into "no child".
        assert_eq!(pack_child24(flag_ref(0)), 0x80_0000, "leaf 0 is a leaf, not absence");
        assert_eq!(pack_child24(flag_ref(5)), 0x80_0005);
    }

    #[test]
    fn a_bsp3d_node_packs_plane_and_two_children() {
        let children = references(23, 23);
        let mut rng = XorShift(0xD1B5_4A32_D192_ED03);
        for pair in children.windows(2) {
            let plane = (rng.next() & 0xFFFF) as u32;
            let packed = pack_node3d(plane, pair[0], pair[1]);
            assert_eq!(unpack_node3d(packed), (plane, pair[0], pair[1]), "{packed:#x}");
        }
        let w = pack_node3d(0x1234, 7, flag_ref(3)) as u64;
        assert_eq!(w & 0xFFFF, 0x1234, "plane in bits 0..15");
        assert_eq!((w >> 16) & 0xFF_FFFF, 7, "back child in 16..39");
        assert_eq!((w >> 40) & 0xFF_FFFF, 0x80_0003, "a leaf front child sets bit 23 over its index");
    }

    #[test]
    fn only_a_flagged_reference_has_a_flagged_index() {
        assert_eq!(flagged(flag_ref(0)), Some(0));
        assert_eq!(flagged(flag_ref(9)), Some(9));
        assert_eq!(flagged(NONE), None);
        assert_eq!(flagged(0), None);
        assert_eq!(flagged(12), None);
    }

    /// The tag's line is the builder's line: every point the builder puts on
    /// the positive side of `n·q + d` reads `>= 0` from the tag's plane.
    #[test]
    fn a_tag_plane2d_keeps_the_builders_side() {
        let (n, d) = ([0.6f64, -0.8], 3.5);
        let plane = plane2d_from_line(n, d);
        for q in [[10.0f64, 1.0], [-4.0, 2.0], [0.0, 0.0], [7.0, -9.0]] {
            let builder = n[0] * q[0] + n[1] * q[1] + d;
            let tag = plane2d_distance(&plane, [q[0] as f32, q[1] as f32]);
            assert!((builder as f32 - tag).abs() < 1e-4, "{q:?}: {builder} vs {tag}");
        }
    }

    #[test]
    fn the_projection_table_discards_the_dominant_axis() {
        for axis in 0..3 {
            for sign in [false, true] {
                let t = projection_row(axis, sign);
                assert_eq!(t[2], axis, "the discarded axis is the dominant one");
                let mut seen = [t[0], t[1], t[2]];
                seen.sort_unstable();
                assert_eq!(seen, [0, 1, 2], "a permutation of the three axes");
            }
        }
    }

    #[test]
    fn the_dominant_axis_is_the_largest_component() {
        assert_eq!(dominant_axis([1.0, 0.0, 0.0]), 0);
        assert_eq!(dominant_axis([0.0, -1.0, 0.0]), 1);
        assert_eq!(dominant_axis([0.1, 0.2, -0.9]), 2);
    }

    #[test]
    fn a_flipped_surface_takes_the_other_projection_row() {
        assert_eq!(projection_of([0.0, 0.0, 1.0], false), (2, true));
        assert_eq!(projection_of([0.0, 0.0, 1.0], true), (2, false));
        assert_eq!(projection_of([0.0, -1.0, 0.0], false), (1, false));
        assert_eq!(projection_of([0.0, -1.0, 0.0], true), (1, true));
    }
}
