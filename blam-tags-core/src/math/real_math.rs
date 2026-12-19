//! Real vector, point, quaternion and plane maths (Ares `math/real_math`):
//! the operators and methods of the `Real*` types, and the same maths on
//! plain `[f32; 3]` arrays for callers that hold them.

use std::ops::{Add, AddAssign, Index, IndexMut, Mul, Neg, Sub};

use super::matrix_math::{max_axis_scale, transform_point};
use super::{RealPlane3d, RealPoint2d, RealPoint3d, RealQuaternion, RealVector2d, RealVector3d};

//================================================================================
// RealVector2d / RealVector3d
//================================================================================

impl RealVector2d {
    /// Zero vector — `(0, 0)`.
    pub const ZERO: Self = Self { i: 0.0, j: 0.0 };

    /// One on both axes: a scale that changes nothing.
    pub const ONE: Self = Self { i: 1.0, j: 1.0 };

    /// Dot product.
    pub fn dot(self, other: Self) -> f32 {
        self.i * other.i + self.j * other.j
    }

    /// Squared Euclidean length.
    pub fn length_squared(self) -> f32 { self.dot(self) }

    /// Euclidean length.
    pub fn length(self) -> f32 { self.length_squared().sqrt() }

    /// Length-normalize, returning [`Self::ZERO`] for near-zero vectors
    /// rather than NaNs.
    pub fn normalized(self) -> Self {
        let m = self.length();
        if m < 1e-12 { Self::ZERO } else { Self { i: self.i / m, j: self.j / m } }
    }

    /// Reinterpret this vector's coordinates as a point.
    pub fn as_point(self) -> RealPoint2d { RealPoint2d { x: self.i, y: self.j } }

    /// Component pair `[i, j]`.
    pub fn to_array(self) -> [f32; 2] { [self.i, self.j] }
}

impl Add for RealVector2d {
    type Output = Self;
    fn add(self, rhs: Self) -> Self { Self { i: self.i + rhs.i, j: self.j + rhs.j } }
}
impl Sub for RealVector2d {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self { Self { i: self.i - rhs.i, j: self.j - rhs.j } }
}
impl Mul<f32> for RealVector2d {
    type Output = Self;
    fn mul(self, k: f32) -> Self { Self { i: self.i * k, j: self.j * k } }
}
impl Neg for RealVector2d {
    type Output = Self;
    fn neg(self) -> Self { Self { i: -self.i, j: -self.j } }
}

impl AddAssign for RealVector2d {
    fn add_assign(&mut self, rhs: Self) { *self = *self + rhs; }
}

/// `RealVector2d` and `RealPoint2d` by axis (`real_vector2d::n`), and from
/// their two parts.
macro_rules! by_axis {
    ($type:ident, $first:ident, $second:ident) => {
        impl $type {
            /// Each part as `part` gives it for its axis, 0 then 1.
            pub fn from_fn(part: impl FnMut(usize) -> f32) -> Self { Self::from(std::array::from_fn(part)) }
        }
        impl From<[f32; 2]> for $type {
            fn from([$first, $second]: [f32; 2]) -> Self { Self { $first, $second } }
        }
        impl Index<usize> for $type {
            type Output = f32;
            fn index(&self, axis: usize) -> &f32 {
                match axis {
                    0 => &self.$first,
                    1 => &self.$second,
                    _ => panic!("axis {axis} of a 2D type"),
                }
            }
        }
        impl IndexMut<usize> for $type {
            fn index_mut(&mut self, axis: usize) -> &mut f32 {
                match axis {
                    0 => &mut self.$first,
                    1 => &mut self.$second,
                    _ => panic!("axis {axis} of a 2D type"),
                }
            }
        }
    };
}
by_axis!(RealVector2d, i, j);
by_axis!(RealPoint2d, x, y);

impl RealVector3d {
    /// Zero vector — `(0, 0, 0)`.
    pub const ZERO: Self = Self { i: 0.0, j: 0.0, k: 0.0 };

    /// Dot product.
    pub fn dot(self, other: Self) -> f32 {
        self.i * other.i + self.j * other.j + self.k * other.k
    }

    /// Cross product `self × other`.
    pub fn cross(self, other: Self) -> Self {
        Self {
            i: self.j * other.k - self.k * other.j,
            j: self.k * other.i - self.i * other.k,
            k: self.i * other.j - self.j * other.i,
        }
    }

    /// Squared Euclidean length.
    pub fn length_squared(self) -> f32 { self.dot(self) }

    /// Euclidean length.
    pub fn length(self) -> f32 { self.length_squared().sqrt() }

    /// Length-normalize, returning [`Self::ZERO`] for near-zero vectors
    /// rather than NaNs.
    pub fn normalized(self) -> Self {
        let m = self.length();
        if m < 1e-12 { Self::ZERO } else { Self { i: self.i / m, j: self.j / m, k: self.k / m } }
    }

    /// Reinterpret this vector's coordinates as a point. Useful when
    /// a vector arithmetic result needs to be stored in a point slot
    /// (the schema sometimes models offsets as `real_vector_3d` and
    /// the consuming struct as `real_point_3d`).
    pub fn as_point(self) -> RealPoint3d { RealPoint3d { x: self.i, y: self.j, z: self.k } }

    /// Component triple `[i, j, k]`. Convenient for piping into
    /// generic writers that expect a slice of floats.
    pub fn to_array(self) -> [f32; 3] { [self.i, self.j, self.k] }
}

impl Add for RealVector3d {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self { i: self.i + rhs.i, j: self.j + rhs.j, k: self.k + rhs.k }
    }
}
impl Sub for RealVector3d {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self { i: self.i - rhs.i, j: self.j - rhs.j, k: self.k - rhs.k }
    }
}
impl Mul<f32> for RealVector3d {
    type Output = Self;
    fn mul(self, k: f32) -> Self { Self { i: self.i * k, j: self.j * k, k: self.k * k } }
}
impl Neg for RealVector3d {
    type Output = Self;
    fn neg(self) -> Self { Self { i: -self.i, j: -self.j, k: -self.k } }
}

//================================================================================
// RealPoint2d / RealPoint3d
//================================================================================

impl RealPoint2d {
    /// Origin — `(0, 0)`.
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    /// Treat this point's coordinates as a free vector. Useful when
    /// you need vector arithmetic on a coordinate triple that the
    /// schema modeled as a point.
    pub fn as_vector(self) -> RealVector2d { RealVector2d { i: self.x, j: self.y } }

    /// Distance to another point.
    pub fn distance_to(self, other: Self) -> f32 {
        (self - other).length()
    }

    /// Squared distance to another point.
    pub fn distance_squared_to(self, other: Self) -> f32 {
        (self - other).length_squared()
    }

    /// Multiply every coordinate by `k`. Equivalent to `self * k`.
    pub fn scaled(self, k: f32) -> Self { self * k }

    /// Component pair `[x, y]`.
    pub fn to_array(self) -> [f32; 2] { [self.x, self.y] }
}

impl Add<RealVector2d> for RealPoint2d {
    type Output = Self;
    fn add(self, rhs: RealVector2d) -> Self { Self { x: self.x + rhs.i, y: self.y + rhs.j } }
}
impl Sub<RealVector2d> for RealPoint2d {
    type Output = Self;
    fn sub(self, rhs: RealVector2d) -> Self { Self { x: self.x - rhs.i, y: self.y - rhs.j } }
}
impl Sub for RealPoint2d {
    type Output = RealVector2d;
    fn sub(self, rhs: Self) -> RealVector2d {
        RealVector2d { i: self.x - rhs.x, j: self.y - rhs.y }
    }
}
impl Mul<f32> for RealPoint2d {
    type Output = Self;
    fn mul(self, k: f32) -> Self { Self { x: self.x * k, y: self.y * k } }
}

impl RealPoint3d {
    /// Origin — `(0, 0, 0)`.
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };

    /// Treat this point's coordinates as a free vector. Useful when
    /// you need vector arithmetic on a coordinate triple that the
    /// schema modeled as a point — and for converting an offset that
    /// came in via `RealPoint3d` so it can feed [`RealQuaternion::rotate`]
    /// or vector-only operations.
    pub fn as_vector(self) -> RealVector3d {
        RealVector3d { i: self.x, j: self.y, k: self.z }
    }

    /// Distance to another point.
    pub fn distance_to(self, other: Self) -> f32 {
        (self - other).length()
    }

    /// Squared distance to another point.
    pub fn distance_squared_to(self, other: Self) -> f32 {
        (self - other).length_squared()
    }

    /// Multiply every coordinate by `k`. Equivalent to `self * k`.
    pub fn scaled(self, k: f32) -> Self { self * k }

    /// Component triple `[x, y, z]`.
    pub fn to_array(self) -> [f32; 3] { [self.x, self.y, self.z] }
}

impl Add<RealVector3d> for RealPoint3d {
    type Output = Self;
    fn add(self, rhs: RealVector3d) -> Self {
        Self { x: self.x + rhs.i, y: self.y + rhs.j, z: self.z + rhs.k }
    }
}
impl Sub<RealVector3d> for RealPoint3d {
    type Output = Self;
    fn sub(self, rhs: RealVector3d) -> Self {
        Self { x: self.x - rhs.i, y: self.y - rhs.j, z: self.z - rhs.k }
    }
}
impl Sub for RealPoint3d {
    type Output = RealVector3d;
    fn sub(self, rhs: Self) -> RealVector3d {
        RealVector3d { i: self.x - rhs.x, j: self.y - rhs.y, k: self.z - rhs.z }
    }
}
impl Mul<f32> for RealPoint3d {
    type Output = Self;
    fn mul(self, k: f32) -> Self { Self { x: self.x * k, y: self.y * k, z: self.z * k } }
}

//================================================================================
// RealQuaternion
//================================================================================

impl RealQuaternion {
    /// Identity rotation: `(0, 0, 0, 1)`. **Note**: distinct from the
    /// derived `Default` (`(0, 0, 0, 0)`).
    pub const IDENTITY: Self = Self { i: 0.0, j: 0.0, k: 0.0, w: 1.0 };

    /// Component-wise dot product. Used by `nlerp` for short-arc
    /// detection (negative dot → flip one quat to take the shorter
    /// rotational path).
    pub fn dot(self, other: Self) -> f32 {
        self.i * other.i + self.j * other.j + self.k * other.k + self.w * other.w
    }

    /// Squared 4D length.
    pub fn length_squared(self) -> f32 { self.dot(self) }

    /// 4D length.
    pub fn length(self) -> f32 { self.length_squared().sqrt() }

    /// Unit-normalize. Mirrors `fast_quaternion_normalize` from the H3
    /// binary — divides by the magnitude. Returns the input unchanged
    /// on a zero-magnitude quat (no `1/0` blow-up; callers can detect
    /// the zero case by checking `i==j==k==w==0`).
    pub fn normalized(self) -> Self {
        let mag2 = self.length_squared();
        if mag2 <= 0.0 || !mag2.is_finite() { return self; }
        let inv = mag2.sqrt().recip();
        Self { i: self.i * inv, j: self.j * inv, k: self.k * inv, w: self.w * inv }
    }

    /// Conjugate: negate the imaginary part, keep `w`. For unit
    /// quaternions this is the inverse rotation.
    pub fn conjugate(self) -> Self {
        Self { i: -self.i, j: -self.j, k: -self.k, w: self.w }
    }

    /// Construct from three column basis vectors of an orthonormal
    /// rotation matrix. Standard trace-and-largest-diagonal extraction.
    pub fn from_basis_columns(c0: RealVector3d, c1: RealVector3d, c2: RealVector3d) -> Self {
        let (m00, m10, m20) = (c0.i, c0.j, c0.k);
        let (m01, m11, m21) = (c1.i, c1.j, c1.k);
        let (m02, m12, m22) = (c2.i, c2.j, c2.k);
        let trace = m00 + m11 + m22;
        if trace > 0.0 {
            let s = (trace + 1.0).sqrt() * 2.0;
            Self { i: (m21 - m12) / s, j: (m02 - m20) / s, k: (m10 - m01) / s, w: 0.25 * s }
        } else if m00 > m11 && m00 > m22 {
            let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
            Self { i: 0.25 * s, j: (m01 + m10) / s, k: (m02 + m20) / s, w: (m21 - m12) / s }
        } else if m11 > m22 {
            let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
            Self { i: (m01 + m10) / s, j: 0.25 * s, k: (m12 + m21) / s, w: (m02 - m20) / s }
        } else {
            let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
            Self { i: (m02 + m20) / s, j: (m12 + m21) / s, k: 0.25 * s, w: (m10 - m01) / s }
        }
    }

    /// Shortest-arc rotation between two unit vectors. Mirrors
    /// TagTool's `QuaternionFromVector` helper used in JMS phmo
    /// pill orientation. Degenerate cases (parallel or
    /// anti-parallel inputs) collapse to identity or a 180° rotation
    /// around an arbitrary perpendicular axis.
    pub fn shortest_arc(from: RealVector3d, to: RealVector3d) -> Self {
        let to_n = to.normalized();
        if to_n == RealVector3d::ZERO { return Self::IDENTITY; }
        let from_n = from.normalized();
        if from_n == RealVector3d::ZERO { return Self::IDENTITY; }
        let dot = from_n.dot(to_n);
        if dot > 0.999_999 { return Self::IDENTITY; }
        if dot < -0.999_999 {
            // 180° around any perpendicular axis.
            let perp = if from_n.i.abs() < 0.9 {
                RealVector3d { i: 1.0, j: 0.0, k: 0.0 }
            } else {
                RealVector3d { i: 0.0, j: 1.0, k: 0.0 }
            };
            let axis = from_n.cross(perp).normalized();
            return Self { i: axis.i, j: axis.j, k: axis.k, w: 0.0 };
        }
        let cross = from_n.cross(to_n);
        let s = ((1.0 + dot) * 2.0).sqrt();
        let inv_s = 1.0 / s;
        Self { i: cross.i * inv_s, j: cross.j * inv_s, k: cross.k * inv_s, w: s * 0.5 }
    }

    /// Normalized linear interpolation, short-arc. If `self.dot(other) < 0`
    /// the second quat is flipped so the interpolation takes the shorter
    /// rotational path.
    pub fn nlerp(self, other: Self, t: f32) -> Self {
        let dot = self.dot(other);
        let s = if dot < 0.0 { -1.0 } else { 1.0 };
        let one_minus_t = 1.0 - t;
        Self {
            i: self.i * one_minus_t + s * other.i * t,
            j: self.j * one_minus_t + s * other.j * t,
            k: self.k * one_minus_t + s * other.k * t,
            w: self.w * one_minus_t + s * other.w * t,
        }
        .normalized()
    }

    /// Component quad `[i, j, k, w]`.
    pub fn to_array(self) -> [f32; 4] { [self.i, self.j, self.k, self.w] }

    /// A rotation of `yaw` radians about +Z (Halo's up axis).
    pub fn from_yaw(yaw: f32) -> Self {
        let half = yaw * 0.5;
        Self { i: 0.0, j: 0.0, k: half.sin(), w: half.cos() }
    }

    /// The rotation matrix as its three columns, each `[x, y, z]` — the
    /// inverse of [`Self::from_basis_columns`].
    pub fn to_basis_columns(self) -> [[f32; 3]; 3] {
        let (x, y, z, w) = (self.i, self.j, self.k, self.w);
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)],
            [2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)],
            [2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    }

    /// Rotate a point through the rotation matrix ([`Self::to_basis_columns`]).
    ///
    /// The same rotation as [`Self::rotate`], computed another way — and the
    /// two round differently, so code whose output must stay byte-for-byte
    /// keeps to the one it was written with. The importers use this one.
    pub fn rotate_point(self, p: RealPoint3d) -> RealPoint3d {
        let c = self.to_basis_columns();
        RealPoint3d {
            x: c[0][0] * p.x + c[1][0] * p.y + c[2][0] * p.z,
            y: c[0][1] * p.x + c[1][1] * p.y + c[2][1] * p.z,
            z: c[0][2] * p.x + c[1][2] * p.y + c[2][2] * p.z,
        }
    }

    /// Apply this rotation to a vector. Optimized two-cross-product form:
    /// `v' = v + 2 * cross(q.xyz, cross(q.xyz, v) + q.w * v)`.
    pub fn rotate(self, v: RealVector3d) -> RealVector3d {
        let qv = RealVector3d { i: self.i, j: self.j, k: self.k };
        let t = qv.cross(v) * 2.0;
        v + RealVector3d {
            i: self.w * t.i + qv.j * t.k - qv.k * t.j,
            j: self.w * t.j + qv.k * t.i - qv.i * t.k,
            k: self.w * t.k + qv.i * t.j - qv.j * t.i,
        }
    }
}

impl Mul for RealQuaternion {
    type Output = Self;

    /// Hamilton product `self * rhs`.
    fn mul(self, rhs: Self) -> Self {
        let (ax, ay, az, aw) = (self.i, self.j, self.k, self.w);
        let (bx, by, bz, bw) = (rhs.i, rhs.j, rhs.k, rhs.w);
        Self {
            i: aw * bx + ax * bw + ay * bz - az * by,
            j: aw * by - ax * bz + ay * bw + az * bx,
            k: aw * bz + ax * by - ay * bx + az * bw,
            w: aw * bw - ax * bx - ay * by - az * bz,
        }
    }
}

impl Mul<RealVector3d> for RealQuaternion {
    type Output = RealVector3d;
    /// Convenience for [`Self::rotate`].
    fn mul(self, v: RealVector3d) -> RealVector3d { self.rotate(v) }
}

impl Neg for RealQuaternion {
    type Output = Self;
    /// Negate every component. Represents the same rotation
    /// (quaternions double-cover SO(3)); used by JMS phmo where stored
    /// ragdoll quats need a sign flip vs source.
    fn neg(self) -> Self {
        Self { i: -self.i, j: -self.j, k: -self.k, w: -self.w }
    }
}

//================================================================================
// RealPlane3d
//================================================================================

impl RealPlane3d {
    /// Plane normal, as a vector.
    pub fn normal(self) -> RealVector3d {
        RealVector3d { i: self.i, j: self.j, k: self.k }
    }

    /// Signed distance from the origin to the plane along the normal.
    /// Equivalent to `self.d`.
    pub fn offset(self) -> f32 { self.d }

    /// Cramer's-rule intersection of three planes. Returns `None` if
    /// the planes don't meet at a single point (parallel planes,
    /// near-zero determinant).
    ///
    /// Honors the engine's `n·p = d` plane convention, the one
    /// `plane3d_distance_to_point` reads (`n·p − d`): the solver solves
    /// `n_i · p = d_i` for each plane.
    pub fn triple_intersection(a: Self, b: Self, c: Self) -> Option<RealPoint3d> {
        let n1 = a.normal();
        let n2 = b.normal();
        let n3 = c.normal();
        let det = n1.dot(n2.cross(n3));
        if det.abs() < 1e-9 {
            return None;
        }
        let p = (n2.cross(n3) * a.d + n3.cross(n1) * b.d + n1.cross(n2) * c.d)
            * (1.0 / det);
        Some(RealPoint3d { x: p.i, y: p.j, z: p.k })
    }
}

/// `[f64; 3]` vector arithmetic for the importers' exact-geometry passes
/// (convex hulls, collision BSP planes), which work in double precision.
pub mod v3 {
    pub type V3 = [f64; 3];

    pub fn sub(a: V3, b: V3) -> V3 {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }

    pub fn cross(a: V3, b: V3) -> V3 {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    }

    pub fn dot(a: V3, b: V3) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    pub fn norm(a: V3) -> f64 {
        dot(a, a).sqrt()
    }
}

//================================================================================
// [f32; 3] arrays
//================================================================================

// The ways to make a vector unit length are kept apart, each under a name
// that says what it does with a short vector: the games disagree there, in
// the comparison, the threshold, whether they divide or multiply by the
// reciprocal, and what comes back. The tests pin each one's bits.

pub fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn plus(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|axis| a[axis] + b[axis])
}

pub fn minus(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|axis| a[axis] - b[axis])
}

pub fn scaled(a: [f32; 3], by: f32) -> [f32; 3] {
    a.map(|axis| axis * by)
}

pub fn length(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Divided by its length, or as it is when it has none.
pub fn unit_or_unchanged(a: [f32; 3]) -> [f32; 3] {
    let length = length(a);
    if length > 0.0 {
        a.map(|axis| axis / length)
    } else {
        a
    }
}

/// As it is under a length of 1e-6, else divided by its length. Unlike
/// [`unit_or_unchanged`], a NaN length divides.
pub fn unit_unless_under_micro(a: [f32; 3]) -> [f32; 3] {
    let length = length(a);
    if length < 1e-6 {
        a
    } else {
        a.map(|axis| axis / length)
    }
}

/// Reach's normaliser (haloreach.dll `sub_18001FCFC`, Reach Sapien
/// `0x140093E80`; `ida_q_reach.md` §1): `len = sqrt((x² + y²) + z²)`; as it
/// is when `|len| < 1e-4`, else times `1 / len`. Unlike
/// [`unit_by_reciprocal`], a NaN length multiplies.
pub fn unit_unless_under_1e_4(a: [f32; 3]) -> [f32; 3] {
    let length = length(a);
    if length.abs() < 1e-4 {
        return a;
    }
    let inverse = 1.0 / length;
    a.map(|axis| axis * inverse)
}

/// Times the reciprocal of its length from 1e-4 on, or as it is below.
pub fn unit_by_reciprocal(a: [f32; 3]) -> [f32; 3] {
    let length = length(a);
    if length >= 0.0001 {
        scaled(a, 1.0 / length)
    } else {
        a
    }
}

/// Times the reciprocal of its length, or as it is when it has none: what
/// [`unit_or_unchanged`] does, with the game's multiply in place of its
/// divide, which can round differently.
pub fn unit_by_reciprocal_or_unchanged(a: [f32; 3]) -> [f32; 3] {
    let length = length(a);
    if length > 0.0 {
        scaled(a, 1.0 / length)
    } else {
        a
    }
}

/// Divided by its length from 1e-4 on, or none below.
pub fn checked_unit(a: [f32; 3]) -> Option<[f32; 3]> {
    let length = length(a);
    (length >= 0.0001).then(|| a.map(|axis| axis / length))
}

/// Divided by its length, or none when it has none.
pub fn nonzero_unit(a: [f32; 3]) -> Option<[f32; 3]> {
    let length = length(a);
    (length > 0.0).then(|| a.map(|axis| axis / length))
}

/// Divided by its length, or by 1e-6 when that is shorter.
pub fn clamped_unit(a: [f32; 3]) -> [f32; 3] {
    let length = length(a).max(1e-6);
    a.map(|axis| axis / length)
}

/// Divided by its length above 1e-4, or straight up below.
pub fn unit_or_up(a: [f32; 3]) -> [f32; 3] {
    let length = length(a);
    if length > 0.0001 {
        a.map(|axis| axis / length)
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// [`checked_unit`], or as it is (a NaN length too).
pub fn checked_unit_or_unchanged(a: [f32; 3]) -> [f32; 3] {
    checked_unit(a).unwrap_or(a)
}

/// As it is under a length of 1e-4, else divided by its length; a NaN
/// length divides. Halo CE's flares and Halo 2's lens flares.
pub fn unit_unless_tiny(a: [f32; 3]) -> [f32; 3] {
    let length = length(a);
    if length < 0.0001 {
        a
    } else {
        a.map(|axis| axis / length)
    }
}

/// `normalize3d`: times the reciprocal of its length, or as it is under a
/// length of 1e-4 (a NaN length multiplies), and the length. Halo CE's
/// decals; Reach's decorator bake (Sapien `0x140093E80`) keeps the vector.
pub fn normalize3d(a: [f32; 3]) -> ([f32; 3], f32) {
    let length = length(a);
    if length < 0.0001 {
        (a, length)
    } else {
        (scaled(a, 1.0 / length), length)
    }
}

/// Divided by its length, or `[1, 0]` under a length of 1e-4 (a NaN length
/// divides). Halo CE's screen fog.
pub fn unit2_or_x(a: [f32; 2]) -> [f32; 2] {
    let length = (a[0] * a[0] + a[1] * a[1]).sqrt();
    if length < 0.0001 {
        [1.0, 0.0]
    } else {
        [a[0] / length, a[1] / length]
    }
}

/// Times the reciprocal of its length above 1e-12, or as it is (a NaN
/// length too). The sound scenery's and light placement's directions.
pub fn unit_by_reciprocal_over_pico(a: [f32; 3]) -> [f32; 3] {
    let length = length(a);
    if length > 1e-12 {
        scaled(a, 1.0 / length)
    } else {
        a
    }
}

/// How far `a` is from `b`: the length of `a − b`.
pub fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    length(minus(a, b))
}

/// The square of how far `a` is from `b`.
pub fn distance_squared(a: [f32; 3], b: [f32; 3]) -> f32 {
    let between = minus(a, b);
    dot(between, between)
}

/// `a + b·k`.
pub fn plus_scaled(a: [f32; 3], b: [f32; 3], k: f32) -> [f32; 3] {
    std::array::from_fn(|axis| a[axis] + b[axis] * k)
}

/// `v` turned by the quaternion `q` (`[i, j, k, w]`): with `u` its vector
/// part and `t = 2(u × v)`, `v + w·t + u × t`, summed left to right. Halo 4's
/// decorator placements and Havok's shapes.
pub fn quaternion_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let u = [q[0], q[1], q[2]];
    let t = cross(u, v).map(|x| 2.0 * x);
    let c = cross(u, t);
    [v[0] + q[3] * t[0] + c[0], v[1] + q[3] * t[1] + c[1], v[2] + q[3] * t[2] + c[2]]
}

/// `perpendicular3d`: a vector square to `a`, from its two largest parts.
/// Halo 2's, ties included (halo2_tag_test `sub_41E220`, which its decal
/// and decorator model builders call), and Halo 3's, ties included (MCC
/// halo3.dll 0x18009F954; Ares `real_math.cpp` 318).
pub fn perpendicular(a: [f32; 3]) -> [f32; 3] {
    let [x, y, z] = a.map(f32::abs);
    if x > y || x > z {
        if y > z {
            [a[1], -a[0], 0.0]
        } else {
            [-a[2], 0.0, a[0]]
        }
    } else {
        [0.0, a[2], -a[1]]
    }
}

/// The least a length, cone or power is taken to be (`_real_epsilon`).
pub const SMALLEST: f32 = 1e-6;

/// Tool's postprocess takes bounds all under this as unset.
pub const UNSET: f32 = 0.0001;

/// `rotate_vector_about_axis`: `vector` turned about the unit `axis` by the
/// angle whose sine and cosine are given (Rodrigues), summed as
/// `v·cos + (axis × v)·sin + axis·(axis·v)(1 − cos)`. Halo 2 and Halo 3's
/// cloth, winds and leaves.
pub fn rotate_about(
    vector: [f32; 3],
    axis: [f32; 3],
    sine: f32,
    cosine: f32,
) -> [f32; 3] {
    let along = dot(axis, vector) * (1.0 - cosine);
    let across = cross(axis, vector);
    std::array::from_fn(|at| vector[at] * cosine + across[at] * sine + axis[at] * along)
}

/// [`rotate_about`] with the terms summed axis first, as Reach's antennas
/// have it (`sub_421A90`): `axis·(axis·v)(1 − cos) + v·cos + (axis × v)·sin`.
pub fn rotate_about_axis_first(
    vector: [f32; 3],
    axis: [f32; 3],
    sine: f32,
    cosine: f32,
) -> [f32; 3] {
    let along = dot(vector, axis) * (1.0 - cosine);
    let across = cross(axis, vector);
    std::array::from_fn(|i| axis[i] * along + vector[i] * cosine + across[i] * sine)
}

/// [`rotate_about`] with `1 − cos` applied last, after `axis·(axis·v)`, as
/// Halo CE's effects have it.
pub fn rotate_about_scaled_last(
    vector: [f32; 3],
    axis: [f32; 3],
    sine: f32,
    cosine: f32,
) -> [f32; 3] {
    let along = dot(axis, vector);
    let across = cross(axis, vector);
    std::array::from_fn(|at| {
        vector[at] * cosine + across[at] * sine + axis[at] * along * (1.0 - cosine)
    })
}

/// `vector` through `matrix4x3_rotation_from_axis_and_angle` (Ares
/// `math/matrix_math.cpp:140`): the turn about the unit `axis` built as a
/// matrix first, then applied. Halo CE's and Halo 3's decals.
pub fn rotate_about_by_matrix(
    vector: [f32; 3],
    axis: [f32; 3],
    sine: f32,
    cosine: f32,
) -> [f32; 3] {
    let (x, y, z) = (axis[0], axis[1], axis[2]);
    let c1 = 1.0 - cosine;
    let forward = [x * x + cosine * (1.0 - x * x), x * y * c1 + sine * z, z * x * c1 - sine * y];
    let left = [x * y * c1 - sine * z, y * y + cosine * (1.0 - y * y), y * z * c1 + sine * x];
    let up = [z * x * c1 + sine * y, y * z * c1 - sine * x, z * z + cosine * (1.0 - z * z)];
    [0, 1, 2].map(|k| vector[0] * forward[k] + vector[1] * left[k] + vector[2] * up[k])
}

/// The axes of no turn, as rows.
pub const IDENTITY3: [[f32; 3]; 3] =
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// `vector` in the basis `axes`: `axes[0]·x + axes[1]·y + axes[2]·z`, summed
/// left to right.
pub fn basis_apply(axes: &[[f32; 3]; 3], [x, y, z]: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|axis| axes[0][axis] * x + axes[1][axis] * y + axes[2][axis] * z)
}

/// Divided by its length when that is over `floor`, else none (NaN
/// included). With 1e-6: the AI debug draw's facings, and with
/// `.unwrap_or` straight up Campaign Evolved's Unreal vertex normals.
pub fn unit_above(a: [f32; 3], floor: f32) -> Option<[f32; 3]> {
    let length = length(a);
    (length > floor).then(|| a.map(|axis| axis / length))
}

/// Divided by its length when that is over `floor`, else as it is (NaN
/// included): [`unit_above`] keeping a short vector. Reach's screen-space
/// light frames (1e-6).
pub fn unit_above_or_unchanged(a: [f32; 3], floor: f32) -> [f32; 3] {
    unit_above(a, floor).unwrap_or(a)
}

/// Times the reciprocal of its length when that is over `floor`, else none
/// (NaN included): [`unit_above`] with a multiply in place of the divide,
/// which can round differently. The debug glyphs (1e-6) and the editor's
/// gizmo (1e-8).
pub fn unit_by_reciprocal_above(a: [f32; 3], floor: f32) -> Option<[f32; 3]> {
    let length = length(a);
    (length > floor).then(|| scaled(a, 1.0 / length))
}

/// Divided by its length, with no guard: a zero vector gives NaN. Halo 2's
/// water reflection frame and sky-flare rays.
pub fn unit_unchecked(a: [f32; 3]) -> [f32; 3] {
    let length = length(a);
    a.map(|axis| axis / length)
}

/// `a + (b − a)·t` on each axis: [`lerp`] for points. The player view
/// tests' blends across a planar quad.
pub fn lerp_points(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    std::array::from_fn(|axis| lerp(a[axis], b[axis], t))
}

/// Divided by its length, or by `floor` when that is shorter: [`clamped_unit`]
/// with another floor (a NaN length divides by `floor`). The viewport's
/// camera axes (`f32::MIN_POSITIVE`).
pub fn clamped_unit_at(a: [f32; 3], floor: f32) -> [f32; 3] {
    let length = length(a).max(floor);
    a.map(|axis| axis / length)
}

impl RealVector3d {
    /// Divided by its length above 1e-20, else zero: tool's tangent frames.
    /// Not [`RealVector3d::normalized`], whose floor is 1e-12: a tangent
    /// between the two is real (an H3EK digest found 21 render imports,
    /// `hev_door` and `pelican` among them, whose output changed when the
    /// floor rose and those vertices fell back to the arbitrary basis).
    pub fn unit_or_zero(self) -> Self {
        let l = self.length();
        if l > 1e-20 {
            RealVector3d { i: self.i / l, j: self.j / l, k: self.k / l }
        } else {
            RealVector3d::ZERO
        }
    }
}

//================================================================================
// Bounds, spheres and planes
//================================================================================


/// An axis-aligned box.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb {
    /// A box holding nothing: the identity of [`Aabb::union`].
    pub const EMPTY: Aabb = Aabb { min: [f32::INFINITY; 3], max: [f32::NEG_INFINITY; 3] };

    /// Whether the box holds no point.
    pub fn is_empty(&self) -> bool {
        (0..3).any(|i| self.min[i] > self.max[i])
    }

    /// The box around `points`; [`Aabb::EMPTY`] for none.
    pub fn from_points(points: impl IntoIterator<Item = [f32; 3]>) -> Aabb {
        points.into_iter().fold(Aabb::EMPTY, Aabb::with_point)
    }

    /// The box grown to hold `p`.
    pub fn with_point(self, p: [f32; 3]) -> Aabb {
        Aabb {
            min: std::array::from_fn(|i| self.min[i].min(p[i])),
            max: std::array::from_fn(|i| self.max[i].max(p[i])),
        }
    }

    /// The box around both.
    pub fn union(self, other: Aabb) -> Aabb {
        Aabb {
            min: std::array::from_fn(|i| self.min[i].min(other.min[i])),
            max: std::array::from_fn(|i| self.max[i].max(other.max[i])),
        }
    }

    pub fn center(&self) -> [f32; 3] {
        std::array::from_fn(|i| (self.min[i] + self.max[i]) * 0.5)
    }

    /// Half the diagonal: the radius of the sphere about the centre that
    /// holds the box.
    pub fn radius(&self) -> f32 {
        if self.is_empty() { 0.0 } else { length(minus(self.max, self.min)) * 0.5 }
    }

    /// The box around this box's eight corners placed by `m`.
    pub fn transformed(&self, m: &[f32; 12]) -> Aabb {
        if self.is_empty() {
            return *self;
        }
        Aabb::from_points((0..8).map(|corner| {
            let p = std::array::from_fn(|i| if corner & (1 << i) != 0 { self.max[i] } else { self.min[i] });
            transform_point(m, p)
        }))
    }

    /// The sphere about the centre that holds the box.
    pub fn sphere(&self) -> BoundingSphere {
        BoundingSphere { center: self.center(), radius: self.radius() }
    }
}

/// A bounding sphere.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BoundingSphere {
    pub center: [f32; 3],
    pub radius: f32,
}

impl BoundingSphere {
    /// The sphere placed by `m`: its centre moved, its radius grown by `m`'s
    /// longest axis.
    pub fn transformed(&self, m: &[f32; 12]) -> BoundingSphere {
        BoundingSphere { center: transform_point(m, self.center), radius: self.radius * max_axis_scale(m) }
    }
}

/// A plane as the engine stores it (`real_plane3d`): a unit normal and `d`,
/// a point's distance being `n·p − d`. Culling planes face out of the volume
/// they bound, so a positive distance is outside.
pub type Plane = [f32; 4];

/// `p`'s signed distance from `plane`.
pub fn plane_distance(plane: &Plane, p: [f32; 3]) -> f32 {
    plane[0] * p[0] + plane[1] * p[1] + plane[2] * p[2] - plane[3]
}

/// Where a sphere is against a convex volume of outward planes, as
/// `visibility_volume_test_sphere` answers (5-h3-visibility-sapien §A4):
/// outside if some plane's distance exceeds the radius, fully inside if
/// every distance is below minus the radius.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SphereTest {
    Outside,
    Partial,
    Inside,
}

/// [`SphereTest`] of `sphere` against the volume bounded by `planes`.
pub fn sphere_test(planes: &[Plane], sphere: &BoundingSphere) -> SphereTest {
    let mut inside = true;
    for plane in planes {
        let d = plane_distance(plane, sphere.center);
        if d > sphere.radius {
            return SphereTest::Outside;
        }
        if d >= -sphere.radius {
            inside = false;
        }
    }
    if inside { SphereTest::Inside } else { SphereTest::Partial }
}


/// The games' `x >= 0 ? fminf(1, x) : 0`: `x` held to `[0, 1]`, NaN to 0
/// (halo3.dll `sub_1801713CC`'s input; Halo 2's function evaluators).
pub fn saturate(x: f32) -> f32 {
    if x >= 0.0 { x.min(1.0) } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::*;

    fn approx_eq(a: f32, b: f32) -> bool { (a - b).abs() < 1e-5 }
    fn vec3_approx_eq(a: RealVector3d, b: RealVector3d) -> bool {
        approx_eq(a.i, b.i) && approx_eq(a.j, b.j) && approx_eq(a.k, b.k)
    }
    fn quat_approx_eq(a: RealQuaternion, b: RealQuaternion) -> bool {
        approx_eq(a.i, b.i) && approx_eq(a.j, b.j) && approx_eq(a.k, b.k) && approx_eq(a.w, b.w)
    }


    // --- vectors --------------------------------------------------------

    #[test]
    fn vec3_add_sub_scale_neg() {
        let a = RealVector3d { i: 1.0, j: 2.0, k: 3.0 };
        let b = RealVector3d { i: 4.0, j: 5.0, k: 6.0 };
        assert_eq!(a + b, RealVector3d { i: 5.0, j: 7.0, k: 9.0 });
        assert_eq!(b - a, RealVector3d { i: 3.0, j: 3.0, k: 3.0 });
        assert_eq!(a * 2.0, RealVector3d { i: 2.0, j: 4.0, k: 6.0 });
        assert_eq!(-a, RealVector3d { i: -1.0, j: -2.0, k: -3.0 });
    }

    #[test]
    fn vec3_dot_cross_length() {
        let x = RealVector3d { i: 1.0, j: 0.0, k: 0.0 };
        let y = RealVector3d { i: 0.0, j: 1.0, k: 0.0 };
        assert_eq!(x.dot(y), 0.0);
        assert_eq!(x.cross(y), RealVector3d { i: 0.0, j: 0.0, k: 1.0 });
        let v = RealVector3d { i: 3.0, j: 4.0, k: 0.0 };
        assert_eq!(v.length_squared(), 25.0);
        assert_eq!(v.length(), 5.0);
        assert!(vec3_approx_eq(v.normalized(), RealVector3d { i: 0.6, j: 0.8, k: 0.0 }));
    }

    #[test]
    fn vec3_normalize_zero_returns_zero() {
        assert_eq!(RealVector3d::ZERO.normalized(), RealVector3d::ZERO);
    }

    // --- points ---------------------------------------------------------

    #[test]
    fn point_plus_vector_equals_point() {
        let p = RealPoint3d { x: 1.0, y: 2.0, z: 3.0 };
        let v = RealVector3d { i: 10.0, j: 20.0, k: 30.0 };
        assert_eq!(p + v, RealPoint3d { x: 11.0, y: 22.0, z: 33.0 });
        assert_eq!(p - v, RealPoint3d { x: -9.0, y: -18.0, z: -27.0 });
    }

    #[test]
    fn point_minus_point_equals_vector() {
        let a = RealPoint3d { x: 5.0, y: 5.0, z: 5.0 };
        let b = RealPoint3d { x: 1.0, y: 2.0, z: 3.0 };
        assert_eq!(a - b, RealVector3d { i: 4.0, j: 3.0, k: 2.0 });
    }

    #[test]
    fn point_distance() {
        let a = RealPoint3d { x: 0.0, y: 0.0, z: 0.0 };
        let b = RealPoint3d { x: 3.0, y: 4.0, z: 0.0 };
        assert_eq!(a.distance_to(b), 5.0);
        assert_eq!(a.distance_squared_to(b), 25.0);
    }

    #[test]
    fn point_scaled() {
        let p = RealPoint3d { x: 1.0, y: 2.0, z: 3.0 };
        assert_eq!(p.scaled(100.0), RealPoint3d { x: 100.0, y: 200.0, z: 300.0 });
        assert_eq!(p * 100.0, RealPoint3d { x: 100.0, y: 200.0, z: 300.0 });
    }

    // --- quaternions ----------------------------------------------------

    #[test]
    fn quat_identity_is_unit_w() {
        assert_eq!(
            RealQuaternion::IDENTITY,
            RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: 1.0 }
        );
    }

    #[test]
    fn quat_default_is_zero_not_identity() {
        // Documented quirk — Default is the derived (0,0,0,0).
        assert_eq!(
            RealQuaternion::default(),
            RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: 0.0 }
        );
    }

    #[test]
    fn quat_mul_identity_is_self() {
        let q = RealQuaternion { i: 0.1, j: 0.2, k: 0.3, w: 0.927 };
        assert!(quat_approx_eq(q * RealQuaternion::IDENTITY, q));
        assert!(quat_approx_eq(RealQuaternion::IDENTITY * q, q));
    }

    #[test]
    fn quat_normalize_unit_is_unchanged() {
        let q = RealQuaternion { i: 1.0, j: 0.0, k: 0.0, w: 0.0 };
        assert!(quat_approx_eq(q.normalized(), q));
    }

    #[test]
    fn quat_normalize_zero_returns_zero() {
        let q = RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: 0.0 };
        assert_eq!(q.normalized(), q);
    }

    #[test]
    fn quat_conjugate_negates_imaginary() {
        let q = RealQuaternion { i: 1.0, j: 2.0, k: 3.0, w: 4.0 };
        assert_eq!(
            q.conjugate(),
            RealQuaternion { i: -1.0, j: -2.0, k: -3.0, w: 4.0 }
        );
    }

    #[test]
    fn quat_neg_negates_all() {
        let q = RealQuaternion { i: 1.0, j: 2.0, k: 3.0, w: 4.0 };
        assert_eq!(
            -q,
            RealQuaternion { i: -1.0, j: -2.0, k: -3.0, w: -4.0 }
        );
    }

    #[test]
    fn quat_rotate_x_axis_around_z_90deg() {
        // 90° around Z — i=0, j=0, k=sin(45°), w=cos(45°)
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let q = RealQuaternion { i: 0.0, j: 0.0, k: s, w: s };
        let x = RealVector3d { i: 1.0, j: 0.0, k: 0.0 };
        let rotated = q.rotate(x);
        assert!(vec3_approx_eq(rotated, RealVector3d { i: 0.0, j: 1.0, k: 0.0 }));
        // `q * x` is the same as `q.rotate(x)`.
        assert!(vec3_approx_eq(q * x, rotated));
    }

    #[test]
    fn quat_from_basis_columns_identity() {
        let c0 = RealVector3d { i: 1.0, j: 0.0, k: 0.0 };
        let c1 = RealVector3d { i: 0.0, j: 1.0, k: 0.0 };
        let c2 = RealVector3d { i: 0.0, j: 0.0, k: 1.0 };
        assert!(quat_approx_eq(
            RealQuaternion::from_basis_columns(c0, c1, c2),
            RealQuaternion::IDENTITY,
        ));
    }

    #[test]
    fn quat_shortest_arc_parallel_returns_identity() {
        let v = RealVector3d { i: 1.0, j: 0.0, k: 0.0 };
        assert_eq!(RealQuaternion::shortest_arc(v, v), RealQuaternion::IDENTITY);
    }

    #[test]
    fn quat_shortest_arc_antiparallel_is_180deg() {
        let from = RealVector3d { i: 1.0, j: 0.0, k: 0.0 };
        let to = RealVector3d { i: -1.0, j: 0.0, k: 0.0 };
        let q = RealQuaternion::shortest_arc(from, to);
        // 180° rotation should map `from` onto `to`.
        assert!(vec3_approx_eq(q.rotate(from), to));
    }

    #[test]
    fn quat_nlerp_picks_shorter_arc() {
        // A quarter turn about Z, stored negated so the two quats' dot is
        // negative. Halfway along the short arc is an eighth of a turn;
        // without the flip the blend heads the long way round instead.
        let a = RealQuaternion::IDENTITY;
        let q = RealQuaternion::from_yaw(std::f32::consts::FRAC_PI_2);
        let b = RealQuaternion { i: -q.i, j: -q.j, k: -q.k, w: -q.w };
        let mid = a.nlerp(b, 0.5);
        let want = RealQuaternion::from_yaw(std::f32::consts::FRAC_PI_4);
        assert!(approx_eq(mid.dot(want).abs(), 1.0), "{mid:?} is not {want:?}");
    }

    // --- planes ---------------------------------------------------------

    #[test]
    fn plane_triple_intersection_axis_planes() {
        // Honors `n·p = d`: with `d = 2` the plane is `x = 2`.
        // x=2, y=3, z=4 should intersect at (2, 3, 4).
        let xp = RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: 2.0 };
        let yp = RealPlane3d { i: 0.0, j: 1.0, k: 0.0, d: 3.0 };
        let zp = RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d: 4.0 };
        let p = RealPlane3d::triple_intersection(xp, yp, zp).unwrap();
        assert!(approx_eq(p.x, 2.0));
        assert!(approx_eq(p.y, 3.0));
        assert!(approx_eq(p.z, 4.0));
    }

    #[test]
    fn plane_triple_intersection_parallel_returns_none() {
        let p1 = RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: 0.0 };
        let p2 = RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: 1.0 };
        let p3 = RealPlane3d { i: 0.0, j: 1.0, k: 0.0, d: 0.0 };
        assert_eq!(RealPlane3d::triple_intersection(p1, p2, p3), None);
    }

    // --- arrays ---------------------------------------------------------


    fn bits(a: [f32; 3]) -> [u32; 3] {
        a.map(f32::to_bits)
    }

    fn bits_of(a: Option<[f32; 3]>) -> Option<[u32; 3]> {
        a.map(bits)
    }

    const ZERO: [f32; 3] = [0.0; 3];
    const TINY: [f32; 3] = [1e-7, 0.0, 0.0];
    const NAN: [f32; 3] = [f32::NAN, 0.0, 0.0];
    /// Between 1e-6 and 1e-4: some rules divide it, some leave it.
    const SHORT: [f32; 3] = [1e-5, 0.0, 0.0];
    const LONG: [f32; 3] = [3.0, 4.0, 12.0];

    /// Halo 2's `perpendicular3d` (`sub_41E220`): up gives +y, which the
    /// decorators' decal and aligned-model frames start from.
    #[test]
    fn rotations_that_look_alike_disagree() {
        // A quarter turn about a unit axis lands square to it either way.
        let axis = [0.0, 0.0, 1.0];
        for rotate in [rotate_about, rotate_about_axis_first, rotate_about_scaled_last] {
            let turned = rotate([1.0, 0.0, 0.0], axis, 1.0, 0.0);
            assert!((turned[1] - 1.0).abs() < 1e-6 && turned[0].abs() < 1e-6);
        }
        // The three orders round differently somewhere, which is why they are kept.
        let mut seed = 1u32;
        let mut draw = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); // the games' LCG step
            (seed >> 8) as f32 / 16_777_216.0 * 2.0 - 1.0
        };
        let (mut first, mut last) = (false, false);
        for _ in 0..4096 {
            let vector = [draw(), draw(), draw()];
            let axis = unit_or_unchanged([draw(), draw(), draw()]);
            let (sine, cosine) = (draw() * 3.0).sin_cos();
            let plain = bits(rotate_about(vector, axis, sine, cosine));
            first |= plain != bits(rotate_about_axis_first(vector, axis, sine, cosine));
            last |= plain != bits(rotate_about_scaled_last(vector, axis, sine, cosine));
        }
        assert!(first && last, "axis first {first}, scaled last {last}");
    }

    #[test]
    fn perpendicular_follows_halo_2s_branches() {
        assert_eq!(perpendicular([0.0, 0.0, 1.0]), [0.0, 1.0, -0.0]);
        assert_eq!(perpendicular([1.0, 0.0, 0.0]), [-0.0, 0.0, 1.0]);
        assert_eq!(perpendicular([2.0, 3.0, 1.0]), [3.0, -2.0, 0.0]);
    }

    #[test]
    fn each_unit_rule_keeps_its_bits_at_the_edges() {
        let divided = LONG.map(|axis| axis / 13.0);
        assert_eq!(bits(unit_or_unchanged(ZERO)), bits(ZERO));
        assert_eq!(bits(unit_or_unchanged(TINY)), bits([1.0, 0.0, 0.0]));
        assert_eq!(
            bits(unit_or_unchanged(NAN)),
            bits(NAN),
            "a NaN length leaves it as it is"
        );
        assert_eq!(bits(unit_or_unchanged(LONG)), bits(divided));

        assert_eq!(bits(unit_unless_under_micro(TINY)), bits(TINY));
        assert!(
            unit_unless_under_micro(NAN)[1].is_nan(),
            "a NaN length divides, NaN everywhere"
        );
        assert_eq!(bits(unit_unless_under_micro(SHORT)), bits([1.0, 0.0, 0.0]));

        assert_eq!(bits(unit_by_reciprocal(SHORT)), bits(SHORT));
        assert_eq!(
            bits(unit_by_reciprocal(LONG)),
            bits(scaled(LONG, 1.0 / 13.0))
        );

        assert_eq!(checked_unit(SHORT), None);
        assert_eq!(bits_of(checked_unit(LONG)), Some(bits(divided)));
        assert_eq!(checked_unit(NAN), None);

        assert_eq!(nonzero_unit(ZERO), None);
        assert_eq!(bits_of(nonzero_unit(TINY)), Some(bits([1.0, 0.0, 0.0])));

        assert_eq!(bits(clamped_unit(ZERO)), bits(ZERO));
        assert_eq!(bits(clamped_unit(TINY)), bits([1e-7 / 1e-6, 0.0, 0.0]));
        // NaN max 1e-6 is 1e-6: the NaN axis stays NaN and the rest divide.
        let clamped = clamped_unit(NAN);
        assert!(clamped[0].is_nan());
        assert_eq!([clamped[1].to_bits(), clamped[2].to_bits()], [0, 0]);

        assert_eq!(bits(unit_or_up(SHORT)), bits([0.0, 0.0, 1.0]));
        assert_eq!(bits(unit_or_up(LONG)), bits(divided));
    }

    /// Rules that look alike give different bits, which is why they are kept.
    #[test]
    fn rules_that_look_alike_disagree() {
        assert_ne!(
            bits(unit_or_unchanged(SHORT)),
            bits(unit_by_reciprocal(SHORT))
        );
        assert_ne!(
            bits(unit_or_unchanged(TINY)),
            bits(unit_unless_under_micro(TINY))
        );
        assert_ne!(bits(clamped_unit(TINY)), bits(unit_or_unchanged(TINY)));
        assert_ne!(bits(unit_or_up(SHORT)), bits(unit_or_unchanged(SHORT)));
        // Dividing and multiplying by the reciprocal part in the last bit.
        let skew = [0.1, 0.7, 0.3];
        assert_ne!(
            bits(unit_or_unchanged(skew)),
            bits(unit_by_reciprocal(skew))
        );
    }

    #[test]
    fn a_square_vector_comes_from_the_two_largest_parts() {
        assert_eq!(perpendicular([0.0, 0.0, -1.0]), [0.0, -1.0, -0.0]);
        assert_eq!(perpendicular([1.0, 0.0, 0.0]), [-0.0, 0.0, 1.0]);
        assert_eq!(perpendicular([0.6, 0.8, 0.0]), [0.8, -0.6, 0.0]);
        for a in [[0.3, -0.5, 0.8], [-0.9, 0.1, 0.2], [0.0, 1.0, 0.0]] {
            let b = perpendicular(a);
            assert!(dot(a, b).abs() < 1e-6);
            assert!(dot(b, b) > 0.0);
        }
    }
}
