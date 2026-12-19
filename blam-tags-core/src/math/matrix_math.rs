//! Matrix maths (Ares `math/matrix_math`): the 4×4 [`Matrix4`], plain row
//! matrices, the 12-float frames instances and objects are placed by, and
//! euler angles to and from a basis.

use std::ops::Mul;

use super::real_math::{cross, dot, length};
use super::{RealEulerAngles3d, RealPoint2d, RealPoint3d, RealQuaternion, RealVector2d, RealVector3d};

//================================================================================
// RealAffine2d
//================================================================================

/// A 2D affine transform, by where it takes the unit square: its corner
/// `(0, 0)` to `position`, its edge across along `across` and its edge down
/// along `down`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RealAffine2d {
    pub across: RealVector2d,
    pub down: RealVector2d,
    pub position: RealPoint2d,
}

impl RealAffine2d {
    /// Where `point` lands.
    pub fn apply(&self, point: RealPoint2d) -> RealPoint2d {
        RealPoint2d {
            x: self.across.i * point.x + self.down.i * point.y + self.position.x,
            y: self.across.j * point.x + self.down.j * point.y + self.position.y,
        }
    }

    /// Its two rows, `(across, down, position)` along x then y, as a shader's
    /// constants hold it.
    pub fn rows(&self) -> [[f32; 3]; 2] {
        [[self.across.i, self.down.i, self.position.x], [self.across.j, self.down.j, self.position.y]]
    }

    /// The area it takes the unit square to, negative where it turns it over.
    pub fn determinant(&self) -> f32 { self.across.i * self.down.j - self.down.i * self.across.j }

    /// The point that lands on `point`, unless it flattens the plane (its
    /// determinant within `least` of nothing).
    pub fn invert(&self, point: RealPoint2d, least: f32) -> Option<RealPoint2d> {
        let determinant = self.determinant();
        if determinant.abs() < least {
            return None;
        }
        let from = point - self.position;
        Some(RealPoint2d {
            x: (self.down.j * from.i - self.down.i * from.j) / determinant,
            y: (self.across.i * from.j - self.across.j * from.i) / determinant,
        })
    }

    /// Turned over in place across (`flip[0]`) and down: the unit square's
    /// point (u, v) lands where (1 - u, v) did.
    pub fn flipped(mut self, flip: [bool; 2]) -> Self {
        for (edge, flipped) in [&mut self.across, &mut self.down].into_iter().zip(flip) {
            if flipped {
                self.position = self.position + *edge;
                *edge = -*edge;
            }
        }
        self
    }

    /// Where the unit square's corners land: top left, top right, bottom
    /// right and bottom left.
    pub fn corners(&self) -> [RealPoint2d; 4] {
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]].map(|corner| self.apply(corner.into()))
    }
}

//================================================================================
// Matrix4 — affine 4×4 transform (column-vector convention, `M * v`)
//================================================================================

/// A 4×4 transform matrix, row-major (`m[row][col]`), applied to column
/// vectors (`M * v`) — the same convention as Blender's `mathutils.Matrix`
/// (so `A * B` then decompose matches Foundry's `A @ B`). Used for the
/// object-space pose-overlay corrections, which need full forward-kinematic
/// matrices (translation + rotation + uniform scale) per bone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Matrix4 {
    pub m: [[f32; 4]; 4],
}

impl Default for Matrix4 {
    fn default() -> Self { Self::IDENTITY }
}

impl Matrix4 {
    pub const IDENTITY: Self = Self {
        m: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };

    /// The translation column (`m[*][3]`).
    pub fn translation(&self) -> [f32; 3] {
        [self.m[0][3], self.m[1][3], self.m[2][3]]
    }

    /// Build `T * R * S` from a translation, rotation quaternion and a
    /// **uniform** scale — Blender's `Matrix.LocRotScale(loc, rot,
    /// Vector.Fill(3, scale))`.
    pub fn from_loc_rot_scale(t: RealPoint3d, q: RealQuaternion, s: f32) -> Self {
        // The rotation's columns, `c[col][row]`.
        let c = q.normalized().to_basis_columns();
        Self {
            m: [
                [c[0][0] * s, c[1][0] * s, c[2][0] * s, t.x],
                [c[0][1] * s, c[1][1] * s, c[2][1] * s, t.y],
                [c[0][2] * s, c[1][2] * s, c[2][2] * s, t.z],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Transform a point (`M · [p, 1]`).
    pub fn transform_point(&self, p: [f32; 3]) -> [f32; 3] {
        let m = &self.m;
        [
            m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
            m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
            m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
        ]
    }

    /// Transform a direction by the upper-left 3×3 (`M · [d, 0]`): no
    /// translation, and any scale is kept, so a caller that wants a unit
    /// vector renormalizes.
    pub fn transform_dir(&self, d: [f32; 3]) -> [f32; 3] {
        let m = &self.m;
        [
            m[0][0] * d[0] + m[0][1] * d[1] + m[0][2] * d[2],
            m[1][0] * d[0] + m[1][1] * d[1] + m[1][2] * d[2],
            m[2][0] * d[0] + m[2][1] * d[1] + m[2][2] * d[2],
        ]
    }

    /// Affine inverse. Assumes the bottom row is `[0,0,0,1]` (always true
    /// for products of `from_loc_rot_scale` matrices). Inverts the upper
    /// 3×3 via its adjugate and back-transforms the translation.
    pub fn inverse(&self) -> Self {
        let a = &self.m;
        let (a00, a01, a02) = (a[0][0], a[0][1], a[0][2]);
        let (a10, a11, a12) = (a[1][0], a[1][1], a[1][2]);
        let (a20, a21, a22) = (a[2][0], a[2][1], a[2][2]);
        let det = a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20)
            + a02 * (a10 * a21 - a11 * a20);
        if det.abs() < 1e-20 {
            return Self::IDENTITY;
        }
        let inv = 1.0 / det;
        // Inverse of the 3×3 (transpose of cofactor matrix × 1/det).
        let i00 = (a11 * a22 - a12 * a21) * inv;
        let i01 = (a02 * a21 - a01 * a22) * inv;
        let i02 = (a01 * a12 - a02 * a11) * inv;
        let i10 = (a12 * a20 - a10 * a22) * inv;
        let i11 = (a00 * a22 - a02 * a20) * inv;
        let i12 = (a02 * a10 - a00 * a12) * inv;
        let i20 = (a10 * a21 - a11 * a20) * inv;
        let i21 = (a01 * a20 - a00 * a21) * inv;
        let i22 = (a00 * a11 - a01 * a10) * inv;
        let (tx, ty, tz) = (a[0][3], a[1][3], a[2][3]);
        // -inv3x3 * t
        let nx = -(i00 * tx + i01 * ty + i02 * tz);
        let ny = -(i10 * tx + i11 * ty + i12 * tz);
        let nz = -(i20 * tx + i21 * ty + i22 * tz);
        Self {
            m: [
                [i00, i01, i02, nx],
                [i10, i11, i12, ny],
                [i20, i21, i22, nz],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Decompose into `(translation, rotation, uniform_scale)`. The
    /// uniform scale is the mean of the three column lengths (mirrors
    /// Foundry's `(scale.x + scale.y + scale.z) / 3`).
    pub fn decompose(&self) -> (RealPoint3d, RealQuaternion, f32) {
        let a = &self.m;
        let t = RealPoint3d { x: a[0][3], y: a[1][3], z: a[2][3] };
        // Column lengths = per-axis scale.
        let sx = (a[0][0] * a[0][0] + a[1][0] * a[1][0] + a[2][0] * a[2][0]).sqrt();
        let sy = (a[0][1] * a[0][1] + a[1][1] * a[1][1] + a[2][1] * a[2][1]).sqrt();
        let sz = (a[0][2] * a[0][2] + a[1][2] * a[1][2] + a[2][2] * a[2][2]).sqrt();
        let scale = (sx + sy + sz) / 3.0;
        // Normalized rotation matrix columns.
        let (ix, iy, iz) = (safe_div(sx), safe_div(sy), safe_div(sz));
        let r00 = a[0][0] * ix; let r01 = a[0][1] * iy; let r02 = a[0][2] * iz;
        let r10 = a[1][0] * ix; let r11 = a[1][1] * iy; let r12 = a[1][2] * iz;
        let r20 = a[2][0] * ix; let r21 = a[2][1] * iy; let r22 = a[2][2] * iz;
        let column = |i, j, k| RealVector3d { i, j, k };
        let q = RealQuaternion::from_basis_columns(
            column(r00, r10, r20),
            column(r01, r11, r21),
            column(r02, r12, r22),
        )
        .normalized();
        (t, q, scale)
    }
}

fn safe_div(s: f32) -> f32 {
    if s.abs() < 1e-12 { 0.0 } else { 1.0 / s }
}

impl Mul for Matrix4 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let mut out = [[0.0f32; 4]; 4];
        for (r, out_row) in out.iter_mut().enumerate() {
            for (c, out_cell) in out_row.iter_mut().enumerate() {
                *out_cell = self.m[r][0] * rhs.m[0][c]
                    + self.m[r][1] * rhs.m[1][c]
                    + self.m[r][2] * rhs.m[2][c]
                    + self.m[r][3] * rhs.m[3][c];
            }
        }
        Self { m: out }
    }
}

//================================================================================
// Matrix4 as axes and a place, plain rows
//================================================================================

pub fn axis_of(matrix: &Matrix4, axis: usize) -> [f32; 3] {
    std::array::from_fn(|row| matrix.m[row][axis])
}

pub fn place_of(matrix: &Matrix4) -> [f32; 3] {
    axis_of(matrix, 3)
}

pub fn matrix_of(axes: [[f32; 3]; 3], position: [f32; 3]) -> Matrix4 {
    let mut matrix = Matrix4::IDENTITY;
    for row in 0..3 {
        for axis in 0..3 {
            matrix.m[row][axis] = axes[axis][row];
        }
        matrix.m[row][3] = position[row];
    }
    matrix
}

pub fn rigid_inverse(matrix: &Matrix4) -> Matrix4 {
    let axes = [axis_of(matrix, 0), axis_of(matrix, 1), axis_of(matrix, 2)];
    let place = place_of(matrix);
    let mut inverse = Matrix4::IDENTITY;
    for row in 0..3 {
        inverse.m[row][0] = axes[row][0];
        inverse.m[row][1] = axes[row][1];
        inverse.m[row][2] = axes[row][2];
        inverse.m[row][3] = -dot(axes[row], place);
    }
    inverse
}

/// A row-major `N`×`N` matrix of plain rows, as the screen effects and
/// lights build them (the [`Matrix4`] type is the model's own).
pub type Rows<const N: usize> = [[f32; N]; N];

/// `a` times `b`, row by column.
pub fn rows_product<const N: usize>(a: Rows<N>, b: Rows<N>) -> Rows<N> {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| (0..N).map(|at| a[row][at] * b[at][column]).sum())
    })
}

/// A scale along each of x, y and z.
pub fn rows4_scaling([x, y, z]: [f32; 3]) -> Rows<4> {
    [
        [x, 0.0, 0.0, 0.0],
        [0.0, y, 0.0, 0.0],
        [0.0, 0.0, z, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// The inverse by Gauss-Jordan with partial pivoting; none for a singular
/// matrix (a pivot under 1e-12).
pub fn rows4_inverse(matrix: &Rows<4>) -> Option<Rows<4>> {
    let mut left = *matrix;
    let mut right: Rows<4> =
        std::array::from_fn(|row| std::array::from_fn(|column| f32::from(u8::from(row == column))));
    for column in 0..4 {
        let pivot =
            (column..4).max_by(|a, b| left[*a][column].abs().total_cmp(&left[*b][column].abs()))?;
        if left[pivot][column].abs() < 1e-12 {
            return None;
        }
        left.swap(column, pivot);
        right.swap(column, pivot);
        let scale = 1.0 / left[column][column];
        for at in 0..4 {
            left[column][at] *= scale;
            right[column][at] *= scale;
        }
        for row in (0..4).filter(|row| *row != column) {
            let factor = left[row][column];
            for at in 0..4 {
                left[row][at] -= factor * left[column][at];
                right[row][at] -= factor * right[column][at];
            }
        }
    }
    Some(right)
}

/// `point` through the first three of `rows`, a node's skinning rows (each
/// row an axis's x, y and z, then its offset), summed left to right.
///
/// # Panics
///
/// When `rows` holds fewer than three.
pub fn rows_transform_point(rows: &[[f32; 4]], point: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|axis| {
        let row = rows[axis];
        row[0] * point[0] + row[1] * point[1] + row[2] * point[2] + row[3]
    })
}

/// `vector` turned by the first three columns of `rows`, without their
/// translation: [`rows_transform_point`] for a direction.
pub fn rotate_by_rows(rows: &[[f32; 4]], vector: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|axis| {
        let row = rows[axis];
        row[0] * vector[0] + row[1] * vector[1] + row[2] * vector[2]
    })
}

//================================================================================
// [f32; 12] frames
//================================================================================

// A frame is 12 floats, column major: the x, y and z axes, then the
// translation, three floats each. A point `p` lands at
// `x·p.x + y·p.y + z·p.z + t`.

/// The identity transform.
pub const IDENTITY_TRANSFORM: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];

/// A transform that only moves.
pub fn translation(t: [f32; 3]) -> [f32; 12] {
    scale_translation(1.0, t)
}

/// A transform that scales uniformly by `s`, then moves to `t`.
pub fn scale_translation(s: f32, t: [f32; 3]) -> [f32; 12] {
    [s, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, s, t[0], t[1], t[2]]
}

/// `p` placed by `m`.
pub fn transform_point(m: &[f32; 12], p: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| m[i] * p[0] + m[3 + i] * p[1] + m[6 + i] * p[2] + m[9 + i])
}

/// The direction `v` turned (and scaled) by `m`, without its translation.
pub fn transform_vector(m: &[f32; 12], v: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| m[i] * v[0] + m[3 + i] * v[1] + m[6 + i] * v[2])
}

/// The longest of `m`'s axes: how much it grows a radius.
pub fn max_axis_scale(m: &[f32; 12]) -> f32 {
    (0..3).map(|axis| length([m[axis * 3], m[axis * 3 + 1], m[axis * 3 + 2]])).fold(0.0, f32::max)
}

/// `a ∘ b`: `b` first, then `a`.
pub fn compose(a: &[f32; 12], b: &[f32; 12]) -> [f32; 12] {
    let turn = |v: [f32; 3]| -> [f32; 3] { std::array::from_fn(|r| a[r] * v[0] + a[3 + r] * v[1] + a[6 + r] * v[2]) };
    let column = |c: usize| [b[c * 3], b[c * 3 + 1], b[c * 3 + 2]];
    let (x, y, z, t) = (turn(column(0)), turn(column(1)), turn(column(2)), turn(column(3)));
    [x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2], t[0] + a[9], t[1] + a[10], t[2] + a[11]]
}

/// The inverse of an affine `m`, or the identity where it is singular.
pub fn affine_inverse(m: &[f32; 12]) -> [f32; 12] {
    let (a, b, c) = ([m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]);
    let det = dot(a, cross(b, c));
    if det.abs() < 1e-20 {
        return IDENTITY_TRANSFORM;
    }
    // The rows of the inverse of the matrix whose columns are a, b, c.
    let rows = [cross(b, c), cross(c, a), cross(a, b)].map(|r| r.map(|x| x / det));
    let t = [m[9], m[10], m[11]];
    std::array::from_fn(|i| if i < 9 { rows[i % 3][i / 3] } else { -dot(rows[i - 9], t) })
}

/// A frame from axes (each scaled by `scale`) and an origin.
pub fn frame(axes: [[f32; 3]; 3], origin: [f32; 3], scale: f32) -> [f32; 12] {
    let [x, y, z] = axes.map(|a| a.map(|v| v * scale));
    [x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2], origin[0], origin[1], origin[2]]
}

/// Forward, left and up from yaw, pitch and roll (H3 G `0x1800A1540`).
pub fn euler_basis(rotation: RealEulerAngles3d) -> [[f32; 3]; 3] {
    let (sy, cy) = rotation.yaw.sin_cos();
    let (sp, cp) = rotation.pitch.sin_cos();
    let (sr, cr) = rotation.roll.sin_cos();
    [
        [cy * cp, sy * cr - sp * sr * cy, sp * cr * cy + sy * sr],
        [-sy * cp, sp * sr * sy + cy * cr, cy * sr - sp * cr * sy],
        [-sp, -cp * sr, cp * cr],
    ]
}

/// A quaternion's forward, left and up, normalized by its squared length as
/// the engine's `matrix3x3_rotation_from_quaternion` does (Ares
/// `math/matrix_math.cpp:328`, `0x1802C64C0`).
pub fn quaternion_basis(q: RealQuaternion) -> [[f32; 3]; 3] {
    let n = q.i * q.i + q.j * q.j + q.k * q.k + q.w * q.w;
    let s = if n > 0.0001 { 2.0 / n } else { 0.0 };
    let (xs, ys, zs) = (q.i * s, q.j * s, q.k * s);
    let (wx, wy, wz) = (q.w * xs, q.w * ys, q.w * zs);
    let (xx, xy, xz) = (q.i * xs, q.i * ys, q.i * zs);
    let (yy, yz, zz) = (q.j * ys, q.j * zs, q.k * zs);
    [[1.0 - (yy + zz), xy + wz, xz - wy], [xy - wz, 1.0 - (xx + zz), yz + wx], [xz + wy, yz - wx, 1.0 - (xx + yy)]]
}

/// A quaternion's yaw, pitch and roll: Halo 4's `quaternion_to_euler_angles`
/// (M `0x1400B03B0`, X `0x829FF280` → `_internal` `0x82CB34C8`, ε = 0.0001);
/// at the poles roll is 0 and yaw `2·sign·atan2(x, w)`.
pub fn quaternion_to_euler_angles(q: RealQuaternion) -> RealEulerAngles3d {
    let (x, y, z, w) = (q.i, q.j, q.k, q.w);
    let zz = z * z;
    let xx = x * x;
    let s = z * x - y * w;
    let ww = w * w;
    let yy = y * y;
    let mut twice = s + s;
    let xy2 = yy + xx;
    let norm = (xy2 + zz) + ww;
    if twice - -1.0 < 0.0 {
        twice = -1.0;
    }
    if twice - 1.0 >= 0.0 {
        twice = 1.0;
    }
    let mut ratio = twice / norm;
    if ratio - -1.0 < 0.0 {
        ratio = -1.0;
    }
    if ratio - 1.0 >= 0.0 {
        ratio = 1.0;
    }
    let mut pitch = ratio.asin();
    let (yaw, roll);
    if 0.0001 <= (s.abs() - 0.5).abs() {
        let r = x * w + z * y;
        roll = (r + r).atan2((zz - xy2) + ww);
        let a = z * w + x * y;
        yaw = (a + a).atan2(((xx - yy) - zz) + ww);
    } else {
        roll = 0.0;
        let sign = if s == 0.0 { 0.0 } else { s.signum() };
        yaw = x.atan2(w) * (sign + sign);
        pitch = sign * 1.570_796_4;
    }
    RealEulerAngles3d { yaw, pitch, roll }
}


/// `matrix3x3_rotation_to_quaternion` (X `0x82ADE088`): `m` the rows
/// forward, left, up; `(x, y, z, w)` with `w ≥ 0`.
pub fn matrix3x3_rotation_to_quaternion(m: [[f32; 3]; 3]) -> [f32; 4] {
    let a = |k: usize| m[k / 3][k % 3];
    let mut q = [0.0f32; 4];
    let trace = a(0) + a(4) + a(8);
    if trace <= 0.0 {
        let mut i = usize::from(a(4) > a(0));
        if a(8) > a(3 * i + i) {
            i = 2;
        }
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        q[i] = 0.5 * (a(3 * i + i) - a(3 * j + j) - a(3 * k + k) + 1.0).sqrt();
        let s = 0.25 / q[i];
        q[3] = (a(3 * j + k) - a(3 * k + j)) * s;
        q[j] = (a(3 * j + i) + a(3 * i + j)) * s;
        q[k] = (a(3 * k + i) + a(3 * i + k)) * s;
    } else {
        q[3] = 0.5 * (trace + 1.0).sqrt();
        let s = 0.25 / q[3];
        q[0] = (a(5) - a(7)) * s;
        q[1] = (a(6) - a(2)) * s;
        q[2] = (a(1) - a(3)) * s;
    }
    if q[3] < 0.0 {
        q = q.map(|v| -v);
    }
    q
}


/// A rotation's yaw, pitch and roll (`matrix4x3_rotation_to_angles`, M
/// `0x1401EBC60`, Ares `math/matrix_math.cpp:297`), from forward, left, up.
pub fn rotation_to_angles(basis: [[f32; 3]; 3]) -> RealEulerAngles3d {
    let [forward, left, up] = basis;
    let pitch = -up[0].clamp(-1.0, 1.0).asin();
    let c = pitch.cos();
    if c > 0.0001 {
        let roll = (-(up[1] / c)).atan2(up[2] / c);
        let yaw = (-(left[0] / c)).atan2(forward[0] / c);
        RealEulerAngles3d { yaw, pitch, roll }
    } else {
        RealEulerAngles3d { yaw: forward[1].atan2(left[1]), pitch, roll: 0.0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::real_math::{sphere_test, Aabb, BoundingSphere, Plane, SphereTest};

    #[test]
    fn matrix4_loc_rot_scale_round_trips() {
        let t = RealPoint3d { x: 1.5, y: -2.0, z: 0.25 };
        let q = (RealQuaternion { i: 0.1, j: 0.3, k: -0.2, w: 0.9 }).normalized();
        let s = 1.7_f32;
        let (dt, dq, ds) = Matrix4::from_loc_rot_scale(t, q, s).decompose();
        assert!((dt.x - t.x).abs() < 1e-4 && (dt.y - t.y).abs() < 1e-4 && (dt.z - t.z).abs() < 1e-4);
        assert!((ds - s).abs() < 1e-4, "scale {ds} vs {s}");
        // Quaternion equal up to sign.
        let dot = dq.i * q.i + dq.j * q.j + dq.k * q.k + dq.w * q.w;
        assert!((dot.abs() - 1.0).abs() < 1e-4, "quat dot {dot}");
    }

    #[test]
    fn matrix4_inverse_is_identity() {
        let t = RealPoint3d { x: 3.0, y: 1.0, z: -4.0 };
        let q = (RealQuaternion { i: 0.2, j: -0.4, k: 0.1, w: 0.8 }).normalized();
        let m = Matrix4::from_loc_rot_scale(t, q, 2.0);
        let id = m * m.inverse();
        // Matrix coordinates: `r == c` is the point of the check.
        #[allow(clippy::needless_range_loop)]
        for r in 0..4 {
            for c in 0..4 {
                let want = if r == c { 1.0 } else { 0.0 };
                assert!((id.m[r][c] - want).abs() < 1e-4, "[{r}][{c}]={}", id.m[r][c]);
            }
        }
    }

    /// The matrix's rotation is the quaternion's own 3×3, bit for bit, and
    /// `transform_point`/`transform_dir` apply it the way `rotate_point` does
    /// (plus the translation for a point). One quaternion-to-matrix, used
    /// everywhere.
    #[test]
    fn matrix4_rotation_is_the_quaternions_basis() {
        let t = RealPoint3d { x: 3.0, y: 1.0, z: -4.0 };
        let q = (RealQuaternion { i: 0.2, j: -0.4, k: 0.1, w: 0.8 }).normalized();
        let m = Matrix4::from_loc_rot_scale(t, q, 1.0);
        // `from_loc_rot_scale` normalizes its quaternion, which can move an
        // already-unit one by an ulp; compare against that one.
        let q = q.normalized();
        let c = q.to_basis_columns();
        for (col, column) in c.iter().enumerate() {
            for (row, value) in column.iter().enumerate() {
                assert_eq!(m.m[row][col].to_bits(), value.to_bits(), "[{row}][{col}]");
            }
        }
        let p = RealPoint3d { x: 0.5, y: -1.25, z: 2.0 };
        let r = q.rotate_point(p);
        assert_eq!(m.transform_dir(p.to_array()), r.to_array());
        assert_eq!(m.transform_point(p.to_array()), [r.x + t.x, r.y + t.y, r.z + t.z]);
    }

    /// `decompose` extracts the rotation with `from_basis_columns` and
    /// normalizes it: the same quaternion, up to sign.
    #[test]
    fn matrix4_decompose_uses_the_basis_extraction() {
        let q = (RealQuaternion { i: -0.6, j: 0.1, k: 0.3, w: 0.2 }).normalized();
        let m = Matrix4::from_loc_rot_scale(RealPoint3d::default(), q, 1.0);
        let (_, dq, _) = m.decompose();
        let c = q.to_basis_columns();
        let col = |c: [f32; 3]| RealVector3d { i: c[0], j: c[1], k: c[2] };
        let direct = RealQuaternion::from_basis_columns(col(c[0]), col(c[1]), col(c[2])).normalized();
        assert!(quat_approx_eq(dq, direct), "{dq:?} vs {direct:?}");
        assert!((dq.dot(q).abs() - 1.0).abs() < 1e-5, "{dq:?} vs {q:?}");
    }

    fn approx_eq(a: f32, b: f32) -> bool { (a - b).abs() < 1e-5 }
    fn quat_approx_eq(a: RealQuaternion, b: RealQuaternion) -> bool {
        approx_eq(a.i, b.i) && approx_eq(a.j, b.j) && approx_eq(a.k, b.k) && approx_eq(a.w, b.w)
    }

    /// A quarter turn about z (the preview's marker turned for tests).
    const TURNED_AXES: [[f32; 3]; 3] = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];

    #[test]
    fn the_inverse_of_a_rigid_transform_undoes_it() {
        let matrix = matrix_of(TURNED_AXES, [1.0, 2.0, 3.0]);
        let round = matrix * rigid_inverse(&matrix);
        let gap = crate::math::real_math::minus(place_of(&round), place_of(&Matrix4::IDENTITY));
        assert!(dot(gap, gap).sqrt() < 1e-6);
        assert!((axis_of(&round, 0)[0] - 1.0).abs() < 1e-6);
    }

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() < 1e-4)
    }

    #[test]
    fn transforms_compose_and_invert() {
        let a = frame(euler_basis(RealEulerAngles3d { yaw: 0.7, pitch: -0.3, roll: 1.1 }), [3.0, -2.0, 5.0], 2.0);
        let b = frame(euler_basis(RealEulerAngles3d { yaw: -1.2, pitch: 0.4, roll: 0.0 }), [1.0, 0.5, -0.25], 1.0);
        let p = [0.3, -0.7, 1.9];
        let ab = compose(&a, &b);
        assert!(close(transform_point(&ab, p), transform_point(&a, transform_point(&b, p))));
        let back = compose(&affine_inverse(&a), &a);
        assert!(close(transform_point(&back, p), p), "a⁻¹ ∘ a is the identity");
        // Must disagree: the order matters.
        assert!(!close(transform_point(&compose(&b, &a), p), transform_point(&ab, p)));
    }

    /// An affine inverse undoes its matrix; a singular one gives the identity.
    #[test]
    fn affine_inverse_undoes_the_placement() {
        let mut m = scale_translation(2.0, [5.0, -3.0, 1.0]);
        // A quarter turn about z, at scale 2.
        m[0] = 0.0;
        m[1] = 2.0;
        m[3] = -2.0;
        m[4] = 0.0;
        let inverse = affine_inverse(&m);
        let p = [0.7, -1.2, 4.0];
        assert!(close(transform_point(&inverse, transform_point(&m, p)), p));
        assert_eq!(affine_inverse(&[0.0; 12]), IDENTITY_TRANSFORM);
    }

    #[test]
    fn transforms_place_points_boxes_and_spheres() {
        // A quarter turn about z, scale 2, moved to (10, 0, 0).
        let m = [0.0, 2.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 10.0, 0.0, 0.0];
        assert_eq!(transform_point(&m, [1.0, 0.0, 0.0]), [10.0, 2.0, 0.0]);
        assert_eq!(transform_vector(&m, [0.0, 1.0, 0.0]), [-2.0, 0.0, 0.0]);
        let s = BoundingSphere { center: [0.0, 1.0, 0.0], radius: 1.5 }.transformed(&m);
        assert_eq!(s, BoundingSphere { center: [8.0, 0.0, 0.0], radius: 3.0 });
        let b = Aabb { min: [0.0; 3], max: [1.0, 2.0, 3.0] }.transformed(&m);
        assert_eq!(b, Aabb { min: [6.0, 0.0, 0.0], max: [10.0, 2.0, 6.0] });
        assert!(Aabb::EMPTY.is_empty());
        assert_eq!(Aabb::EMPTY.transformed(&m), Aabb::EMPTY);
    }

    #[test]
    fn sphere_test_matches_the_engine_rule() {
        let cube: Vec<Plane> = vec![
            [1.0, 0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, -1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, -1.0, 1.0],
        ];
        let at = |x: f32, r: f32| BoundingSphere { center: [x, 0.0, 0.0], radius: r };
        assert_eq!(sphere_test(&cube, &at(0.0, 0.5)), SphereTest::Inside);
        assert_eq!(sphere_test(&cube, &at(0.9, 0.5)), SphereTest::Partial);
        // Touching from outside is still in: the engine's test is `> r`.
        assert_eq!(sphere_test(&cube, &at(1.5, 0.5)), SphereTest::Partial);
        assert_eq!(sphere_test(&cube, &at(1.6, 0.5)), SphereTest::Outside);
    }
}
