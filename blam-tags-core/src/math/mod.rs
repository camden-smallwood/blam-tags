//! Math and color types used in tag data.
//!
//! Each type mirrors a Halo engine `real_*` struct exactly — same
//! field names, same wire layout. Inherent impls + standard `Ops`
//! traits provide the algebra; **point-vs-vector semantics are
//! enforced**:
//!
//! - `RealPoint3d + RealVector3d → RealPoint3d` (translate a point)
//! - `RealPoint3d - RealPoint3d → RealVector3d` (displacement)
//! - `RealPoint3d - RealVector3d → RealPoint3d` (translate back)
//! - `RealPoint3d + RealPoint3d` is **not implemented** (mathematically
//!   undefined; if you need it, convert one side to a vector
//!   explicitly via `as_vector()`).
//!
//! Same shape for the 2D pair. `RealQuaternion` carries the
//! non-overridden `Default` (zero quat) — use the explicit
//! [`RealQuaternion::IDENTITY`] const when you mean rotation-identity.
//!
//! The maths itself is in the submodules, after Ares' `math/`: the
//! engines' one vocabulary, which every crate calls instead of a private
//! `dot`, `normalize` or half decoder. Where the games disagree (a unit
//! rule's threshold, an HSV edge, an RGBE packing) each disagreeing form is
//! a named function of its own.
//!
//! - [`real_math`]: vectors, points, quaternions, planes, bounds — the
//!   `Real*` operators and methods, and the same on `[f32; 3]` arrays.
//! - [`matrix_math`]: [`matrix_math::Matrix4`], plain row matrices, the
//!   12-float frames objects are placed by, euler angles and quaternions to
//!   and from a basis.
//! - [`color_math`]: colour interpolation and HSV, brightness and
//!   luminance, sRGB and gamma.
//! - [`floating_point_tools`]: halves and shared-exponent colours.
//! - [`intersections`]: lines against triangles and boxes, points against
//!   segments and outlines, for picking.
//! - [`periodic_functions`] (Halo 3 and on), [`periodic_functions_halo2`]:
//!   the periodic and transition functions' byte tables and evaluators, one
//!   set a game (Halo CE's builds its tables at run time, in blam-sim).
//! - [`unit_vector_quantization`]: packed unit vectors.

pub mod color_math;
pub mod floating_point_tools;
pub mod intersections;
pub mod matrix_math;
pub mod periodic_functions;
pub mod periodic_functions_halo2;
pub mod real_math;
pub mod unit_vector_quantization;

/// Bounds (min/max pair).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Bounds<T> {
    pub lower: T,
    pub upper: T,
}

/// Bounds of two i16 values (min/max).
pub type ShortBounds = Bounds<i16>;
/// Bounds of two angle values in radians (min/max).
pub type AngleBounds = Bounds<f32>;
/// Bounds of two real values (min/max).
pub type RealBounds = Bounds<f32>;
/// Bounds of two fraction values (min/max).
pub type FractionBounds = Bounds<f32>;

impl Bounds<f32> {
    /// `true` iff `value` lies on the closed interval `[lower, upper]`.
    pub fn contains(&self, value: f32) -> bool {
        value >= self.lower && value <= self.upper
    }

    /// `upper - lower`. Negative if the bounds are inverted.
    pub fn range(&self) -> f32 {
        self.upper - self.lower
    }
}

/// 8-bit-per-channel RGB color, packed into a single `u32`. The engine
/// accesses each channel via bit shifts / masks — this is deliberately
/// not split into separate byte fields to match the on-disk layout.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RgbColor(pub u32);

/// 8-bit-per-channel ARGB color, packed into a single `u32`. The engine
/// accesses each channel via bit shifts / masks — this is deliberately
/// not split into separate byte fields to match the on-disk layout.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ArgbColor(pub u32);

/// 2D point (integer).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Point2d {
    pub x: i16,
    pub y: i16,
}

/// 2D rectangle (integer).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Rectangle2d {
    pub top: i16,
    pub left: i16,
    pub bottom: i16,
    pub right: i16,
}

/// 2D point (float).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RealPoint2d {
    pub x: f32,
    pub y: f32,
}

/// 3D point (float).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RealPoint3d {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

/// 2D vector (float).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RealVector2d {
    pub i: f32,
    pub j: f32,
}

/// 3D vector (float).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RealVector3d {
    pub i: f32,
    pub j: f32,
    pub k: f32,
}

/// Quaternion. **Note**: the derived `Default` returns the zero quat
/// `(0, 0, 0, 0)`, **not** the identity. Use [`RealQuaternion::IDENTITY`]
/// when you mean a no-op rotation.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RealQuaternion {
    pub i: f32,
    pub j: f32,
    pub k: f32,
    pub w: f32,
}

/// 2D euler angles.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RealEulerAngles2d {
    pub yaw: f32,
    pub pitch: f32,
}

/// 3D euler angles.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RealEulerAngles3d {
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
}

/// 2D plane.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RealPlane2d {
    pub i: f32,
    pub j: f32,
    pub d: f32,
}

/// 3D plane.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RealPlane3d {
    pub i: f32,
    pub j: f32,
    pub k: f32,
    pub d: f32,
}

/// `real_rectangle2d` — engine source `math/real_math.h:239-250` (16 B).
///
/// Two intervals (`[x0,x1] × [y0,y1]`) packed as four floats. Engine uses
/// this for frustum bounds in screen / projection space.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[repr(C)]
pub struct RealRectangle2d {
    pub x0: f32,
    pub x1: f32,
    pub y0: f32,
    pub y1: f32,
}

const _: () = assert!(std::mem::size_of::<RealRectangle2d>() == 16);

/// `real_rectangle3d` — engine source `math/real_math.h:253-266` (24 B).
///
/// Three intervals (`[x0,x1] × [y0,y1] × [z0,z1]`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[repr(C)]
pub struct RealRectangle3d {
    pub x0: f32,
    pub x1: f32,
    pub y0: f32,
    pub y1: f32,
    pub z0: f32,
    pub z1: f32,
}

const _: () = assert!(std::mem::size_of::<RealRectangle3d>() == 24);

/// `real_matrix4x3` — engine source `math/real_math.h:198-215` (52 B).
///
/// Affine TRS-style transform. Engine layout: `scale` at +0, then 3 basis
/// vectors (`forward`/`left`/`up`, each `real_vector3d` = 12 B), then
/// `position` (`real_point3d`, 12 B). Inner union with `n[4][3]` /
/// `matrix3x3` / `basis[3]+origin` — same bytes, different views; we expose
/// only the named-field form because the union views are aliases over the
/// same bytes and Rust callers can recompute them trivially.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[repr(C)]
pub struct RealMatrix4x3 {
    pub scale: f32,
    pub forward: RealVector3d,
    pub left: RealVector3d,
    pub up: RealVector3d,
    pub position: RealPoint3d,
}

const _: () = assert!(std::mem::size_of::<RealMatrix4x3>() == 52);

/// RGB color (float, 0.0–1.0).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RealRgbColor {
    pub red: f32,
    pub green: f32,
    pub blue: f32,
}

/// ARGB color (float, 0.0–1.0).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RealArgbColor {
    pub alpha: f32,
    pub red: f32,
    pub green: f32,
    pub blue: f32,
}

/// HSV color (float).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RealHsvColor {
    pub hue: f32,
    pub saturation: f32,
    pub value: f32,
}

/// AHSV color (float).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RealAhsvColor {
    pub alpha: f32,
    pub hue: f32,
    pub saturation: f32,
    pub value: f32,
}

/// Engine `real_orientation` (`math/real_math.h`, 32 bytes). A
/// quaternion+point+scale triplet — the canonical "local TRS in one
/// struct" used by the animation system. Stored verbatim in
/// `render_model.runtime_node_orientations!` (one entry per node, the
/// bind-pose snapshot tool.exe bakes at cache-compile time) and copied
/// into per-object `node_orientations` buffers at spawn.
///
/// Layout (matches engine `real_orientation`):
/// - `rotation` (quat) @ +0  (16 bytes)
/// - `translation` (point) @ +0x10 (12 bytes)
/// - `scale` (f32) @ +0x1C (4 bytes)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RealOrientation {
    pub rotation: RealQuaternion,
    pub translation: RealPoint3d,
    pub scale: f32,
}

impl RealOrientation {
    /// Identity TRS — zero translation, identity rotation, unit scale.
    /// Mirrors engine `global_identity_orientation`.
    pub const IDENTITY: Self = Self {
        rotation: RealQuaternion::IDENTITY,
        translation: RealPoint3d::ZERO,
        scale: 1.0,
    };

    /// Does this orientation move what it places, past `tolerance` on any
    /// component: a scale off 1, a translation off 0, or a rotation off
    /// identity (either sign of `w`)?
    pub fn moves(&self, tolerance: f32) -> bool {
        let q = &self.rotation;
        let t = &self.translation;
        (self.scale - 1.0).abs() > tolerance
            || t.x.abs() > tolerance
            || t.y.abs() > tolerance
            || t.z.abs() > tolerance
            || q.i.abs() > tolerance
            || q.j.abs() > tolerance
            || q.k.abs() > tolerance
            || (q.w.abs() - 1.0).abs() > tolerance
    }

    /// `self` applied after `child`: the orientation of something placed
    /// at `child` relative to a frame that sits at `self`. Rotations
    /// multiply with `self` on the left, scales multiply, and the child's
    /// translation is turned and scaled by `self` before `self`'s own is
    /// added. This is the engine's orientation product as tool uses it to
    /// chain an ASS instance onto its parent and its pivot onto it.
    pub fn multiply(self, child: Self) -> Self {
        let t = child.translation;
        let turned = self.rotation.rotate(RealVector3d { i: t.x, j: t.y, k: t.z });
        RealOrientation {
            rotation: self.rotation * child.rotation,
            translation: RealPoint3d {
                x: self.translation.x + self.scale * turned.i,
                y: self.translation.y + self.scale * turned.j,
                z: self.translation.z + self.scale * turned.k,
            },
            scale: self.scale * child.scale,
        }
    }

    /// The orientation that undoes this one: `self.multiply(self.inverse())`
    /// is identity. The rotation is conjugated (a unit quaternion's
    /// inverse), the scale inverted, and the translation turned back and
    /// scaled down.
    pub fn inverse(self) -> Self {
        let rotation = self.rotation.conjugate();
        let scale = if self.scale == 0.0 { 0.0 } else { self.scale.recip() };
        let t = self.translation;
        let back = rotation.rotate(RealVector3d { i: t.x, j: t.y, k: t.z });
        RealOrientation {
            rotation,
            translation: RealPoint3d { x: -scale * back.i, y: -scale * back.j, z: -scale * back.k },
            scale,
        }
    }
}

impl Default for RealOrientation {
    /// Identity (`IDENTITY`) — engines treat a zero-quat orientation as
    /// undefined, so the default must be a valid TRS.
    fn default() -> Self {
        Self::IDENTITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- bounds ---------------------------------------------------------

    #[test]
    fn bounds_contains_endpoints() {
        let b = Bounds { lower: 1.0_f32, upper: 5.0 };
        assert!(b.contains(1.0));
        assert!(b.contains(3.0));
        assert!(b.contains(5.0));
        assert!(!b.contains(0.999));
        assert!(!b.contains(5.001));
    }

    #[test]
    fn bounds_range_is_upper_minus_lower() {
        assert_eq!(Bounds { lower: 1.0_f32, upper: 5.0 }.range(), 4.0);
    }
}
