//! Posing a skeleton by hand within its physics model's joint limits (Ares
//! `physics/physics_models.cpp` reads the constraints): the limits, by node
//! name, as the game hands them to Havok.

use blam_tags::math::RealQuaternion;

/// A physics model's joint limit, its nodes by name.
#[derive(Debug, Clone, PartialEq)]
pub struct JointLimit {
    pub name: String,
    /// `node a`'s and `node b`'s names: the side held still and the side
    /// limited against it.
    pub a: String,
    pub b: String,
    /// Each side's frame in its node's space, its `forward`, `left` and
    /// `up` the columns.
    pub frame_a: RealQuaternion,
    pub frame_b: RealQuaternion,
    pub kind: LimitKind,
}

/// What a joint limit allows, in radians, as the game hands it to Havok.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LimitKind {
    /// `hkRagdollConstraintData`: the twist about forward, the cone's half
    /// angle about forward, and the angle off the plane square to left.
    Ragdoll {
        twist: [f32; 2],
        cone: f32,
        plane: [f32; 2],
    },
    /// `hkLimitedHingeConstraintData`: the turn about up, from left.
    Hinge { angle: [f32; 2] },
}
