//! Posing a skeleton by hand within its physics model's joint limits (Ares
//! `physics/physics_models.cpp` reads the constraints): the limits, by node
//! name, as the game hands them to Havok.

use blam_tags::game::GameId;
use blam_tags::math::{RealQuaternion, RealVector3d};
use blam_tags::{TagFieldData, TagFile, TagStruct};

use crate::animations::skeleton_pose::BoundLimit;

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
    /// Both nodes found in a skeleton (`SkeletonCache::bind_limits`): what a
    /// hand pose holds the joint by.
    pub(super) bound: Option<BoundLimit>,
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

/// How a game's `c_havok_component::create_constraint` hands a physics
/// model's joint ranges to Havok.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LimitReading {
    /// Halo 3 (0x1803206F0, Ares `havok_component.cpp`): the twist as the
    /// tag has it, the cone the larger of its two ends, the plane's and the
    /// hinge's ranges negated. Halo 2's and ODST's elbows, knees and hips
    /// bend the way they bend read so.
    Negated,
    /// Reach (X360 0x83178580) and Halo 4 (0x83322CC0): every range as the
    /// tag has it, the twist and plane each held to a quarter turn either
    /// side of straight, the cone the larger of its two ends' sizes, short
    /// of a half turn. Read Halo 3's way their elbows and knees would bend
    /// backward and their legs splay inward.
    AsTagged,
}

impl LimitReading {
    /// Halo 2 Anniversary's multiplayer (Halo 4's engine) and Campaign
    /// Evolved (Reach's tags) are taken as Halo 4's and Reach's: neither's
    /// code was read, nor its characters tried.
    fn of(game: Option<GameId>) -> Self {
        match game {
            Some(GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved) => Self::AsTagged,
            None | Some(GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::Halo5 | GameId::HaloCeSpeartest) => Self::Negated,
        }
    }
}

/// The physics model's ragdoll and limited hinge constraints, read by name,
/// each range as `game` hands it to Havok (`LimitReading`). The tag holds
/// degrees.
pub fn read_joint_limits(physics: &TagFile, game: Option<GameId>) -> Vec<JointLimit> {
    let root = physics.root();
    let names: Vec<&str> = root.elements("nodes").iter().map(|node| node.string_id("name")).collect();
    let real = |holder: &TagStruct<'_>, name: &str| limit_radians(holder.read_real(name));
    let ordered = |low: f32, high: f32| [low.min(high), low.max(high)];
    let negated = |low: f32, high: f32| ordered(-low, -high);
    // Reach's and Halo 4's: a quarter turn at most either side of straight,
    // the least never past straight, nor the most short of it.
    let quarter = std::f32::consts::FRAC_PI_2;
    let straddling = |low: f32, high: f32| {
        let [low, high] = ordered(low, high);
        [low.min(0.0).max(-quarter), high.min(quarter).max(0.0)]
    };
    let reading = LimitReading::of(game);
    let mut limits = Vec::new();
    for constraint in root.elements("ragdoll constraints") {
        let range = |low: &str, high: &str| (real(&constraint, low), real(&constraint, high));
        let (twist, cone, plane) = (range("min twist", "max twist"), range("min cone", "max cone"), range("min plane", "max plane"));
        let kind = match reading {
            LimitReading::Negated => LimitKind::Ragdoll {
                twist: ordered(twist.0, twist.1),
                cone: cone.0.max(cone.1),
                plane: negated(plane.0, plane.1),
            },
            LimitReading::AsTagged => LimitKind::Ragdoll {
                twist: straddling(twist.0, twist.1),
                cone: cone.0.abs().max(cone.1.abs()).min(std::f32::consts::PI - 1e-4),
                plane: straddling(plane.0, plane.1),
            },
        };
        limits.extend(read_bodies(&constraint, &names, kind));
    }
    for constraint in root.elements("limited hinge constraints") {
        let (low, high) = (real(&constraint, "limit min angle"), real(&constraint, "limit max angle"));
        let kind = LimitKind::Hinge {
            angle: match reading {
                LimitReading::Negated => negated(low, high),
                LimitReading::AsTagged => ordered(low, high),
            },
        };
        limits.extend(read_bodies(&constraint, &names, kind));
    }
    limits
}

/// A limit's degrees in radians, 0 for one missing or not finite: a NaN
/// bound would make every `clamp` on the limit panic mid-drag.
fn limit_radians(degrees: Option<f32>) -> f32 {
    degrees
        .filter(|degrees| degrees.is_finite())
        .unwrap_or(0.0)
        .to_radians()
}

/// A constraint's `constraint bodies`: its two nodes and their frames.
fn read_bodies(constraint: &TagStruct<'_>, names: &[&str], kind: LimitKind) -> Option<JointLimit> {
    let bodies = constraint.field("constraint bodies")?.as_struct()?;
    let node = |field: &str| {
        let name = names.get(bodies.index(field)?)?;
        (!name.is_empty()).then(|| (*name).to_owned())
    };
    let vector = |field: &str| -> Option<RealVector3d> {
        match bodies.field(field).and_then(|field| field.value()) {
            Some(TagFieldData::RealVector3d(vector)) => Some(vector),
            _ => None,
        }
    };
    let frame = |side: &str| {
        let [forward, left, up] =
            ["forward", "left", "up"].map(|axis| vector(&format!("{side} {axis}")));
        Some(RealQuaternion::from_basis_columns(forward?, left?, up?).normalized())
    };
    Some(JointLimit {
        name: bodies.string_id("name").to_owned(),
        a: node("node a")?,
        b: node("node b")?,
        frame_a: frame("a")?,
        frame_b: frame("b")?,
        kind,
        bound: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_limit_that_is_not_a_number_reads_as_straight() {
        assert_eq!(limit_radians(Some(f32::NAN)), 0.0);
        assert_eq!(limit_radians(Some(f32::INFINITY)), 0.0);
        assert_eq!(limit_radians(None), 0.0);
        assert!((limit_radians(Some(90.0)) - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
    }
}
