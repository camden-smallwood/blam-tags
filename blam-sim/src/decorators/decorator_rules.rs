//! Where Halo 3, ODST, Reach and Halo 4 differ in baking and fading a
//! level's decorators. The loop is one ([`super::decorator_bake`]); it reads
//! this table.

use blam_tags::math::real_math::IDENTITY3;

use crate::scenario::level_wind::WindRule;
use crate::scenario::scenario_constants::{BspIndex, BspMask};

/// `GameRules::decorators`.
#[derive(Clone, Copy, Debug)]
pub struct DecoratorRules {
    /// Whether the game places a scenario's `decorators`. Halo 2 Anniversary
    /// keeps the block and draws none of it, so nothing is read or baked.
    /// Halo CE's detail objects and Halo 2's own decorators have their own
    /// readers.
    pub placed: bool,
    pub lod: DecoratorLodRule,
    pub owner: OwnerBspRule,
    pub zero_axes: ZeroAxisRule,
    pub light: DecoratorLightRule,
    pub encoding: InstanceEncoding,
    /// What a set's `cull block size` is held to.
    pub block_clamp: (f32, f32),
    /// The most cells along one side of a cluster's grid: as a rule, and for
    /// a set with `more strictly respect block size`.
    pub cells: (u8, u8),
    /// What a placement's scale times its mesh's is held to. The quaternion
    /// carries the scale, over the root of this.
    pub largest_scale: f32,
    /// A block's placements are sorted by mesh and it keeps where each mesh
    /// starts: Halo 3's and ODST's shaders draw a mesh as one range.
    pub sort_by_mesh: bool,
    pub wind_rule: WindRule,
}

impl DecoratorRules {
    /// Halo CE scatters detail objects instead.
    pub const HALO1: Self = Self { placed: false, ..Self::HALO3 };

    /// Halo 2's decorators come out of its cache blocks
    /// ([`super::decorators_halo2`]).
    pub const HALO2: Self = Self { placed: false, ..Self::HALO3 };

    pub const HALO3: Self = Self {
        placed: true,
        lod: DecoratorLodRule::Halo3Fade,
        owner: OwnerBspRule::First,
        zero_axes: ZeroAxisRule::AnyZeroResets { up_to: 0.0001 },
        light: DecoratorLightRule::Halo3,
        encoding: InstanceEncoding::Halo3,
        block_clamp: (3.0, 100.0),
        cells: (10, 10),
        largest_scale: 2.0,
        sort_by_mesh: true,
        wind_rule: WindRule::Halo3,
    };

    pub const ODST: Self = Self {
        owner: OwnerBspRule::LowestRuntimeIndex,
        light: DecoratorLightRule::Odst,
        encoding: InstanceEncoding::Odst,
        ..Self::HALO3
    };

    pub const REACH: Self = Self {
        placed: true,
        lod: DecoratorLodRule::ReachEdge,
        owner: OwnerBspRule::First,
        zero_axes: ZeroAxisRule::AllZeroIdentity,
        light: DecoratorLightRule::Reach,
        encoding: InstanceEncoding::Reach,
        block_clamp: (0.5, 100.0),
        cells: (10, 31),
        largest_scale: 2.0,
        sort_by_mesh: false,
        wind_rule: WindRule::Reach,
    };

    pub const HALO4: Self = Self {
        lod: DecoratorLodRule::Halo4Center,
        zero_axes: ZeroAxisRule::AnyZeroResets { up_to: 0.0 },
        light: DecoratorLightRule::Halo4,
        encoding: InstanceEncoding::Halo4,
        largest_scale: 5.0,
        ..Self::REACH
    };

    pub const H2A: Self = Self { placed: false, ..Self::HALO4 };

    /// Tags of no known game.
    pub const PLAIN: Self = Self { placed: false, ..Self::HALO3 };

    /// A set's `cull block size` as the bake takes it. The low end comes
    /// first, so a size that is no number is the low end.
    pub(crate) fn block_size(&self, stored: f32) -> f32 {
        let (least, most) = self.block_clamp;
        stored.max(least).min(most)
    }

    /// The most cells along one side of a set's grid.
    pub(crate) fn most_cells(&self, strict: bool) -> u8 {
        if strict { self.cells.1 } else { self.cells.0 }
    }

    /// A placement's scale after its mesh's is applied.
    pub(crate) fn scale(&self, placement: f32, mesh: f32) -> f32 {
        (placement * mesh).max(0.001).min(self.largest_scale)
    }
}

/// How a level fades: Halo 3 and ODST by the set's two distances, Reach by
/// the distance to the block's sphere, Halo 4 by the distance to its center.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecoratorLodRule {
    Halo3Fade,
    ReachEdge,
    Halo4Center,
}

/// Which BSP gets a placement that several contain. BSPs are asked in index
/// order as the game loads them, and one whose `cloned bsp flags` name the
/// owner holds a copy without becoming the owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OwnerBspRule {
    /// The first that contains it: Halo 3 (T `0x140935DF0`), Reach (M
    /// `0x140125FD0`), Halo 4 (M `0x1401572A0`).
    First,
    /// The same, but a lower BSP the placement's stored `runtime bsp index`
    /// names already owns it: ODST (`0x140504580`).
    LowestRuntimeIndex,
}

/// The BSP that owns a placement while the BSPs are asked for it, lowest
/// first; signed as the tag stores it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Owner(i8);

impl OwnerBspRule {
    /// The owner a placement has before any BSP is asked.
    pub(crate) fn at_first(self, runtime_bsp_index: i8) -> Owner {
        match self {
            Self::First => Owner::NONE,
            Self::LowestRuntimeIndex => Owner(runtime_bsp_index),
        }
    }
}

impl Owner {
    pub(crate) const NONE: Self = Self(-1);

    /// A lower BSP than `bsp` owns it.
    fn is_below(self, bsp: BspIndex) -> bool {
        self != Self::NONE && i32::from(self.0) < i32::from(bsp)
    }

    /// Whether `bsp` would hold the placement if it contains it. `cloned`:
    /// the BSP's `cloned bsp flags`.
    pub(crate) fn admits(self, bsp: BspIndex, cloned: BspMask) -> bool {
        !self.is_below(bsp) || BspIndex::try_from(self.0).is_ok_and(|owner| cloned.contains(owner))
    }

    /// The owner once `bsp` holds it.
    pub(crate) fn once_held_by(self, bsp: BspIndex) -> Self {
        if self.is_below(bsp) { self } else { Self(bsp as i8) }
    }
}

/// What a `decorators` element's `global x`, `y` and `z` are when they are
/// not set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ZeroAxisRule {
    /// The identity when all three are zero: Reach (`0x140491C00`).
    AllZeroIdentity,
    /// One axis whose squared length is `up_to` or less makes all three the
    /// identity: Halo 3 (`0x14041F060`) and ODST (`0x140484740`) 0.0001,
    /// Halo 4 (`0x140450370`) 0.
    AnyZeroResets { up_to: f32 },
}

impl ZeroAxisRule {
    /// The axes the placements are turned by.
    pub(crate) fn axes(self, stored: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
        let unset = match self {
            Self::AllZeroIdentity => stored.iter().flatten().all(|part| *part == 0.0),
            Self::AnyZeroResets { up_to } => {
                stored.iter().any(|axis| axis.iter().map(|part| part * part).sum::<f32>() <= up_to)
            }
        };
        if unset { IDENTITY3 } else { stored }
    }
}

/// Whose light bake ([`super::decorator_light`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecoratorLightRule {
    Halo3,
    Odst,
    Reach,
    Halo4,
}

/// How a placement becomes 16 bytes, and what its block's bounds are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstanceEncoding {
    Halo3,
    Odst,
    Reach,
    Halo4,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A copy does not move the owner: where BSP 1 clones 0 and BSP 2 only
    /// clones 1, BSP 2 holds nothing.
    #[test]
    fn a_clone_never_owns() {
        let owner = Owner::NONE;
        assert!(owner.admits(0, BspMask::EMPTY));
        let owner = owner.once_held_by(0);
        assert!(!owner.admits(1, BspMask::EMPTY));
        assert!(owner.admits(1, BspMask::single(0)));
        let owner = owner.once_held_by(1);
        assert_eq!(owner, Owner(0));
        assert!(!owner.admits(2, BspMask::single(1)));
        assert!(owner.admits(2, BspMask::single(0)));
    }

    #[test]
    fn only_odst_asks_for_the_stored_owner() {
        assert!(!OwnerBspRule::LowestRuntimeIndex.at_first(1).admits(2, BspMask::EMPTY));
        assert!(OwnerBspRule::First.at_first(1).admits(2, BspMask::EMPTY));
        // A higher stored owner gives way to the BSP that is asked.
        let higher = OwnerBspRule::LowestRuntimeIndex.at_first(3);
        assert!(higher.admits(2, BspMask::EMPTY));
        assert_eq!(higher.once_held_by(2), Owner(2));
    }

    #[test]
    fn unset_axes_are_the_identity_by_each_games_rule() {
        let none = [[0.0; 3]; 3];
        let one = [[2.0, 0.0, 0.0], [0.0; 3], [0.0, 0.0, 1.0]];
        let short = [[1.0, 0.0, 0.0], [0.0, 0.005, 0.0], [0.0, 0.0, 1.0]];
        for rules in [DecoratorRules::HALO3, DecoratorRules::ODST, DecoratorRules::REACH, DecoratorRules::HALO4] {
            assert_eq!(rules.zero_axes.axes(none), IDENTITY3);
        }
        assert_eq!(DecoratorRules::HALO3.zero_axes.axes(one), IDENTITY3);
        assert_eq!(DecoratorRules::HALO4.zero_axes.axes(one), IDENTITY3);
        assert_eq!(DecoratorRules::REACH.zero_axes.axes(one), one);
        // A hundredth and less counts as none in Halo 3 and ODST only.
        assert_eq!(DecoratorRules::ODST.zero_axes.axes(short), IDENTITY3);
        assert_eq!(DecoratorRules::HALO4.zero_axes.axes(short), short);
    }

    #[test]
    fn sizes_and_scales_are_held_to_each_games_range() {
        assert_eq!(DecoratorRules::HALO3.block_size(1.0), 3.0);
        assert_eq!(DecoratorRules::REACH.block_size(1.0), 1.0);
        assert_eq!(DecoratorRules::REACH.block_size(f32::NAN), 0.5);
        assert_eq!(DecoratorRules::HALO4.block_size(500.0), 100.0);
        assert_eq!(DecoratorRules::REACH.scale(4.0, 2.0), 2.0);
        assert_eq!(DecoratorRules::HALO4.scale(4.0, 2.0), 5.0);
        assert_eq!(DecoratorRules::HALO4.scale(0.0, 2.0), 0.001);
        assert_eq!((DecoratorRules::HALO3.most_cells(true), DecoratorRules::HALO4.most_cells(true)), (10, 31));
    }
}
