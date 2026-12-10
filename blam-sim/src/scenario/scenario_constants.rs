//! The level family and the small index types every level reader shares
//! (Ares `scenario/scenario_constants.h`).

use blam_tags::game::GameId;

/// The most BSPs a scenario's zone set can name: a [`BspMask`] holds one bit
/// for each.
pub const MAXIMUM_STRUCTURE_BSPS_PER_SCENARIO: usize = 32;

/// A structure BSP's index in its scenario's `structure bsps` block.
pub type BspIndex = u8;

/// A zone set's index in its scenario's `zone sets` block.
pub type ZoneSetIndex = u16;

/// The engine generations whose level code differs. One family serves
/// several games where their level code is the same.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LevelFamily {
    /// Halo CE.
    Halo1,
    /// Halo 2.
    Halo2,
    /// Halo 3 and ODST.
    Halo3,
    /// Halo: Reach.
    Reach,
    /// Halo 4 and Halo 2 Anniversary Multiplayer.
    Halo4,
}

impl LevelFamily {
    /// The family of an MCC game's levels; `None` for a game with no kit
    /// levels to read (Campaign Evolved, Halo 5).
    pub fn of(game: GameId) -> Option<Self> {
        match game {
            GameId::HaloCe => Some(LevelFamily::Halo1),
            GameId::Halo2 => Some(LevelFamily::Halo2),
            GameId::Halo3 | GameId::Halo3Odst => Some(LevelFamily::Halo3),
            GameId::HaloReach => Some(LevelFamily::Reach),
            GameId::Halo4 | GameId::Halo2Amp => Some(LevelFamily::Halo4),
            _ => None,
        }
    }
}

/// A set of a scenario's BSPs, one bit per [`BspIndex`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct BspMask(pub u32);

impl BspMask {
    /// No BSPs.
    pub const EMPTY: BspMask = BspMask(0);

    /// Only `bsp`.
    pub fn single(bsp: BspIndex) -> BspMask {
        BspMask(1u32.checked_shl(bsp as u32).unwrap_or(0))
    }

    pub fn contains(self, bsp: BspIndex) -> bool {
        self.0 & BspMask::single(bsp).0 != 0
    }

    pub fn with(self, bsp: BspIndex) -> BspMask {
        BspMask(self.0 | BspMask::single(bsp).0)
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The BSPs in the set, lowest index first.
    pub fn iter(self) -> impl Iterator<Item = BspIndex> {
        (0..MAXIMUM_STRUCTURE_BSPS_PER_SCENARIO as u8).filter(move |&i| self.contains(i))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kit_game_has_a_family_and_the_others_none() {
        assert_eq!(LevelFamily::of(GameId::Halo3Odst), Some(LevelFamily::Halo3));
        assert_eq!(LevelFamily::of(GameId::Halo2Amp), Some(LevelFamily::Halo4));
        assert_eq!(LevelFamily::of(GameId::CampaignEvolved), None);
    }

    #[test]
    fn a_mask_holds_its_bsps_and_no_others() {
        let mask = BspMask::EMPTY.with(0).with(5).with(31);
        assert!(mask.contains(5));
        assert!(!mask.contains(4));
        assert_eq!(mask.iter().collect::<Vec<_>>(), [0, 5, 31]);
        // A BSP past the mask's width is in no mask.
        assert!(BspMask::single(32).is_empty());
    }
}
