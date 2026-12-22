//! The small index types every level reader shares
//! (Ares `scenario/scenario_constants.h`).

/// The most BSPs a scenario's zone set can name: a [`BspMask`] holds one bit
/// for each.
pub const MAXIMUM_STRUCTURE_BSPS_PER_SCENARIO: usize = 32;

/// A structure BSP's index in its scenario's `structure bsps` block.
pub type BspIndex = u8;

/// A zone set's index in its scenario's `zone sets` block.
pub type ZoneSetIndex = u16;

/// A placement for as long as the level is open: its index in
/// [`ScenarioModel::placements`](crate::scenario::scenario::ScenarioModel::placements).
/// Never reused, never shifted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct PlacementSlot(pub u32);

impl PlacementSlot {
    /// The slot as an index of a table by slot.
    pub fn at(self) -> usize {
        self.0 as usize
    }
}

/// `Placement::block_index` of the first row that no element of a tag holds:
/// the objects a game copies into the scenario from its BSPs' own tags
/// (Halo 2's environment objects, Halo 4's structure metadata) are numbered
/// from here. No block is this long, so an element added later never gets the
/// number of such a row.
pub(super) const FIRST_COPIED_ROW: u32 = 1 << 16;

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
    fn a_mask_holds_its_bsps_and_no_others() {
        let mask = BspMask::EMPTY.with(0).with(5).with(31);
        assert!(mask.contains(5));
        assert!(!mask.contains(4));
        assert_eq!(mask.iter().collect::<Vec<_>>(), [0, 5, 31]);
        // A BSP past the mask's width is in no mask.
        assert!(BspMask::single(32).is_empty());
    }
}
