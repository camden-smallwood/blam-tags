//! How far in front of or behind its place a transparent is sorted. Many tags
//! have the field; its sign and its step are the same in all of them.

/// How far a transparent sorts from where it is. **Positive is farther**, so
/// it is drawn earlier, under what stands at the same place.
///
/// The field counts in steps of 0.05 world units, in every game that has it:
/// Halo 2 0x786680, Halo 3 0x1407A2020, ODST 0x140826FB0, Reach 0x140968160,
/// Halo 4 0x140A5F8AD, Halo 2 Anniversary 0x140A5E18D. The sort key is
/// `-(forward · (place - camera)) - offset`, the smallest drawn first (Halo 2
/// 0xA6FCB0, Halo 3 0x14084ADB0, ODST 0x1408D6070, Reach 0x140BB51C0, Halo 4
/// 0x140C77905, Halo 2 Anniversary 0x140C75F75).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SortBias(f32);

impl SortBias {
    /// Halo CE has no field but a flag, `nearer`: 0.25 units nearer.
    pub const CE_NEARER: Self = Self(-0.25);

    /// World units one stored step moves.
    const STEP: f32 = 0.05;

    /// The bias a tag's `sort bias` stands for.
    pub fn steps(stored: i32) -> Self {
        Self(stored as f32 * Self::STEP)
    }

    /// Added to the sort depth, the distance from the camera along its view.
    pub fn offset(self) -> f32 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::SortBias;

    /// The sign is easy to turn around unseen: a positive step sorts farther.
    #[test]
    fn a_positive_step_sorts_farther_and_nearer_sorts_nearer() {
        assert!((SortBias::steps(2).offset() - 0.1).abs() < 1e-6);
        assert!(SortBias::steps(-1).offset() < 0.0);
        assert_eq!(SortBias::default().offset(), 0.0);
        assert_eq!(SortBias::CE_NEARER.offset(), -0.25);
    }
}
