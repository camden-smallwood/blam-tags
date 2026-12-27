//! The detail levels of a Reach, Halo 4 or Halo 2 Anniversary decorator set:
//! up to four render models the game swaps between with distance, cross-faded
//! through a screen-door stipple in the stencil, the nearest one thinned.
//!
//! What is here is the part of the set's load step that finishes them. It is
//! the same code in the three games (`decorator_set_postprocess`: Reach
//! 0x140B196B0, Halo 4 0x140BE9CA0, Halo 2 Anniversary 0x140BE8E50); how a
//! level is picked by distance is not, and belongs to each game's draw.

use blam_tags::game::GameId;

use super::decorator_tag_definitions::{DecoratorLevel, DecoratorLod};

/// Whether `game`'s decorator sets have Reach's layout rather than Halo 3's:
/// four render model slots, `Base` to `Lod4`, in place of one `render model`;
/// `render shader` options that open with `billboard + wind + dynamic
/// lights`; and types placed by `place_randomized_decorator`, which reads
/// `align random`. Halo 2 Anniversary's multiplayer builds its sets from
/// Halo 4's `decorator_tag_definitions.cpp`.
pub fn has_four_levels(game: Option<GameId>) -> bool {
    match game {
        Some(GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp) => true,
        Some(
            GameId::HaloCe
            | GameId::Halo2
            | GameId::Halo3
            | GameId::Halo3Odst
            | GameId::CampaignEvolved
            | GameId::Halo5
            | GameId::HaloCeSpeartest,
        )
        | None => false,
    }
}

/// The set's levels: `loads` says which of the four slots name a render model
/// that loads, `ranges` each slot's `start point` and `end point`. The slots
/// with a model move down together, each with its range. Then each end at or
/// short of the one before becomes that end + 8, and each start short of the
/// end before or past its own end becomes a quarter of the way from its own end
/// back to the end before.
pub(super) fn postprocess(loads: [bool; 4], ranges: [[f32; 2]; 4]) -> Vec<DecoratorLevel> {
    let mut levels = Vec::with_capacity(ranges.len());
    let mut end_before = 0.0f32;
    for ((slot, loads), [start, end]) in (0u8..).zip(loads).zip(ranges) {
        if !loads {
            continue;
        }
        let end = if end <= end_before { end_before + 8.0 } else { end };
        let start = if start < end_before || start > end { (end_before + 3.0 * end) * 0.25 } else { start };
        levels.push(DecoratorLevel { model: Some(slot), lod: DecoratorLod::over(start, end) });
        end_before = end;
    }
    levels
}

/// `decimation start` and `end` as a scale and an offset: 1 at the start and 0
/// at the end.
pub(super) fn decimation_terms(start: f32, end: f32) -> (f32, f32) {
    let scale = -1.0 / (end - start).max(0.0001);
    (scale, -end * scale)
}

/// `decimation start` and `end` of a set saved before it had a `version`,
/// which Reach works out from the two fields that stood for them
/// (0x140B196DC).
pub(super) fn decimation_range_of_version_0(start_distance: f32, speed: f32) -> (f32, f32) {
    let start = start_distance + 1.0;
    (start, start + 1.5 * 0.3f32.powf(1.0 / (-0.667 * speed.max(0.2))))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An end at or short of the last becomes it + 8, a start out of range a
    /// quarter of the way back to the last end.
    #[test]
    fn the_load_step_repairs_each_range() {
        let levels = postprocess([true, true, true, false], [[3.0, 5.0], [0.0, 0.0], [50.0, 40.0], [0.0; 2]]);
        assert_eq!(levels.len(), 3);
        let range = |level: usize| (levels[level].lod.start, levels[level].lod.end);
        assert_eq!(range(0), (3.0, 5.0));
        assert_eq!(range(1), ((5.0 + 3.0 * 13.0) * 0.25, 13.0));
        assert_eq!(range(2), ((13.0 + 3.0 * 40.0) * 0.25, 40.0));
        let at = |distance: f32| distance * levels[0].lod.scale + levels[0].lod.offset;
        assert!((at(3.0) - 1.0).abs() < 1e-5 && at(5.0).abs() < 1e-5);
    }

    /// A slot without a model is skipped: the next one with a model moves down
    /// with its range, and still names its own model.
    #[test]
    fn the_load_step_moves_slots_with_a_model_down() {
        let levels = postprocess([false, true, false, true], [[0.0; 2], [2.0, 4.0], [0.0; 2], [6.0, 9.0]]);
        assert_eq!(
            levels,
            [
                DecoratorLevel { model: Some(1), lod: DecoratorLod::over(2.0, 4.0) },
                DecoratorLevel { model: Some(3), lod: DecoratorLod::over(6.0, 9.0) },
            ]
        );
        assert!(postprocess([false; 4], [[0.0; 2]; 4]).is_empty());
    }

    /// The slowest set Reach takes, `decimation start distance` 7: it is still
    /// whole at 8 and gone past 12,000.
    #[test]
    fn a_set_without_a_version_thins_by_its_old_fields() {
        let (start, end) = decimation_range_of_version_0(7.0, 0.0);
        assert_eq!(start, 8.0);
        assert!((12_400.0..12_550.0).contains(&end), "{end}");
        let (scale, offset) = decimation_terms(start, end);
        assert!((start * scale + offset - 1.0).abs() < 1e-3 && (end * scale + offset).abs() < 1e-3);
    }
}
