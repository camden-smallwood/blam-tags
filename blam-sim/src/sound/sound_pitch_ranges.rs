//! A sound's pitch ranges as the engine runs them: the bounds it derives
//! when the sound loads, the range a pitch picks, how loud each of several
//! overlapping ranges plays, and how fast a playing loop's pitch may move
//! (Ares `sound_definitions.cpp` and `sound_manager_internals.inl`).
//!
//! The derived bounds are not in the tag. From Halo 2 to Reach the sound's
//! postprocess compares every pair of ranges (Halo 2 tag_test `0x4EB0A0`,
//! Halo 3 Sapien `0x1404DAF40`, ODST tag_test `0x14056E7E0`, Reach Sapien
//! `0x14055CC30`): where one range's bend bounds start inside another's, the
//! two are neighbors and the sound is marked as having overlapping ranges
//! (Halo 2 `0x8000`, Halo 3 and ODST `0x800`, Reach `0x2000`; not an option
//! in the tag). Halo CE has no such step.

use blam_tags::game::GameId;

use crate::sound::game_sound_spatialization::{decibels_to_gain, gain_to_decibels};
use crate::sound::sound_definitions::{SoundDefinition, SoundPitchRange, sorted};

/// The engines' `k_real_epsilon`.
const EPSILON: f32 = 0.0001;

/// The level an overlapping range fades to at the end of its bend bounds.
pub const MINIMUM_RANGE_GAIN_DB: f32 = -64.0;

/// How long a loop crossfades to a more suitable pitch range, from Halo 2 on
/// (Ares `sound_pitch_range_fade_time`; Halo 2 tag_test `0x432530(1, 10,
/// 0.75, …)`). Halo CE takes 0.5 s, in the session's scan
/// ([`crate::sound::sound_commands::SoundOp::CrossfadeHaloCePitch`]).
pub const PITCH_RANGE_FADE_MS: f32 = 750.0;

/// Whether `upper` starts inside `lower`. Two that only touch do not overlap.
fn starts_inside(lower: &SoundPitchRange, upper: &SoundPitchRange) -> bool {
    let (low, high) = lower.bend_bounds;
    let start = upper.bend_bounds.0;
    high != start && start >= low && start <= high
}

/// The ranges below and above range `index` that overlap it. A later pair
/// replaces an earlier one, as the postprocess's nested loop does.
fn neighbors(sound: &SoundDefinition, index: usize) -> (Option<&SoundPitchRange>, Option<&SoundPitchRange>) {
    let (mut below, mut above) = (None, None);
    if sound.game == GameId::HaloCe {
        return (below, above);
    }
    let Some(range) = sound.pitch_ranges.get(index) else { return (below, above) };
    for (_, other) in sound.pitch_ranges.iter().enumerate().filter(|(i, _)| *i != index) {
        if starts_inside(range, other) {
            above = Some(other);
        }
        if starts_inside(other, range) {
            below = Some(other);
        }
    }
    (below, above)
}

/// The pitches range `index` plays at full level: its bend bounds, less what
/// it shares with a neighbor.
pub fn runtime_bend(sound: &SoundDefinition, index: usize) -> (f32, f32) {
    let Some(range) = sound.pitch_ranges.get(index) else { return (0.0, 0.0) };
    let (below, above) = neighbors(sound, index);
    (below.map_or(range.bend_bounds.0, |r| r.bend_bounds.1), above.map_or(range.bend_bounds.1, |r| r.bend_bounds.0))
}

/// Whether the sound has overlapping pitch ranges: a loop of it plays every
/// range its pitch is inside, together, in place of one at a time.
pub fn ranges_overlap(sound: &SoundDefinition) -> bool {
    (0..sound.pitch_ranges.len()).any(|index| neighbors(sound, index) != (None, None))
}

fn within((low, high): (f32, f32), pitch: f32) -> bool {
    pitch >= low && pitch <= high
}

/// Whether range `index` of an overlapping sound sounds at `pitch`.
pub fn is_active(sound: &SoundDefinition, index: usize, pitch: f32) -> bool {
    sound.pitch_ranges.get(index).is_some_and(|range| within(range.bend_bounds, pitch))
}

/// Ares `sound_definition_find_pitch_range_by_pitch` (Halo 2 tag_test
/// `0x4E7600`, ODST tag_test `0x1405667E0`, Reach Sapien `0x140555010`):
/// keep the prior range while usable and `pitch` is inside its inclusive
/// runtime bounds; else the first usable range enclosing it; else the usable
/// range with the smallest error against its authored bend bounds.
pub fn choose_pitch_range(sound: &SoundDefinition, pitch: f32, previous: Option<u16>) -> Option<(usize, &'static str)> {
    // Usable: the range has playable permutations (its runtime usable count;
    // a recording missing from this kit does not make a range unusable).
    let usable = |range: &SoundPitchRange| !range.playable().is_empty();
    if let Some(previous) = previous.map(usize::from)
        && sound.pitch_ranges.get(previous).is_some_and(usable)
        && within(runtime_bend(sound, previous), pitch)
    {
        return Some((previous, "kept"));
    }
    let mut best: Option<usize> = None;
    let mut best_error = f32::MAX;
    for (index, range) in sound.pitch_ranges.iter().enumerate() {
        if !usable(range) {
            continue;
        }
        if within(runtime_bend(sound, index), pitch) {
            return Some((index, "encloses the pitch"));
        }
        let (low, high) = range.bend_bounds;
        let error = if high < pitch { pitch - high } else { low - pitch };
        if error < best_error {
            best = Some(index);
            best_error = error;
        }
    }
    best.map(|index| (index, "nearest bend"))
}

/// Ares `sound_pitch_range_map_gain_db`: the level of range `index` of an
/// overlapping sound at `pitch`. Full inside its runtime bounds; between
/// those and its bend bounds, where a neighbor plays too, the equal-power
/// fade from −64 dB. Reach compares the bounds exactly.
pub fn range_gain_db(sound: &SoundDefinition, index: usize, pitch: f32) -> f32 {
    let Some(range) = sound.pitch_ranges.get(index) else { return 0.0 };
    let (lower, upper) = runtime_bend(sound, index);
    let tolerance = if sound.game == GameId::HaloReach { 0.0 } else { EPSILON };
    let share = if pitch < lower && lower - pitch >= tolerance {
        let silent = range.bend_bounds.0;
        if (lower - silent).abs() < EPSILON { f32::from(u8::from(silent <= pitch)) } else { (pitch - silent) / (lower - silent) }
    } else if pitch > upper && pitch - upper >= tolerance {
        let silent = range.bend_bounds.1;
        if (upper - silent).abs() < EPSILON { f32::from(u8::from(silent > pitch)) } else { (pitch - silent) / (upper - silent) }
    } else {
        return 0.0;
    };
    let floor = decibels_to_gain(MINIMUM_RANGE_GAIN_DB);
    gain_to_decibels(floor + (1.0 - floor) * share.clamp(0.0, 1.0).sqrt())
}

/// The pitch a loop's sound plays at, `pitch` held inside range `index`'s
/// `playback bend bounds` (Halo 3 Sapien `0x1404D95B0`, ODST tag_test
/// `0x14056D120`, Reach Sapien `0x14055B870`). The postprocess limits those
/// to the bend bounds; both zero is no limit. Halo CE and Halo 2 have no
/// such field.
pub fn played_pitch(sound: &SoundDefinition, index: usize, pitch: f32) -> f32 {
    let bounds = match sound.game {
        GameId::HaloCe | GameId::Halo2 => None,
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => sound.pitch_ranges.get(index).filter(|range| range.playback_bend_bounds != (0.0, 0.0)),
    };
    let Some(range) = bounds else { return pitch };
    let (low, high) = sorted(range.playback_bend_bounds);
    pitch.max(low.max(range.bend_bounds.0)).min(high.min(range.bend_bounds.1))
}

/// Move `current` toward `target` by at most `step` (Ares
/// `interpolate_scalar`).
fn approach(current: f32, target: f32, step: f32) -> f32 {
    let delta = target - current;
    current + if -step <= delta { delta.min(step) } else { -step }
}

/// A loop track's pitch scale after `seconds` more, on its way to the
/// source's scale (Halo 2 on). `maximum bend per second` is in cents, so the
/// postprocess divides it by the span of the pitch modifier the scale runs
/// over (Halo 2 tag_test `0x4E3CEA`, Halo 3 Sapien `0x1404D4BE0`, ODST
/// tag_test `0x140567FCE`, Reach Sapien `0x140556AB0`); near zero is no limit.
pub fn slew_pitch_scale(sound: &SoundDefinition, current: f32, target: f32, seconds: f32) -> f32 {
    let (lower, upper) = sound.scale.pitch_modifier_cents;
    let span = (f32::from(lower) - f32::from(upper)).abs();
    let bend = sound.playback.maximum_bend_per_second;
    let rate = if span > 0.0 { bend / span } else { bend };
    if rate.abs() < EPSILON { target } else { approach(current, target, rate * seconds) }
}

/// Halo CE: a playing channel's pitch after `seconds` more, in cents. Its
/// limit is on the pitch itself and per channel (tag_test `0x886E60`: up by
/// at most `bend^dt` times, down by as much), which is a constant number of
/// cents per second.
pub fn slew_halo1_cents(sound: &SoundDefinition, current: f32, target: f32, seconds: f32) -> f32 {
    let bend = sound.playback.maximum_bend_per_second;
    if bend > 0.0 { approach(current, target, bend * seconds) } else { target }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sound::sound_definitions::{SkipFraction, SoundPermutation, SoundScale};
    use crate::sound::sound_ids::MediaId;

    /// Every game whose postprocess finds overlapping ranges.
    const OVERLAPPING_GAMES: [GameId; 4] = [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach];

    fn sound(game: GameId, bends: &[(f32, f32)]) -> SoundDefinition {
        let mut sound = SoundDefinition::empty("sound\\test", game);
        sound.pitch_ranges = bends
            .iter()
            .enumerate()
            .map(|(index, &bend_bounds)| SoundPitchRange {
                name: String::new(),
                natural_pitch: 0.0,
                bend_bounds,
                max_gain_pitch_bounds: (0.0, 0.0),
                playback_bend_bounds: (0.0, 0.0),
                actual_permutation_count: 1,
                permutations: vec![SoundPermutation {
                    name: format!("p{index}"),
                    skip: SkipFraction::Fixed(0.0),
                    gain_db: 0.0,
                    media: Some(MediaId(index as u64 + 1)),
                    next_piece: None,
                    sample_count: None,
                    language_sample_counts: Vec::new(),
                }],
            })
            .collect();
        sound
    }

    #[test]
    fn overlapping_ranges_give_up_the_shared_part_in_every_game_with_the_rule() {
        // Out of pitch order, as stock tags store them.
        let bends = [(200.0, 1200.0), (-1200.0, 300.0), (1200.0, 2400.0)];
        for game in OVERLAPPING_GAMES {
            let s = sound(game, &bends);
            assert!(ranges_overlap(&s), "{game:?}");
            assert_eq!(runtime_bend(&s, 0), (300.0, 1200.0), "{game:?}: the upper neighbor only touches");
            assert_eq!(runtime_bend(&s, 1), (-1200.0, 200.0), "{game:?}");
            assert_eq!(runtime_bend(&s, 2), (1200.0, 2400.0), "{game:?}");
            assert!(!ranges_overlap(&sound(game, &[(0.0, 100.0), (100.0, 200.0)])), "{game:?}: touching is not overlapping");
        }
        let ce = sound(GameId::HaloCe, &bends);
        assert!(!ranges_overlap(&ce));
        assert_eq!(runtime_bend(&ce, 0), (200.0, 1200.0), "Halo CE keeps the authored bounds");
    }

    #[test]
    fn ranges_with_the_same_bounds_are_each_others_neighbors() {
        for game in OVERLAPPING_GAMES {
            let s = sound(game, &[(0.0, 100.0), (0.0, 100.0)]);
            assert!(ranges_overlap(&s), "{game:?}");
            assert_eq!(runtime_bend(&s, 0), (100.0, 0.0), "{game:?}: nothing is left at full level");
        }
    }

    #[test]
    fn a_range_is_kept_enclosing_or_nearest() {
        let s = sound(GameId::Halo3, &[(-1200.0, -100.0), (-200.0, 600.0), (1000.0, 2000.0)]);
        let at = |pitch: f32, previous: Option<u16>| choose_pitch_range(&s, pitch, previous).map(|(index, _)| index);
        // Ranges 0 and 1 share -200..-100, so neither holds -150 at full
        // level; the authored bounds decide, first in order.
        assert_eq!(at(-150.0, None), Some(0));
        assert_eq!(at(-150.0, Some(1)), Some(0), "the shared part keeps no range");
        assert_eq!(at(0.0, Some(1)), Some(1));
        assert_eq!(at(800.0, None), Some(1), "200 from both, the first wins");
        assert_eq!(at(5000.0, None), Some(2));
        // Ranges that touch: the prior one is kept on the shared bound.
        for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
            let s = sound(game, &[(-1200.0, 0.0), (0.0, 1200.0)]);
            assert_eq!(choose_pitch_range(&s, 0.0, Some(1)).map(|(i, _)| i), Some(1), "{game:?}");
            assert_eq!(choose_pitch_range(&s, 0.0, None).map(|(i, _)| i), Some(0), "{game:?}");
        }
    }

    #[test]
    fn playback_bend_bounds_do_not_pick_the_range() {
        let mut s = sound(GameId::Halo3, &[(0.0, 100.0), (100.0, 200.0)]);
        s.pitch_ranges[0].playback_bend_bounds = (0.0, 50.0);
        assert_eq!(choose_pitch_range(&s, 80.0, Some(0)).map(|(i, _)| i), Some(0));
    }

    #[test]
    fn an_overlapping_range_fades_with_equal_power() {
        let silent = |db: f32| (db - MINIMUM_RANGE_GAIN_DB).abs() < 1e-3;
        for game in OVERLAPPING_GAMES {
            let s = sound(game, &[(0.0, 1000.0), (600.0, 2000.0)]);
            assert_eq!(range_gain_db(&s, 0, 600.0), 0.0, "{game:?}");
            assert_eq!(range_gain_db(&s, 1, 1000.0), 0.0, "{game:?}");
            assert!(silent(range_gain_db(&s, 0, 1000.0)), "{game:?}");
            assert!(silent(range_gain_db(&s, 1, 600.0)), "{game:?}");
            // A quarter of the way in: sqrt(1/4), from the -64 dB floor.
            let floor = 10f32.powf(-64.0 / 20.0);
            let expected = 20.0 * (floor + (1.0 - floor) * 0.5).log10();
            assert!((range_gain_db(&s, 1, 700.0) - expected).abs() < 1e-3, "{game:?}");
            assert!((range_gain_db(&s, 0, 900.0) - expected).abs() < 1e-3, "{game:?}");
            // Outside the authored bounds nothing is left.
            assert!(silent(range_gain_db(&s, 0, 1500.0)), "{game:?}");
            assert!(is_active(&s, 0, 1000.0) && !is_active(&s, 0, 1001.0), "{game:?}");
        }
    }

    #[test]
    fn the_played_pitch_stays_inside_the_playback_bounds() {
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
            let mut s = sound(game, &[(-500.0, 500.0)]);
            assert_eq!(played_pitch(&s, 0, 900.0), 900.0, "{game:?}: zeros are no limit");
            s.pitch_ranges[0].playback_bend_bounds = (800.0, -200.0);
            assert_eq!(played_pitch(&s, 0, 900.0), 500.0, "{game:?}: held to the bend bounds too");
            assert_eq!(played_pitch(&s, 0, -900.0), -200.0, "{game:?}");
        }
        for game in [GameId::HaloCe, GameId::Halo2] {
            let mut s = sound(game, &[(-500.0, 500.0)]);
            s.pitch_ranges[0].playback_bend_bounds = (-200.0, 200.0);
            assert_eq!(played_pitch(&s, 0, 900.0), 900.0, "{game:?}");
        }
    }

    #[test]
    fn the_pitch_scale_moves_no_faster_than_the_maximum_bend() {
        for game in OVERLAPPING_GAMES {
            let mut s = sound(game, &[(0.0, 0.0)]);
            s.scale = SoundScale { pitch_modifier_cents: (-600, 600), present: true, ..SoundScale::default() };
            assert_eq!(slew_pitch_scale(&s, 0.0, 1.0, 0.1), 1.0, "{game:?}: no limit");
            // 600 cents a second over 1,200 cents: half the scale a second.
            s.playback.maximum_bend_per_second = 600.0;
            assert!((slew_pitch_scale(&s, 0.0, 1.0, 0.1) - 0.05).abs() < 1e-6, "{game:?}");
            assert!((slew_pitch_scale(&s, 1.0, 0.0, 0.1) - 0.95).abs() < 1e-6, "{game:?}");
            assert_eq!(slew_pitch_scale(&s, 0.98, 1.0, 0.1), 1.0, "{game:?}: never past the target");
        }
    }

    #[test]
    fn halo_ce_limits_the_channels_own_pitch() {
        let mut s = sound(GameId::HaloCe, &[(0.0, 0.0)]);
        assert_eq!(slew_halo1_cents(&s, 0.0, 500.0, 0.1), 500.0);
        // The stock ghost's 1.1: 165 cents a second.
        s.playback.maximum_bend_per_second = 1200.0 * 1.1f32.log2();
        let up = slew_halo1_cents(&s, 0.0, 500.0, 0.1);
        assert!(((up / 1200.0).exp2() - 1.1f32.powf(0.1)).abs() < 1e-6);
        let down = slew_halo1_cents(&s, 0.0, -500.0, 0.1);
        assert!(((down / 1200.0).exp2() - 1.1f32.powf(-0.1)).abs() < 1e-6);
    }
}
