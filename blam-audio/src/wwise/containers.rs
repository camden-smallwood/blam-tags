//! Random and sequence container selection (`wwise-runtime.md` §1): the
//! generator, the random picker with its avoid window and shuffle bag, and
//! the sequence cursor. Histories are kept by the runtime per container
//! (global) or per container and emitter, as each definition says.

use std::collections::VecDeque;

use blam_tags::audio::wwise::hirc_records::{RandomMode, RandomSequenceContainer};

/// The C runtime generator the middleware draws from (`rand()`, 15 bits).
/// Seeded per runtime; the native seed is not measured, so sequences match
/// the game's picks only in their rules, not their draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rand(u32);

impl Rand {
    pub fn seeded(seed: u32) -> Self {
        Rand(seed)
    }

    /// `rand()`: `holdrand = holdrand × 214013 + 2531011`, bits 16–30.
    pub fn draw(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(214_013).wrapping_add(2_531_011);
        (self.0 >> 16) & 0x7fff
    }

    /// A value in `[min, max]` the way the action randomizer adds a range:
    /// `min + trunc(rand()/32767 × (max − min) + 0.5)` (`0x1413A75F0`).
    pub fn range_i(&mut self, min: i32, max: i32) -> i32 {
        if max <= min {
            return min;
        }
        let r = self.draw() as f64 / 32767.0;
        min.saturating_add((r * f64::from(max - min) + 0.5) as i32)
    }

    /// A float in `[min, max]`.
    pub fn range_f(&mut self, min: f32, max: f32) -> f32 {
        if max.partial_cmp(&min) != Some(std::cmp::Ordering::Greater) {
            return min;
        }
        min + (self.draw() as f32 / 32767.0) * (max - min)
    }
}

/// A random container's history: positions played in this shuffle cycle
/// and the recent positions the avoid window blocks, by playlist position.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RandomHistory {
    played: Vec<bool>,
    recent: VecDeque<usize>,
}

/// Pick a playlist position (`0x1413F73E0`, eligibility `0x1413F5E10`,
/// avoidance `0x1413F8120`, weighted draw `0x1413CC410`):
///
/// - normal mode excludes only the FIFO avoid window; shuffle also excludes
///   positions already played this cycle, resetting the played set when it
///   is exhausted but keeping the recent exclusions across the boundary;
/// - the window holds at most `N−1` positions; shuffle at least one for
///   `N > 1`; normal with zero avoidance may repeat at once;
/// - equal weights: `rand() % eligible`, counted in playlist order;
///   weighted (any entry not 50,000): `((rand() << 15) + rand()) % sum`,
///   the first eligible cumulative weight strictly above the ticket;
/// - empty and single-entry playlists bypass the picker.
pub fn pick_random(c: &RandomSequenceContainer, history: &mut RandomHistory, rng: &mut Rand) -> Option<usize> {
    let weight = |i: usize| c.playlist.get(i).map_or(0u64, |e| u64::try_from(e.weight).unwrap_or(0));
    pick_eligible(c.playlist.len(), weight, c.uses_weights(), c.avoid_repeat_count, c.random_mode == RandomMode::Shuffle, history, rng)
}

/// [`pick_random`]'s rules over `n` positions with the given weights: the
/// shared picker of random containers and of music playlists' random
/// groups (`music-runtime.md` "Playlist cursor": `0x14138AA80` picks over
/// eligible weights or eligible indices and `0x14138AFD0` updates the
/// history, with separate shuffle and repeat-avoidance bitsets: the same
/// eligibility as the random container's `0x1413F5E10`/`0x1413F8120`).
/// `weighted`: draw `((rand() << 15) + rand()) % sum` over the eligible
/// weights; otherwise `rand() % eligible`.
pub fn pick_eligible(n: usize, weight: impl Fn(usize) -> u64, weighted: bool, avoid_repeat_count: u16, shuffle: bool, history: &mut RandomHistory, rng: &mut Rand) -> Option<usize> {
    match n {
        0 => return None,
        1 => return Some(0),
        _ => {}
    }
    if history.played.len() != n {
        history.played = vec![false; n];
        history.recent.retain(|&i| i < n);
    }
    let mut window = usize::from(avoid_repeat_count).min(n - 1);
    if shuffle {
        window = window.max(1);
    }
    while history.recent.len() > window {
        history.recent.pop_front();
    }
    let eligible = |h: &RandomHistory, i: usize| !h.recent.contains(&i) && !(shuffle && h.played.get(i).copied().unwrap_or(false));
    if !(0..n).any(|i| eligible(&*history, i)) {
        // The cycle is exhausted: reset the bag, keep the recent window.
        history.played.iter_mut().for_each(|p| *p = false);
    }
    let candidates: Vec<usize> = (0..n).filter(|&i| eligible(&*history, i)).collect();
    if candidates.is_empty() {
        return None;
    }
    let chosen = (if weighted {
        let sum: u64 = candidates.iter().map(|&i| weight(i)).sum();
        if sum == 0 {
            candidates.first().copied()
        } else {
            let first = u64::from(rng.draw());
            let ticket = ((first << 15) + u64::from(rng.draw())) % sum;
            let mut cumulative = 0u64;
            candidates.iter().copied().find(|&i| {
                cumulative += weight(i);
                cumulative > ticket
            })
        }
    } else {
        let k = rng.draw() as usize % candidates.len();
        candidates.get(k).copied()
    })?;
    if let Some(p) = history.played.get_mut(chosen) {
        *p = true;
    }
    if window > 0 {
        history.recent.push_back(chosen);
        while history.recent.len() > window {
            history.recent.pop_front();
        }
    }
    Some(chosen)
}

/// A sequence container's cursor (`0x1413F7680`): it starts before the
/// first slot and walks forward; at the end it wraps to zero, or with
/// `restart backward` turns back without repeating the end slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SequenceCursor {
    index: i64,
    backward: bool,
}

impl Default for SequenceCursor {
    fn default() -> Self {
        SequenceCursor { index: -1, backward: false }
    }
}

/// The next sequence slot, and whether the step completed a pass (wrapped
/// or turned at the start). `None` for an empty playlist.
pub fn next_sequence(c: &RandomSequenceContainer, cursor: &mut SequenceCursor) -> Option<(usize, bool)> {
    let n = i64::try_from(c.playlist.len()).ok()?;
    if n == 0 {
        return None;
    }
    let mut wrapped = false;
    if cursor.backward {
        cursor.index -= 1;
        if cursor.index < 0 {
            // Turning forward from zero selects one.
            cursor.backward = false;
            cursor.index = if n > 1 { 1 } else { 0 };
            wrapped = true;
        }
    } else {
        cursor.index += 1;
        if cursor.index >= n {
            wrapped = true;
            if c.restart_backward && n > 1 {
                cursor.backward = true;
                cursor.index = n - 2;
            } else {
                cursor.index = 0;
            }
        }
    }
    usize::try_from(cursor.index).ok().map(|i| (i, wrapped))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wwise::test_graph::random_container;

    #[test]
    fn sequences_wrap_or_ping_pong() {
        let mut c = random_container(1, 0, &[10, 11, 12]);
        let mut cursor = SequenceCursor::default();
        let order: Vec<usize> = (0..6).filter_map(|_| next_sequence(&c, &mut cursor).map(|(i, _)| i)).collect();
        assert_eq!(order, vec![0, 1, 2, 0, 1, 2]);
        c.restart_backward = true;
        let mut cursor = SequenceCursor::default();
        let order: Vec<usize> = (0..9).filter_map(|_| next_sequence(&c, &mut cursor).map(|(i, _)| i)).collect();
        assert_eq!(order, vec![0, 1, 2, 1, 0, 1, 2, 1, 0]);
    }

    #[test]
    fn random_avoids_the_recent_window() {
        let mut c = random_container(1, 0, &[10, 11, 12, 13]);
        c.avoid_repeat_count = 1;
        let mut history = RandomHistory::default();
        let mut rng = Rand::seeded(7);
        let mut last = None;
        for _ in 0..64 {
            let pick = pick_random(&c, &mut history, &mut rng);
            assert!(pick.is_some());
            assert_ne!(pick, last, "an avoid window of one never repeats at once");
            last = pick;
        }
    }

    #[test]
    fn shuffle_plays_each_once_per_cycle() {
        let mut c = random_container(1, 0, &[10, 11, 12, 13, 14]);
        c.random_mode = RandomMode::Shuffle;
        let mut history = RandomHistory::default();
        let mut rng = Rand::seeded(3);
        let mut cycle: Vec<usize> = (0..5).filter_map(|_| pick_random(&c, &mut history, &mut rng)).collect();
        cycle.sort_unstable();
        assert_eq!(cycle, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn weights_follow_the_ticket() {
        // wwise-runtime.md §1: 100,000:25,000:25,000:25,000 picks the first
        // for tickets below 100,000.
        let mut c = random_container(1, 0, &[10, 11, 12, 13]);
        for (e, w) in c.playlist.iter_mut().zip([100_000, 25_000, 25_000, 25_000]) {
            e.weight = w;
        }
        assert!(c.uses_weights());
        let mut rng = Rand::seeded(1);
        let mut counts = [0u32; 4];
        for _ in 0..7_000 {
            let mut history = RandomHistory::default();
            if let Some(i) = pick_random(&c, &mut history, &mut rng) {
                counts[i] += 1;
            }
        }
        assert!(counts[0] > counts[1] * 3 && counts[0] > counts[2] * 3, "{counts:?}");
    }
}
