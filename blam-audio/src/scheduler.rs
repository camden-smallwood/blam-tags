//! World time → mix frames (spec §4.1 "Assign each world a mapping from
//! accepted simulation time to transport frames").
//!
//! A world's [`TimeMap`] holds an anchor: tick `anchor_tick` is mix frame
//! `anchor_frame`. A moment maps to
//! `anchor_frame + (tick − anchor_tick) · MIX_RATE / tick_rate`, computed
//! from the anchor every time in 128-bit fixed point (ticks in 1/65536ths,
//! the rate in millihertz), so no rounding error carries from batch to
//! batch and a 60 Hz tick is exactly 800 frames.
//!
//! The map re-anchors on a world's first batch, on a discontinuity (seek,
//! teleport, hitch, reload, resume), on a tick-rate change, and when the
//! control owner has fallen so far behind the mix that the batch's start
//! would already be in the past (a slip), or so far ahead that its events
//! would wait more than [`MAX_LEAD_FRAMES`]. On a re-anchor the batch's
//! `from` maps to `max(last mapped end, current frame + latency)` (a slip
//! ahead drops the old end): never before anything already scheduled, never
//! before the render can reach it. Events inside a batch keep their
//! spacing; nothing is burst-replayed.

use blam_sim::game::world_clock::{Discontinuity, Tick, TickTime};

use crate::MIX_RATE;

/// Fraction bits of the fixed-point tick.
const FRACTION_BITS: u32 = 16;
/// A batch that would start more than this far ahead of the mix re-anchors
/// (one second: the host has run on while the render stalled).
pub const MAX_LEAD_FRAMES: u64 = MIX_RATE as u64;

/// Why the map was re-anchored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Anchor {
    /// The world's first batch.
    First,
    /// The batch said so.
    Discontinuity(Discontinuity),
    /// The tick rate changed.
    RateChange,
    /// The batch would have started before the current frame.
    SlipBehind,
    /// The batch would have started too far ahead of the current frame.
    SlipAhead,
}

impl Anchor {
    pub fn label(self) -> &'static str {
        match self {
            Anchor::First => "first batch",
            Anchor::Discontinuity(Discontinuity::Start) => "discontinuity: start",
            Anchor::Discontinuity(Discontinuity::Seek) => "discontinuity: seek",
            Anchor::Discontinuity(Discontinuity::Teleport) => "discontinuity: teleport",
            Anchor::Discontinuity(Discontinuity::Hitch) => "discontinuity: hitch",
            Anchor::Discontinuity(Discontinuity::Reload) => "discontinuity: reload",
            Anchor::Discontinuity(Discontinuity::Resume) => "discontinuity: resume",
            Anchor::RateChange => "tick rate change",
            Anchor::SlipBehind => "control owner behind the mix",
            Anchor::SlipAhead => "control owner ahead of the mix",
        }
    }
}

/// See the module documentation.
#[derive(Debug, Clone, Default)]
pub struct TimeMap {
    anchored: bool,
    anchor_tick: u64,
    anchor_frame: u64,
    /// The tick rate in millihertz (60 Hz = 60 000).
    rate_millihertz: u64,
    /// The mapped end of the last batch.
    last_end: u64,
    /// How many times it re-anchored, by cause (for the snapshot).
    pub anchors: u64,
    pub slips: u64,
}

fn millihertz(rate: f32) -> u64 {
    if rate.is_finite() && rate > 0.0 { ((f64::from(rate) * 1000.0).round() as u64).max(1) } else { 30_000 }
}

impl TimeMap {
    pub fn new() -> Self {
        TimeMap::default()
    }

    pub fn is_anchored(&self) -> bool {
        self.anchored
    }

    pub fn anchor_frame(&self) -> u64 {
        self.anchor_frame
    }

    pub fn anchor_tick(&self) -> Tick {
        Tick(self.anchor_tick)
    }

    /// The mapped end of the last batch.
    pub fn last_end(&self) -> u64 {
        self.last_end
    }

    /// Mix frames one tick lasts, rounded down (800 at 60 Hz).
    pub fn frames_per_tick(&self) -> u64 {
        let rate = self.rate_millihertz.max(1);
        (u64::from(MIX_RATE) * 1000 / rate).max(1)
    }

    /// The mix frame of `t`, possibly before frame zero (a late event from
    /// before the anchor).
    pub fn map(&self, t: TickTime) -> i64 {
        let fraction = if t.fraction.is_finite() { f64::from(t.fraction).clamp(0.0, 1.0) } else { 0.0 };
        let fraction = (fraction * f64::from(1u32 << FRACTION_BITS)).round() as i128;
        let dt = ((i128::from(t.tick.0) - i128::from(self.anchor_tick)) << FRACTION_BITS) + fraction;
        let numerator = dt * i128::from(MIX_RATE) * 1000;
        let denominator = i128::from(self.rate_millihertz.max(1)) << FRACTION_BITS;
        let frames = numerator.div_euclid(denominator);
        let mapped = i128::from(self.anchor_frame) + frames;
        mapped.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    }

    /// Prepare to map a batch covering `[from, to)`: re-anchor if needed.
    /// `now` is the session's current mix frame, `latency` the frames ahead
    /// of it a fresh anchor lands. Returns why it re-anchored, if it did.
    pub fn begin_batch(&mut self, from: Tick, tick_rate: f32, discontinuity: Option<Discontinuity>, now: u64, latency: u64) -> Option<Anchor> {
        let rate = millihertz(tick_rate);
        let reason = if !self.anchored {
            Some(Anchor::First)
        } else if let Some(d) = discontinuity {
            Some(Anchor::Discontinuity(d))
        } else if rate != self.rate_millihertz {
            Some(Anchor::RateChange)
        } else {
            let start = self.map(TickTime::at(from));
            if start < now as i64 {
                Some(Anchor::SlipBehind)
            } else if start as u64 > now.saturating_add(latency).saturating_add(MAX_LEAD_FRAMES) {
                Some(Anchor::SlipAhead)
            } else {
                None
            }
        };
        if let Some(r) = reason {
            let floor = now.saturating_add(latency);
            if r == Anchor::SlipAhead {
                // Subsequent re-anchors must only fence against the new line.
                self.last_end = floor;
            }
            self.anchor_frame = self.last_end.max(floor);
            self.anchor_tick = from.0;
            self.rate_millihertz = rate;
            self.anchored = true;
            self.anchors += 1;
            if matches!(r, Anchor::SlipBehind | Anchor::SlipAhead) {
                self.slips += 1;
            }
        }
        reason
    }

    /// Record the batch's end `to` as the latest mapped end.
    pub fn end_batch(&mut self, to: Tick) {
        let end = self.map(TickTime::at(to)).max(0) as u64;
        self.last_end = self.last_end.max(end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sixty_hz_ticks_are_800_frames_and_continuous_across_batches() {
        let mut map = TimeMap::new();
        assert_eq!(map.begin_batch(Tick(10), 60.0, Some(Discontinuity::Start), 0, 2048), Some(Anchor::First));
        assert_eq!(map.map(TickTime::at(Tick(10))), 2048);
        assert_eq!(map.map(TickTime::at(Tick(11))), 2848);
        map.end_batch(Tick(12));
        // The next batch continues: no re-anchor, the same line.
        assert_eq!(map.begin_batch(Tick(12), 60.0, None, 1024, 2048), None);
        assert_eq!(map.map(TickTime::at(Tick(12))), 2048 + 1600);
        assert_eq!(map.map(TickTime::new(Tick(12), 0.5)), 2048 + 2000);
        assert_eq!(map.frames_per_tick(), 800);
    }

    #[test]
    fn thirty_hz_and_odd_rates_keep_no_drift() {
        let mut map = TimeMap::new();
        map.begin_batch(Tick(0), 30.0, None, 0, 0);
        assert_eq!(map.map(TickTime::at(Tick(30))), 48_000);
        // 29.97 Hz: tick 2997 is exactly 100 s.
        let mut odd = TimeMap::new();
        odd.begin_batch(Tick(0), 29.97, None, 0, 0);
        assert_eq!(odd.map(TickTime::at(Tick(2997))), 4_800_000);
    }

    #[test]
    fn a_discontinuity_re_anchors_after_what_was_scheduled() {
        let mut map = TimeMap::new();
        map.begin_batch(Tick(0), 60.0, None, 0, 2048);
        map.end_batch(Tick(10));
        let end = map.last_end();
        assert_eq!(end, 2048 + 8000);
        // A seek back to tick 0: it maps after the old end, not before.
        assert_eq!(map.begin_batch(Tick(0), 60.0, Some(Discontinuity::Seek), 3000, 2048), Some(Anchor::Discontinuity(Discontinuity::Seek)));
        assert_eq!(map.map(TickTime::at(Tick(0))), end as i64);
    }

    /// The 30 fps × 48 kHz fixture (research `authored-timing.md`): 1,600
    /// frames a frame; a loop over `[2, 6)` reaches frame 2 at 3,200 and
    /// again (one lap later) at 9,600; eleven targets mapped across
    /// irregular batch boundaries land exactly on `1600·k`.
    #[test]
    fn thirty_fps_targets_hold_under_irregular_updates() {
        let mut map = TimeMap::new();
        let mut now = 0u64;
        let mut seen = Vec::new();
        for (from, to) in [(0u64, 1u64), (1, 4), (4, 5), (5, 9), (9, 11)] {
            assert!(map.begin_batch(Tick(from), 30.0, None, now, 0).is_none_or(|a| a == Anchor::First));
            for t in from..to {
                seen.push(map.map(TickTime::at(Tick(t))));
            }
            map.end_batch(Tick(to));
            // The mix runs behind the batches, never past their start.
            now = (map.map(TickTime::at(Tick(from))).max(0) as u64).saturating_sub(1);
        }
        assert_eq!(seen, (0..11).map(|k| 1600 * k).collect::<Vec<i64>>());
        assert_eq!(map.frames_per_tick(), 1600);
        assert_eq!(map.map(TickTime::at(Tick(2))), 3200);
        assert_eq!(map.map(TickTime::at(Tick(6))), 9600);
    }

    /// The animation-sync fixture (research `animation-sync.md` item 17,
    /// `verify_animation_sync.py::timeline`): 30 frames/s at 48 kHz, so one
    /// frame is 1,600 samples. Seven sound rows sit on frames
    /// `[3, 0, 2, 2, 5, 1, 4]`; the clip plays six frames, then repeats
    /// `[2, 6)` once (generation 1, origin 4). A row fires when its frame is
    /// in the update's `[a, b)` (an empty step fires nothing). Frame 2 lands
    /// at sample 3,200 on the first pass and 9,600 on the second, and the
    /// `(sample, generation, row)` targets are the same under one-frame
    /// updates and under irregular ones (a half frame, a zero step, an update
    /// crossing the loop).
    #[test]
    fn animation_loop_targets_match_under_regular_and_irregular_updates() {
        const ROW_FRAMES: [u32; 7] = [3, 0, 2, 2, 5, 1, 4];
        // `(generation, origin, first, limit)`: clip time `t` plays clip frame
        // `t - origin` while `first <= t < limit`.
        const PASSES: [(u32, u32, f64, f64); 2] = [(0, 0, 0.0, 6.0), (1, 4, 6.0, 10.0)];
        let dispatch = |a: f64, b: f64| -> Vec<(u32, usize)> {
            let mut fired: Vec<(u32, usize)> = ROW_FRAMES
                .iter()
                .enumerate()
                .filter(|&(_, &f)| a <= f64::from(f) && f64::from(f) < b)
                .map(|(row, &f)| (f, row))
                .collect();
            fired.sort();
            fired
        };
        assert_eq!(dispatch(4.0, 5.0), vec![(4, 6)]);
        assert_eq!(dispatch(5.0, f64::from(f32::MAX)), vec![(5, 4)]);
        assert!(dispatch(2.0, 2.0).is_empty());
        assert_eq!(dispatch(2.0, 2.25), vec![(2, 2), (2, 3)]);

        let schedule = |edges: &[f64]| -> Vec<(i64, u32, usize)> {
            let mut map = TimeMap::new();
            let mut targets = Vec::new();
            for pair in edges.windows(2) {
                let (a, b) = (pair[0], pair[1]);
                let reason = map.begin_batch(Tick(a.floor() as u64), 30.0, None, 0, 0);
                assert!(reason.is_none_or(|r| r == Anchor::First), "{a}..{b} re-anchored: {reason:?}");
                for (generation, origin, first, limit) in PASSES {
                    let (lo, hi) = (a.max(first), b.min(limit));
                    if lo >= hi {
                        continue;
                    }
                    let origin_f = f64::from(origin);
                    for (frame, row) in dispatch(lo - origin_f, hi - origin_f) {
                        let at = map.map(TickTime::at(Tick(u64::from(origin + frame))));
                        targets.push((at, generation, row));
                    }
                }
                map.end_batch(Tick(b.ceil() as u64));
            }
            targets.sort();
            targets
        };
        let expected: Vec<(i64, u32, usize)> = vec![
            (0, 0, 1),
            (1600, 0, 5),
            (3200, 0, 2),
            (3200, 0, 3),
            (4800, 0, 0),
            (6400, 0, 6),
            (8000, 0, 4),
            (9600, 1, 2),
            (9600, 1, 3),
            (11200, 1, 0),
            (12800, 1, 6),
            (14400, 1, 4),
        ];
        let regular: Vec<f64> = (0..11).map(f64::from).collect();
        assert_eq!(schedule(regular.as_slice()), expected);
        let irregular = [0.0, 0.5, 2.0, 2.0, 4.75, 6.25, 9.0, 10.0];
        assert_eq!(schedule(irregular.as_slice()), expected);
    }

    #[test]
    fn a_stalled_owner_slips_instead_of_bursting() {
        let mut map = TimeMap::new();
        map.begin_batch(Tick(0), 60.0, None, 0, 2048);
        map.end_batch(Tick(1));
        // The mix ran a second ahead while no batch came.
        assert_eq!(map.begin_batch(Tick(1), 60.0, None, 48_000, 2048), Some(Anchor::SlipBehind));
        assert_eq!(map.map(TickTime::at(Tick(1))), 50_048);
        // Spacing inside the new line is kept.
        assert_eq!(map.map(TickTime::at(Tick(0))), 49_248);
    }

    #[test]
    fn a_slip_ahead_drops_the_old_end_for_the_next_reanchor() {
        let mut map = TimeMap::new();
        map.begin_batch(Tick(0), 30.0, None, 0, 2048);
        map.end_batch(Tick(90));

        assert_eq!(map.begin_batch(Tick(90), 30.0, None, 1024, 2048), Some(Anchor::SlipAhead));
        assert_eq!(map.map(TickTime::at(Tick(90))), 3072);
        map.end_batch(Tick(91));
        assert_eq!(map.last_end(), 4672);

        assert_eq!(map.begin_batch(Tick(0), 30.0, Some(Discontinuity::Seek), 2048, 2048), Some(Anchor::Discontinuity(Discontinuity::Seek)));
        assert_eq!(map.map(TickTime::at(Tick(0))), 4672);
    }
}
