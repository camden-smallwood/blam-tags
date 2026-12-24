//! The clock a simulation steps by: how a frame's time becomes steps, and
//! where a simulation picks up after a stall, a scrub or a new load.
//!
//! The world's own clock is [`WorldClock`](crate::game::world_clock::WorldClock);
//! each family of effects keeps a [`SimClock`] beside its state and a
//! [`StepPolicy`] beside its rules.

/// One tick of the games from Halo 2 on, in seconds.
const TICK: f64 = 1.0 / 60.0;

/// The longest gap that is stepped through. A longer one is a stall (a hidden
/// pane, a long load) and is skipped, so that no frame simulates minutes.
const LONGEST_GAP: f64 = 1.0;

/// What a sum of tick lengths may be short of a whole tick by rounding, in
/// ticks.
const TICK_SLACK: f64 = 1e-4;

/// How a family turns frame time into steps (a constant beside the family).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StepPolicy {
    /// Once per rendered frame by its length, at most two ticks of 1/60 s; a longer gap runs as frames of 1/60 s, a gap over 1 s is
    /// skipped. Halo 2 on: particles, trails, widgets; Halo CE: `pctl`, wind, fog screen.
    ///
    /// The games advance these once per rendered frame, by that frame's time
    /// (`game_frame`, `effects_frame_advance`), which `game_time_update` holds
    /// to two ticks.
    PerFrame,
    /// Whole ticks of 1/`rate` s owed since the last step, at most `most` a frame (Halo CE effects, contrails, widgets: 30, 2).
    ///
    /// The part of a tick that is left stays owed: [`SimClock::last`] stands on
    /// the last tick, and `(time - last) * rate` is how far the frame is into
    /// the next one.
    OwedTicks { rate: f32, most: u32 },
}

/// A simulation's own time. All times are the world clock's (`f64`, never wrapped).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SimClock {
    /// Where the last step ended; `None` before the first frame.
    last: Option<f64>,
    /// The load it runs for. Compared rather than the length of what it runs:
    /// a list swapped for another of the same length starts again too.
    load: u64,
}

impl SimClock {
    /// Runs `step(end_time, dt)` as `policy` says. First call, time going back or another `load`: calls `reset` and starts `pre_roll`
    /// seconds before `time` (particles 6, Halo 2 contrails 4, flags 5, everything else 0). Returns whether anything ran.
    ///
    /// A `reset` counts as something that ran, also when no step follows it. A
    /// pre-roll is stepped through whole, whatever the policy's most; on any
    /// other frame what is owed beyond that is dropped, the latest is run. Of a
    /// stall only the last second is run, and of a tick family's the last
    /// `most` ticks. A `time` that is not a number runs nothing.
    pub fn advance(&mut self, time: f64, load: u64, policy: &StepPolicy, pre_roll: f32, reset: &mut dyn FnMut(), step: &mut dyn FnMut(f64, f32)) -> bool {
        if !time.is_finite() {
            return false;
        }
        let kept = self.last.filter(|&last| self.load == load && time >= last);
        self.load = load;
        let fresh = kept.is_none();
        let last = match kept {
            Some(last) => last,
            None => {
                reset();
                time - f64::from(pre_roll.max(0.0))
            }
        };
        let stepped = match *policy {
            StepPolicy::PerFrame => {
                let from = if fresh { last } else { last.max(time - LONGEST_GAP) };
                self.last = Some(time);
                per_frame(from, time, step)
            }
            StepPolicy::OwedTicks { rate, most } => {
                let rate = f64::from(rate.max(1.0));
                let owed = ((time - last) * rate + TICK_SLACK).floor().max(0.0);
                let run = if fresh { owed } else { owed.min(f64::from(most)) };
                // Ticks count from `last`, not from the end: the grid of the
                // ticks does not move when some of them are dropped.
                self.last = Some(last + owed / rate);
                let first = (owed - run) as u64 + 1;
                for tick in first..=owed as u64 {
                    step(last + tick as f64 / rate, (1.0 / rate) as f32);
                }
                run > 0.0
            }
        };
        fresh || stepped
    }

    /// Where it last ran to, `None` before its first frame.
    pub fn last(self) -> Option<f64> {
        self.last
    }
}

/// The steps from `from` to `time`: one of the gap's own length up to two
/// ticks, else frames of one tick, evened out so that the last ends at `time`.
fn per_frame(from: f64, time: f64, step: &mut dyn FnMut(f64, f32)) -> bool {
    let gap = time - from;
    if gap <= 0.0 {
        return false;
    }
    let ticks = gap / TICK;
    // A little over two ticks is a frame at 30 a second whose length wobbles,
    // not one that needs three steps.
    let count = if ticks <= 2.0 + TICK_SLACK { 1 } else { ticks.round() as u64 };
    let dt = gap / count as f64;
    for index in 1..count {
        step(from + dt * index as f64, dt as f32);
    }
    step(time, dt as f32);
    true
}

/// `game_time_get` at `time`, for the games from Halo 2 on: whole ticks of 1/60 s.
/// Reach Sapien 0x140418370 reads the count at +12 of the game time globals, which
/// 0x1404180F0 raises by one per game tick (from 0x1404C286E); the rate at +6 is the
/// options' (0x1404188FA), and `game_options_new` (0x1404BFAA0) puts 60 there
/// (0x14040BA70: the 60.0 at 0x1417FA874 over an interval of 1).
///
/// Ticks before 0, which a pre-roll runs through, count back from it and wrap.
pub fn game_tick_at(time: f64) -> u32 {
    (time / TICK + TICK_SLACK).floor() as i64 as u32
}

/// How a function input named `game time` counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeWrap {
    /// The fraction of the second, +12 of the clock: light volumes, tracers,
    /// trails and beams (Reach 0x1409656C0, 0x14092DF60; Halo 4 0x140A5C890,
    /// 0x140A5CD60).
    Fraction,
    /// Seconds, wrapped at 7,200 to -7,200, +24 of the clock: particles, screen
    /// effects, lens flares, cheap emitters, cheap lights, materials (Reach
    /// 0x1409293B0, 0x140B92DE0, 0x140B95CB0; Halo 4 0x1409B60E0, 0x140C2AC80).
    Seconds7200,
}

/// `game time` at `time`, as the clock the games step once per rendered frame
/// gives it (Reach 0x140B87330, the clock 0x145596FF8; Halo 4 0x140C769F0).
/// Worked out in `f64`, so that it does not coarsen as a level runs on.
pub fn game_time_input(wrap: TimeWrap, time: f64) -> f32 {
    if !time.is_finite() {
        return 0.0;
    }
    match wrap {
        // Rounding to `f32` may reach 1, which is the next second's 0.
        TimeWrap::Fraction => {
            let part = (time - time.floor()) as f32;
            if part < 1.0 { part } else { 0.0 }
        }
        TimeWrap::Seconds7200 => ((time + 7200.0).rem_euclid(14_400.0) - 7200.0) as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a call did: whether it reset, and the steps it ran.
    fn ran(clock: &mut SimClock, time: f64, load: u64, policy: StepPolicy, pre_roll: f32) -> (bool, Vec<(f64, f32)>) {
        let (mut reset, mut steps) = (false, Vec::new());
        let any = clock.advance(time, load, &policy, pre_roll, &mut || reset = true, &mut |end, dt| steps.push((end, dt)));
        assert_eq!(any, reset || !steps.is_empty());
        (reset, steps)
    }

    fn length(steps: &[(f64, f32)]) -> f32 {
        steps.iter().map(|(_, dt)| dt).sum()
    }

    /// A clock restarts before its first frame, when time goes back and for
    /// another load, and otherwise picks up where it was.
    #[test]
    fn a_clock_restarts_only_when_new_behind_or_for_another_load() {
        let mut clock = SimClock::default();
        let (reset, steps) = ran(&mut clock, 5.0, 1, StepPolicy::PerFrame, 4.0);
        assert!(reset, "never run");
        assert_eq!(steps.len(), 240, "the whole pre-roll, in ticks");
        assert!((length(&steps) - 4.0).abs() < 1e-3);
        assert_eq!(clock.last(), Some(5.0));
        assert_eq!(ran(&mut clock, 5.0, 1, StepPolicy::PerFrame, 4.0), (false, Vec::new()), "no time passed");
        assert!(ran(&mut clock, 4.9, 1, StepPolicy::PerFrame, 0.0).0, "time went back");
        assert!(ran(&mut clock, 5.0, 2, StepPolicy::PerFrame, 0.0).0, "another load");
        assert!(!ran(&mut clock, 5.1, 2, StepPolicy::PerFrame, 0.0).0, "it belongs to that load now");
        assert_eq!(ran(&mut clock, f64::NAN, 2, StepPolicy::PerFrame, 0.0), (false, Vec::new()));
        assert_eq!(clock.last(), Some(5.1));
    }

    /// A frame is one step of its own length up to two ticks; a longer gap runs
    /// as ticks that add up to it; of a stall only the last second runs.
    #[test]
    fn a_frame_is_one_step_a_longer_gap_is_many_and_a_stall_is_skipped() {
        let mut clock = SimClock::default();
        ran(&mut clock, 100.0, 1, StepPolicy::PerFrame, 0.0);
        let mut now = 100.0;
        for frame in [1.0 / 144.0, 1.0 / 60.0, 1.0 / 30.0, 0.033_33] {
            now += frame;
            let (_, steps) = ran(&mut clock, now, 1, StepPolicy::PerFrame, 0.0);
            assert_eq!(steps.len(), 1, "a frame of {frame}");
            assert!((f64::from(steps[0].1) - frame).abs() < 1e-6);
            assert_eq!(steps[0].0, now);
        }
        now += 0.5;
        let (_, steps) = ran(&mut clock, now, 1, StepPolicy::PerFrame, 0.0);
        assert_eq!(steps.len(), 30);
        assert!((length(&steps) - 0.5).abs() < 1e-4);
        assert_eq!(steps.last().map(|step| step.0), Some(now));
        now += 600.0;
        let (reset, steps) = ran(&mut clock, now, 1, StepPolicy::PerFrame, 6.0);
        assert!(!reset);
        assert_eq!(steps.len(), 60, "ten minutes behind");
    }

    /// Every tick has a number of its own, also where its time as a sum of
    /// sixtieths rounds down, and a frame within a tick has that tick's.
    #[test]
    fn game_ticks_count_sixty_a_second() {
        for tick in 0..10_000u32 {
            let time = f64::from(tick) / 60.0;
            assert_eq!(game_tick_at(time), tick);
            assert_eq!(game_tick_at(time + 1.0 / 120.0), tick);
        }
        assert_eq!(game_tick_at(-1.0 / 60.0), u32::MAX, "the tick before the first");
    }

    /// Halo CE's ticks: none on a frame shorter than one, never more than two,
    /// and the part of a tick left over is not lost.
    #[test]
    fn owed_ticks_keep_their_part_and_their_most() {
        let policy = StepPolicy::OwedTicks { rate: 30.0, most: 2 };
        let mut clock = SimClock::default();
        assert_eq!(ran(&mut clock, 1.0, 1, policy, 0.0), (true, Vec::new()));
        let mut count = 0;
        for frame in 1..=144 {
            count += ran(&mut clock, 1.0 + f64::from(frame) / 144.0, 1, policy, 0.0).1.len();
        }
        assert_eq!(count, 30, "one second, whatever the frame rate");
        let (_, steps) = ran(&mut clock, 2.0 + 10.5 / 30.0, 1, policy, 0.0);
        assert_eq!(steps.len(), 2, "ten ticks owed");
        assert!((steps[1].0 - (2.0 + 10.0 / 30.0)).abs() < 1e-3);
        let part = (2.0 + 10.5 / 30.0 - clock.last().unwrap_or(0.0)) * 30.0;
        assert!((part - 0.5).abs() < 1e-3, "half a tick into the next: {part}");
        let (_, steps) = ran(&mut clock, 9.0, 2, policy, 5.0);
        assert_eq!(steps.len(), 150, "a pre-roll is whole");
    }

    #[test]
    fn game_time_wraps_as_each_reader_counts_it() {
        assert!((game_time_input(TimeWrap::Fraction, 100_000.25) - 0.25).abs() < 1e-6);
        assert_eq!(game_time_input(TimeWrap::Fraction, 1.0 - 1e-12), 0.0);
        assert_eq!(game_time_input(TimeWrap::Seconds7200, 12.5), 12.5);
        assert_eq!(game_time_input(TimeWrap::Seconds7200, 7200.0), -7200.0);
        assert_eq!(game_time_input(TimeWrap::Seconds7200, 14_401.0), 1.0);
    }
}
