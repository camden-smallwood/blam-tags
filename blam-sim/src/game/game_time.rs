//! Game time: how many ticks a second the games' clocks count.

/// The authored rate, 30 a second: the rate every game's authored times
/// count in (`game_tick_rate_scalar` = rate / 30) and its animations play
/// at (no tag carries an animation rate, and the engine, and the JMA header
/// the extractor writes, is a fixed 30 Hz). Halo CE's game tick too
/// ([`HALO1_TICK_RATE`](crate::game::game_rules::HALO1_TICK_RATE)). It is
/// **not** Halo 4's MCC tick, which is 60
/// ([`HALO4_TICK_RATE`](crate::game::game_rules::HALO4_TICK_RATE)). Reach's
/// cloth and antennas tick at it \[inferred\]: Reach's rate is the run
/// time's (`sub_18005C338` reads `game_options.game_tick_rate`,
/// `ida_q_reach.md` §3) and MCC's value was not found; the antennas' fixed
/// step, 0.0333 a tick, is a 30th of a second.
pub const TICKS_PER_SECOND: f32 = 30.0;

/// The moment a still view holds, in seconds from the effects' start: past
/// the GL preview's pre-roll, so looping systems are in flight, and the same
/// for every load.
pub const STILL_TIME: f32 = 2.0;

#[cfg(any(test, feature = "test-support"))]
/// With `BABOON_TIMING_LOG=1`: the 20 slowest of `timed`, by name, under
/// `label`, and their total. Nothing otherwise.
pub fn timing_log(label: &str, timed: &mut [(String, std::time::Duration)]) {
    if std::env::var_os("BABOON_TIMING_LOG").is_none() {
        return;
    }
    let total: std::time::Duration = timed.iter().map(|(_, time)| *time).sum();
    timed.sort_by_key(|(_, time)| std::cmp::Reverse(*time));
    eprintln!("TIMING {label}: {} items, {:.3} ms in all; the slowest:", timed.len(), total.as_secs_f64() * 1000.0);
    for (name, time) in timed.iter().take(20) {
        eprintln!("TIMING {label}   {:.3} ms  {name}", time.as_secs_f64() * 1000.0);
    }
}
