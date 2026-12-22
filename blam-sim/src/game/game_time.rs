//! Game time: how many ticks a second the games' clocks count.

use crate::game::game_rules::{HALO1_TICK_RATE, MCC_TICK_RATE};

/// How a game's clock runs: [`GameRules::time`](crate::game::game_rules::GameRules::time).
#[derive(Clone, Copy, Debug)]
pub struct TimeRules {
    /// Ticks a second: Halo CE 30, the others 60 (addresses at
    /// [`HALO1_TICK_RATE`] and [`MCC_TICK_RATE`]).
    pub tick_rate: f32,
    /// The game's ticks to one authored 30 Hz tick, 1 or 2:
    /// `game_tick_rate_scalar`, the whole number `rate / 30` (Ares
    /// `game_time.cpp:711`, Reach `sub_18005CC0C`, Halo 4 `0x140458ED0`, Halo 2
    /// Anniversary `sub_1400C5950`).
    pub ticks_per_authored: f32,
}

impl TimeRules {
    pub const HALO1: Self = Self { tick_rate: HALO1_TICK_RATE, ticks_per_authored: 1.0 };
    pub const HALO2: Self = Self { tick_rate: MCC_TICK_RATE, ticks_per_authored: 2.0 };
    pub const HALO3: Self = Self::HALO2;
    pub const ODST: Self = Self::HALO3;
    pub const REACH: Self = Self::HALO3;
    pub const HALO4: Self = Self::HALO3;
    pub const H2A: Self = Self::HALO4;
    /// A game whose clock was not read runs at the authored rate.
    pub const PLAIN: Self = Self { tick_rate: AUTHORED_TICK_RATE, ticks_per_authored: 1.0 };
}

/// The authored rate, 30 a second: the rate every game's authored times
/// count in (`game_tick_rate_scalar` = rate / 30, Ares `game_time.cpp:711`;
/// Reach `sub_18005CB2C` turns authored seconds into ticks as
/// `round(s · 30) · (rate / 30)`) and its animations play at (no tag carries
/// an animation rate, and the engine, and the JMA header the extractor
/// writes, is a fixed 30 Hz). It is **not** a game tick rate: those are in
/// [`TimeRules`] (MCC's 60 for Halo 2, Halo 3, ODST, Reach, Halo 4 and Halo 2
/// Anniversary; Halo CE's 30).
pub const AUTHORED_TICK_RATE: f32 = 30.0;

/// The moment a still view holds, in seconds from the effects' start: past
/// the preview's pre-roll, so looping systems are in flight, and the same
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
