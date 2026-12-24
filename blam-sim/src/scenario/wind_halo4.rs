//! The clock of the wind that moves decorators, from Halo 3 on
//! (`s_wind_definition::update`: Halo 3 0x1405C7600, ODST 0x140650A70, Reach
//! 0x14064D900, Halo 4 0x1406E8C20): the scroll of the gusts and the two
//! constants `wind_data` and `wind_data2`.

use super::level_wind::Wind;

/// The range every wind function is evaluated at (`xmm2` = 0.5,
/// `flt_141888C10`, before each call in Halo 4 M 0x1403C2830).
const WIND_RANGE: f32 = 0.5;

/// Units of the gusts' scroll to one turn of the texture: 20 bits.
const SCROLL_STEPS: f32 = 1_048_576.0;

/// The most seconds one step takes (Halo 4 0x140BED7A0; ODST-Sapien the
/// same).
const LONGEST_STEP: f64 = 1024.0;

/// The speed's scale before it feeds bend, oscillation and frequency:
/// ÷ 6.818182 ÷ 200 (Halo 4 M 0x1403C2957, 0x1403C2962).
fn wind_speed_input(speed: f32) -> f32 {
    speed / 6.818_182 / 200.0
}

fn eval(function: &Option<blam_tags::TagFunction>, input: f32) -> f32 {
    function.as_ref().map_or(0.0, |f| f.evaluate(input, WIND_RANGE))
}

/// How a game's `s_wind_definition::update` steps the gusts' scroll. The rest
/// of the update is the same in all of them: the time (`whole + frac/65536`)
/// feeds the direction (degrees) and the speed, the speed ÷ 6.818182 ÷ 200
/// feeds bend, oscillation and frequency, every function at range 0.5;
/// `wind_data = (scroll/2²⁰, 1/gust size, 0)`, `wind_data2 = (sin·bend,
/// cos·bend, oscillation, time)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindRule {
    /// Halo 3, ODST: `scroll += (sin, cos)·frequency·dt·2²⁰`.
    Halo3,
    /// Reach, Halo 4, Halo 2 Anniversary: `scroll = 2²⁰ − (sin,
    /// cos)·frequency·dt·2²⁰ + scroll`.
    Reach,
}

/// One per view. One step per drawn frame by the world's seconds since the
/// last one, 0 while the clock stands (Halo 3 0x1403BC020, Halo 4
/// 0x14044BBA4). Without a wind nothing is stepped and the last constants
/// stay, zero before the first wind (Halo 3 0x1407F42EC, ODST 0x14087E2C0).
/// A clock that ran back starts over.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WindClock {
    /// The world's moment of the last frame.
    time: f64,
    /// The wind's own time as the update keeps it: whole seconds and a
    /// 16-bit fraction (`(int)(frac + dt·65536)`, carried past 0x10000).
    whole: i32,
    frac: i32,
    scroll: [i32; 2],
    last: [[f32; 4]; 2],
}

impl WindClock {
    /// Step to `now` under `wind`, the wind at the camera
    /// ([`super::level_wind::LevelWind::at_camera`]): `wind_data`,
    /// `wind_data2`.
    pub fn step(&mut self, wind: Option<&Wind>, now: f64, rule: WindRule) -> [[f32; 4]; 2] {
        if !now.is_finite() {
            return self.last;
        }
        if now < self.time {
            *self = Self::default();
        }
        // The game adds up the time since the last frame, not since the last
        // wind: what passes without a wind is lost to it.
        let dt = (now - self.time).min(LONGEST_STEP) as f32;
        self.time = now;
        if let Some(wind) = wind {
            self.update(wind, dt, rule);
        }
        self.last
    }

    fn update(&mut self, wind: &Wind, dt: f32, rule: WindRule) {
        self.frac = (dt * 65536.0 + self.frac as f32) as i32;
        if self.frac > 0x10000 {
            self.whole += self.frac / 0x10000;
            self.frac %= 0x10000;
        }
        let time = self.frac as f32 * (1.0 / 65536.0) + self.whole as f32;
        let (sin, cos) = (eval(&wind.direction, time) * std::f32::consts::PI / 180.0).sin_cos();
        let speed = wind_speed_input(eval(&wind.speed, time));
        let bend = eval(&wind.bend, speed);
        let oscillation = eval(&wind.oscillation, speed);
        let frequency = eval(&wind.frequency, speed);
        for (scroll, along) in self.scroll.iter_mut().zip([sin, cos]) {
            let moved = along * frequency * dt * SCROLL_STEPS;
            *scroll = match rule {
                WindRule::Reach => ((SCROLL_STEPS - moved) + *scroll as f32) as i32 & 0xF_FFFF,
                WindRule::Halo3 => (moved + *scroll as f32) as i32 & 0xF_FFFF,
            };
        }
        let turn = 1.0 / SCROLL_STEPS;
        self.last = [
            [self.scroll[0] as f32 * turn, self.scroll[1] as f32 * turn, 1.0 / wind.gust_size, 0.0],
            [sin * bend, cos * bend, oscillation, time],
        ];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With no functions the wind holds still and its first constant carries
    /// 1/gust size; one step takes the frame's whole time, cut at 1,024 s.
    #[test]
    fn a_step_takes_the_frames_time() {
        let still = Wind::still(4.0);
        let mut clock = WindClock::default();
        let [data, data2] = clock.step(Some(&still), 1.0, WindRule::Reach);
        assert_eq!(data, [0.0, 0.0, 0.25, 0.0]);
        assert_eq!(data2, [0.0, 0.0, 0.0, 1.0]);
        let [_, data2] = clock.step(Some(&still), 1.25, WindRule::Reach);
        assert_eq!(data2[3], 1.25);
        for rule in [WindRule::Halo3, WindRule::Reach] {
            let [_, data2] = WindClock::default().step(Some(&still), 5000.0, rule);
            assert_eq!(data2[3], 1024.0);
        }
        // The speed feeds the rest ÷ 6.818182 ÷ 200: 1363.6364 → 1.
        assert!((wind_speed_input(1_363.636_4) - 1.0).abs() < 1e-4);
    }

    /// Without a wind the constants stay as the last wind left them, and the
    /// time that passes does not reach the wind.
    #[test]
    fn without_a_wind_the_constants_stay() {
        let still = Wind::still(4.0);
        let mut clock = WindClock::default();
        assert_eq!(clock.step(None, 1.0, WindRule::Halo3), [[0.0; 4]; 2], "before the first wind");
        let windy = clock.step(Some(&still), 2.0, WindRule::Halo3);
        assert_eq!(windy[1][3], 1.0);
        assert_eq!(clock.step(None, 10.0, WindRule::Halo3), windy);
        assert_eq!(clock.step(Some(&still), 10.5, WindRule::Halo3)[1][3], 1.5);
        // A clock that ran back starts over.
        assert_eq!(clock.step(None, 3.0, WindRule::Halo3), [[0.0; 4]; 2]);
    }

    /// A constant function of `value`.
    fn constant(value: f32) -> blam_tags::TagFunction {
        let mut bytes = vec![0x01, 0x20, 0x00, 0x00];
        bytes.extend_from_slice(&value.to_le_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
        bytes.extend_from_slice(&[0; 20]);
        blam_tags::TagFunction::parse(&bytes).unwrap()
    }

    /// Halo 3 scrolls the gusts along the wind (Sapien 0x1405C7600: `scroll +
    /// (sin, cos)·frequency·dt·2²⁰` at 0x1405C7784 .. 0x1405C77B6), Reach
    /// against it (Sapien 0x14064D900: `2²⁰ − (sin, cos)·frequency·dt·2²⁰ +
    /// scroll` at 0x14064DA90 .. 0x14064DAD8). A wind blowing at 0 degrees
    /// with a frequency of a quarter turns its `cos` row a quarter a second.
    #[test]
    fn halo_3_scrolls_the_gusts_along_the_wind_and_reach_against_it() {
        let mut wind = Wind::still(1.0);
        wind.direction = Some(constant(0.0));
        wind.frequency = Some(constant(0.25));
        for (rule, after_one, after_two) in [(WindRule::Halo3, 0.25, 0.5), (WindRule::Reach, 0.75, 0.5)] {
            let mut clock = WindClock::default();
            let [data, _] = clock.step(Some(&wind), 1.0, rule);
            assert_eq!(data[..2], [0.0, after_one], "{rule:?}");
            let [data, _] = clock.step(Some(&wind), 2.0, rule);
            assert_eq!(data[..2], [0.0, after_two], "{rule:?}");
        }
        let [reach, _] = WindClock::default().step(Some(&wind), 0.5, WindRule::Reach);
        assert_eq!(reach[1], 0.875, "Reach: an eighth of a turn back");
    }
}
