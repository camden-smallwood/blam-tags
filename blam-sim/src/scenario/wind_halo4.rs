//! A `.wind` tag as `s_wind_definition::update` reads it and the clock the
//! decorators' wind steps (Halo 4 M `0x1403C2830`, Reach `0x18077EC2C`;
//! Ares `s_wind_definition::update` for Halo 3 / ODST, [`WindRule`]): the
//! gust scroll and `wind_data`, `wind_data2`.

/// A `.wind` tag as the update reads it (+0 direction, +20 speed, +40 bend,
/// +60 oscillation, +80 frequency, +100 gust size, +116 the gust bitmap).
#[derive(Debug, Clone, Default)]
pub struct H4Wind {
    pub direction: Option<blam_tags::TagFunction>,
    pub speed: Option<blam_tags::TagFunction>,
    pub bend: Option<blam_tags::TagFunction>,
    pub oscillation: Option<blam_tags::TagFunction>,
    pub frequency: Option<blam_tags::TagFunction>,
    pub gust_size: f32,
    pub gust_bitmap: Option<String>,
}

impl H4Wind {
    pub fn read(tag: &blam_tags::TagFile) -> Self {
        let root = tag.root();
        let function = |name: &str| root.descend(name).and_then(|holder| crate::math::function_definitions::tag_function_at(&holder, "Mapping"));
        H4Wind {
            direction: function("direction"),
            speed: function("speed"),
            bend: function("bend"),
            oscillation: function("oscillation"),
            frequency: function("frequency"),
            gust_size: root.read_real("gust size").unwrap_or(0.0),
            gust_bitmap: root.read_tag_ref_path("gust noise bitmap").map(|p| p.trim().to_owned()).filter(|p| !p.is_empty()),
        }
    }

    fn eval(function: &Option<blam_tags::TagFunction>, input: f32) -> f32 {
        function.as_ref().map_or(0.0, |f| f.evaluate(input, WIND_RANGE))
    }
}

/// The range every wind function is evaluated at (`xmm2` = 0.5,
/// `flt_141888C10`, before each call in M `0x1403C2830`).
pub const WIND_RANGE: f32 = 0.5;

/// The speed's scale before it feeds bend, oscillation and frequency: ÷
/// 6.818182 ÷ 200 (M `0x1403C2957`, `0x1403C2962`).
pub fn wind_speed_input(speed: f32) -> f32 {
    speed / 6.818_182 / 200.0
}

/// The preview's wind step (the game's is its frame time).
pub const WIND_STEP: f32 = 1.0 / 30.0;

/// How a game's `s_wind_definition::update` steps the gust scroll. The rest
/// of the update is the same in Halo 3, ODST, Reach and Halo 4: the time
/// (`whole + frac16/65536`) feeds the direction (degrees) and speed, the
/// speed ÷ 6.818182 ÷ 200 feeds bend, oscillation and frequency, every
/// function at range 0.5; `wind_data = (scroll/2²⁰, 1/gust size, 0)`,
/// `wind_data2 = (sin·bend, cos·bend, oscillation, time)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WindRule {
    /// Halo 3 / ODST (`halo3.dll` M `0x1806008F8`, read by H3-DECO; Ares'
    /// `s_wind_definition::update`): `scroll += (sin, cos)·frequency·dt·2²⁰`,
    /// `dt` unclamped.
    Halo3,
    /// Reach (`haloreach.dll` M `0x18077EC2C`) and Halo 4 (M `0x1403C2830`):
    /// `scroll = 2²⁰ − (sin, cos)·frequency·dt·2²⁰ + scroll`, `dt` cut at
    /// 1024 s.
    #[default]
    Reach,
}

/// How far back a wind clock replays to reach a moment, seconds: a clock
/// started at a later moment (a still at `BABOON_LEVEL_TIME`, a second
/// view) steps from 0 as the game's would have, up to an hour of it.
const WIND_REPLAY: f32 = 3600.0;

/// `s_wind_values` (module doc): the clock and the two 20-bit scrolls.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct H4WindClock {
    /// The preview's moment the clock has stepped to.
    pub time: f32,
    /// The wind's own time as the update keeps it: whole seconds and a
    /// 16-bit fraction (`(int)(frac + dt·65536)`, carried past 0x10000).
    whole: i32,
    frac: i32,
    pub scroll: [i32; 2],
    /// The last update's `(sin, cos)` of the direction, bend, oscillation.
    last: [f32; 4],
}

impl H4WindClock {
    /// Step on to `time` (a clock that ran back starts over).
    #[cfg(test)]
    pub fn advance(&mut self, wind: &H4Wind, time: f32) {
        self.advance_by(wind, time, WindRule::Reach);
    }

    /// [`Self::advance`] by `rule`.
    pub fn advance_by(&mut self, wind: &H4Wind, time: f32, rule: WindRule) {
        if time < self.time {
            *self = Self::default();
        }
        let from = crate::game::game_clock::resume_point(self.time, time, WIND_REPLAY);
        if from > self.time {
            // Past the replay: the wind's time jumps with the clock.
            self.time = from;
            self.whole = from.floor() as i32;
            self.frac = ((from - from.floor()) * 65536.0) as i32;
        }
        while self.time + WIND_STEP <= time {
            self.step_by(wind, WIND_STEP, rule);
        }
    }

    /// One update of `dt` (M `0x1403C2830`).
    #[cfg(test)]
    pub fn step(&mut self, wind: &H4Wind, dt: f32) {
        self.step_by(wind, dt, WindRule::Reach);
    }

    /// The wind's time: `whole + frac / 65536`.
    fn wind_time(&self) -> f32 {
        self.frac as f32 * (1.0 / 65536.0) + self.whole as f32
    }

    /// One update of `dt` by `rule` (Reach `0x18077EC2C`, Sapien
    /// `0x14064D900`; Ares `s_wind_definition::update` for Halo 3).
    pub fn step_by(&mut self, wind: &H4Wind, dt: f32, rule: WindRule) {
        self.time += dt;
        let dt = if rule == WindRule::Reach { dt.min(1024.0) } else { dt };
        self.frac = (dt * 65536.0 + self.frac as f32) as i32;
        if self.frac > 0x10000 {
            self.whole += self.frac / 0x10000;
            self.frac %= 0x10000;
        }
        let time = self.wind_time();
        let (sin, cos) = (H4Wind::eval(&wind.direction, time) * std::f32::consts::PI / 180.0).sin_cos();
        let speed = wind_speed_input(H4Wind::eval(&wind.speed, time));
        let bend = H4Wind::eval(&wind.bend, speed);
        let oscillation = H4Wind::eval(&wind.oscillation, speed);
        let frequency = H4Wind::eval(&wind.frequency, speed);
        const STEPS: f32 = 1_048_576.0;
        for (scroll, along) in self.scroll.iter_mut().zip([sin, cos]) {
            let moved = along * frequency * dt * STEPS;
            *scroll = match rule {
                WindRule::Reach => ((STEPS - moved) + *scroll as f32) as i32 & 0xF_FFFF,
                WindRule::Halo3 => (moved + *scroll as f32) as i32 & 0xF_FFFF,
            };
        }
        self.last = [sin, cos, bend, oscillation];
    }

    /// `wind_data`, `wind_data2`.
    pub fn constants(&self, wind: &H4Wind) -> [[f32; 4]; 2] {
        let [sin, cos, bend, oscillation] = self.last;
        let steps = 1.0 / 1_048_576.0;
        [[self.scroll[0] as f32 * steps, self.scroll[1] as f32 * steps, 1.0 / wind.gust_size, 0.0], [sin * bend, cos * bend, oscillation, self.wind_time()]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The wind's clock: with no functions it holds still and its first
    /// constant carries `1/gust size`; the time steps to the view's and a
    /// step is cut at 1024 s.
    #[test]
    fn the_wind_scrolls_against_its_direction() {
        let still = H4Wind { gust_size: 4.0, ..H4Wind::default() };
        let mut clock = H4WindClock::default();
        clock.advance(&still, 1.0);
        let [data, data2] = clock.constants(&still);
        assert_eq!((data[0], data[1], data[2]), (0.0, 0.0, 0.25));
        assert_eq!((data2[0], data2[1], data2[2]), (0.0, 0.0, 0.0));
        assert!((data2[3] - 1.0).abs() < 0.04, "t: whole steps to 1 s");
        // A step past 1024 s is cut to 1024 (`update`'s clamp).
        let mut long = H4WindClock::default();
        long.step(&still, 5000.0);
        assert_eq!(long.constants(&still)[1][3], 1024.0, "the wind's time");
        // The speed feeds the rest ÷ 6.818182 ÷ 200: 1363.6364 → 1.
        assert!((wind_speed_input(1_363.636_4) - 1.0).abs() < 1e-4);
        assert_ne!(wind_speed_input(1.0), 1.0);
    }
}
