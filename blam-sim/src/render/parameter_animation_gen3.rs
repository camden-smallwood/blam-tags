//! A material's animated values and the clocks that drive them.

use crate::objects::object_functions::FunctionValues;
use blam_tags::tag_function::FunctionType;

/// Which part of a constant an animation writes, as `update_constants` does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gen3Animated {
    First,
    Second,
    ScaleUniform,
    Third,
    Fourth,
    Color,
    /// Which of a bitmap's images binds.
    Frame,
}

/// One of a shader's `animated parameters`.
#[derive(Debug)]
pub struct Gen3Animation {
    pub uniform: String,
    pub writes: Gen3Animated,
    pub function: blam_tags::TagFunction,
    pub input: String,
    pub range: String,
    pub period: f32,
    /// Which input names run on the clock, by game and shader.
    pub clock: Gen3Clock,
}

/// How `evaluate_function` reads an animated parameter's input when it names
/// the clock rather than an object function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Gen3Clock {
    /// Halo 3 (`evaluate_function`, March 2007 build): `unique_id` is time
    /// shifted by the object's index, so like objects run out of step.
    #[default]
    IndexShift,
    /// ODST (`sub_140946C30`): `unique_id` shifted by the object's index
    /// times 1.37317.
    ScaledIndexShift,
    /// An ODST screen shader (`sub_14096D0E0`): `time` and `render_time` are
    /// the clock as well.
    ScaledIndexScreen,
    /// Reach (MCC `sub_140816D50`, the 360's `evaluate_function`
    /// 0x826d8ce0): `unique_id` is the object's index times 1.37317, which
    /// only a periodic function adds to the clock; any other holds it still.
    PeriodicIndexShift,
}

impl Gen3Clock {
    /// Seconds `unique_id` runs ahead for the object of `owner`, or none if
    /// `input` is not a clock here. The game uses the object's datum index;
    /// the preview's owner (0 the opened object) stands in for it.
    pub fn phase(self, input: &str, owner: u16) -> Option<f32> {
        let owner = f32::from(owner);
        match (self, input) {
            (Self::IndexShift, "unique_id") => Some(owner),
            (
                Self::ScaledIndexShift | Self::ScaledIndexScreen | Self::PeriodicIndexShift,
                "unique_id",
            ) => Some(owner * 1.37317),
            (Self::ScaledIndexScreen, "time" | "render_time") => Some(0.0),
            _ => None,
        }
    }
}

impl Gen3Animation {
    /// `evaluate_function`: an object's named values, or else time around a
    /// period, which only a periodic function runs past 1.
    pub fn sample(
        &self,
        time: f32,
        owner: u16,
        values: Option<&FunctionValues>,
    ) -> (f32, f32) {
        // `object_get_function_value`: no name at all reads full, so a parameter
        // with an input and no range runs on its function's upper curve.
        let named = |name: &str| {
            if name.is_empty() {
                return 1.0;
            }
            values
                .and_then(|values| values.get(name))
                .copied()
                .unwrap_or(0.0)
        };
        let phase = self.clock.phase(&self.input, owner);
        if phase.is_none() && (!self.input.is_empty() || !self.range.is_empty()) {
            return (named(&self.input), named(&self.range));
        }
        let periodic = self.function.function_type() == FunctionType::Periodic;
        let input = match (self.clock, phase) {
            (Gen3Clock::PeriodicIndexShift, Some(phase))
                if self.input == "unique_id" && !periodic =>
            {
                phase
            }
            _ => (time + phase.unwrap_or(0.0)) / self.period,
        };
        if periodic {
            (input, 0.0)
        } else {
            (input.rem_euclid(1.0), 0.0)
        }
    }

    /// Write this into `value`, the constant as it stands.
    pub fn apply(
        &self,
        value: &mut [f32; 4],
        time: f32,
        owner: u16,
        values: Option<&FunctionValues>,
    ) {
        let (input, range) = self.sample(time, owner, values);
        if self.writes == Gen3Animated::Color {
            let color = self.function.evaluate_color(input, range);
            value[..3].copy_from_slice(&[color.red, color.green, color.blue]);
            return;
        }
        let output = self.function.evaluate(input, range);
        match self.writes {
            Gen3Animated::ScaleUniform => value[..2].fill(output),
            Gen3Animated::First => value[0] = output,
            Gen3Animated::Second => value[1] = output,
            Gen3Animated::Third => value[2] = output,
            Gen3Animated::Fourth => value[3] = output,
            // Written above; and a frame picks an image, no constant.
            Gen3Animated::Color | Gen3Animated::Frame => {}
        }
    }

    /// `render_method_submit_volatile_per_node`'s choice among `count` images.
    pub fn frame(
        &self,
        count: usize,
        time: f32,
        owner: u16,
        values: Option<&FunctionValues>,
    ) -> usize {
        // A bitmap with no images has only the first to name.
        if count == 0 {
            return 0;
        }
        let (input, range) = self.sample(time, owner, values);
        let frame = (self.function.evaluate(input, range) % count as f32).floor() as isize;
        frame.clamp(0, count as isize - 1) as usize
    }

    /// Whether this moves with no one touching the object: as [`Self::sample`]
    /// reads it, when it runs on the clock, because it names nothing or its
    /// input is one of the clock's names here. Reach's `unique_id` on a
    /// function that is not periodic is a fixed phase, which holds still.
    pub fn moves(&self) -> bool {
        if self.function.as_constant().is_some() {
            return false;
        }
        // The owner only shifts the phase; whether the input is a clock
        // does not depend on it.
        if self.clock.phase(&self.input, 0).is_some() {
            let periodic = self.function.function_type() == FunctionType::Periodic;
            return !(self.clock == Gen3Clock::PeriodicIndexShift && self.input == "unique_id" && !periodic);
        }
        self.input.is_empty() && self.range.is_empty()
    }
}

// ------------------------------------------------ the tree animation timer

/// Game ticks a second for the tree animation timer (`game_tick_rate()`,
/// MCC's 60 for Halo 3 and ODST).
const HALO3_TICK_RATE: f32 = crate::game::game_rules::MCC_TICK_RATE;

/// Halo 3's and ODST's `tree animation timer` extern at `time` seconds
/// (REACH-WIND): `frac(game_time_get() · game_tick_length() · 0.6)`,
/// worked out again only when the tick changes (MCC halo3_sapien
/// `0x14081BA07`, case 49; halo3.dll `0x180289057`; ODST sapien
/// `0x1408A5433`, case 48): a 0..1 saw that wraps every 1⅔ s, held for a
/// tick. Unfilled, the foliage's `g_tree_animation_coeff` stayed 0 and
/// the trees held still.
pub fn halo3_tree_animation_timer(time: f32) -> f32 {
    let ticks = (f64::from(time) * f64::from(HALO3_TICK_RATE)).floor();
    let scaled = (ticks as f32) * (1.0 / HALO3_TICK_RATE) * 0.6;
    scaled - scaled.floor()
}

/// Reach's `tree animation timer` extern at `time` seconds (REACH-WIND). MCC
/// Reach (haloreach.dll `0x18026268A`; Sapien's extern switch
/// `0x140B593D0`, case 29): `((N mod 0x19999) / 2¹⁶) · 0.625`, `N` the
/// render clock's 16.16 seconds (`+= (int)(dt·65536)` a frame, dll
/// `0x180285BFC` / Sapien `0x140B87330`, `dt` the frame's game time): a
/// 0..1 saw that wraps every 1.6 s. Here `N` is `time`'s (the game's
/// per-frame truncation drifts it by under 1/65536 s a frame).
pub fn reach_tree_animation_timer(time: f32) -> f32 {
    let n = ((f64::from(time) * 65536.0).floor() as i64).rem_euclid(1 << 32) as u32;
    (n % 0x19999) as f32 * (1.0 / 65536.0) * 0.625
}

#[cfg(test)]
mod tests {
    use crate::render::parameter_animation_gen3::*;

    /// A bitmap with no images names the first rather than clamping into an
    /// empty range, which panics.
    #[test]
    fn a_frame_among_no_images_is_the_first() {
        use blam_tags::tag_function::{FunctionEncoding, H2Function};
        let function = H2Function::new(FunctionType::Identity);
        let animation = Gen3Animation {
            uniform: String::new(),
            writes: Gen3Animated::Frame,
            function: blam_tags::TagFunction::parse_encoded(
                FunctionEncoding::H2,
                &function.to_bytes(),
            )
            .unwrap(),
            input: String::new(),
            range: String::new(),
            period: 1.0,
            clock: Gen3Clock::IndexShift,
        };
        assert_eq!(animation.frame(0, 0.5, 0, None), 0);
    }

    /// REACH-WIND: the `tree animation timer` is MCC Reach's
    /// `((N mod 0x19999) / 2¹⁶) · 0.625` of the 16.16 render clock, a saw
    /// that wraps every 104857/65536 s; Halo 3's is `frac(ticks/60 · 0.6)`.
    /// Control: the two games' saws differ.
    #[test]
    fn the_tree_animation_timer_is_the_games_saw() {
        let expect = |time: f32| {
            let n = (f64::from(time) * 65536.0).floor() as u64;
            (n % 104_857) as f32 / 65536.0 * 0.625
        };
        for time in [0.0f32, 0.25, 0.8, 1.3, 1.599, 1.6, 2.4, 37.75, 1000.0] {
            let got = reach_tree_animation_timer(time);
            assert!((got - expect(time)).abs() < 1e-6, "{time}: {got} against {}", expect(time));
            assert!((0.0..1.0).contains(&got), "{time}: {got}");
        }
        assert_eq!(reach_tree_animation_timer(0.0), 0.0);
        assert!((reach_tree_animation_timer(0.8) - 0.5).abs() < 1e-4, "half way at 0.8 s");
        // One period on: 104857 / 65536 s.
        let period = 104_857.0 / 65536.0;
        assert!((reach_tree_animation_timer(0.3 + period) - reach_tree_animation_timer(0.3)).abs() < 1e-4);
        // Control: Halo 3's timer is another saw (0.6 a second, per tick).
        let h3 = halo3_tree_animation_timer;
        assert!((h3(0.5) - 0.3).abs() < 1e-5 && (h3(1.0) - 0.6).abs() < 1e-5 && (h3(2.0) - 0.2).abs() < 1e-4);
        assert!((reach_tree_animation_timer(1.0) - h3(1.0)).abs() > 0.01, "the games' timers differ");
    }
}
