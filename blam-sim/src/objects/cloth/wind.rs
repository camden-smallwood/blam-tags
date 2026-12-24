//! Cloth-specific wind in Halo 2 and Reach.

use crate::objects::cloth::links::away_from_pole;
use crate::objects::cloth::links::held_from_straight_up;
use crate::math::random_math::Random;
use blam_tags::math::real_math::checked_unit;
use blam_tags::math::real_math::rotate_about;
use crate::math::random_math::random_direction3d;

/// `cloth_update_wind` in Halo 2: its limit from straight up, and the ticks per
/// second that its clock counts in.
pub const HELD_WIND_POLE_ANGLE: f32 = 0.349_065_9;

pub const HELD_WIND_CLOCK: f32 = 30.0;

/// Halo 2 has no limit on a sheet that keeps coming apart; this one is ours.
pub const PULL_MOST_PASSES: usize = 64;

/// `real_vector3d_exclude_from_pole_by_angle`'s and the wind's own.
pub const WIND_POLE_ANGLE: f32 = 20.0 * std::f32::consts::PI / 180.0;

/// `rotate_vector_about_axis`.
pub fn turned_about(vector: [f32; 3], axis: [f32; 3], angle: f32) -> [f32; 3] {
    let (sin, cos) = angle.sin_cos();
    rotate_about(vector, axis, sin, cos)
}

/// Halo 2's `cloth_update_wind`, whose one wind wanders by other sums.
#[derive(Debug, Clone)]
pub struct HeldWind {
    pub direction: [f32; 3],
    pub scale: f32,
    pub random: Random,
}

impl Default for HeldWind {
    fn default() -> Self {
        Self {
            direction: [0.0; 3],
            scale: 0.1,
            random: Random(1),
        }
    }
}

impl HeldWind {
    #[allow(clippy::should_implement_trait, reason = "the engine wind's step, not an iterator")]
    pub fn next(&mut self) -> f32 {
        self.random.unit()
    }

    pub fn random_direction(&mut self) -> [f32; 3] {
        random_direction3d(|| self.next())
    }

    /// What the wind accelerates by this tick, before the cloth's own scale.
    pub fn step(&mut self, tick: f32) -> [f32; 3] {
        let t = tick * HELD_WIND_CLOCK;
        let turn = (t * 0.005).cos();
        let angle = self.next() * turn * turn * 0.15;
        if self.direction == [0.0; 3] {
            self.direction = self.random_direction();
        }
        let about = self.random_direction();
        self.direction = held_from_straight_up(
            turned_about(self.direction, about, angle),
            HELD_WIND_POLE_ANGLE,
        );
        let slow = (t * 0.0001).cos();
        let drift =
            (t * 0.001).cos() * (t * 0.0006).cos() * 0.01 * slow + (t * 0.005).sin() * 0.01 * slow;
        self.scale = (self.scale + drift * 0.3).clamp(-0.1, 0.1);
        let strength = (self.scale.abs() + 0.0075) * 0.4 * 0.2;
        self.direction.map(|axis| axis * strength)
    }
}

/// Reach's `cloth_update_wind` (the 360's 0x82C902A0, MCC's 0x140D98EF0):
/// one wind for every cloth, which moves on only when a new frame is drawn.
#[derive(Debug, Clone)]
pub struct FrameWind {
    pub direction: [f32; 3],
    pub scale: f32,
    pub random: Random,
    /// `c_render_globals::get_frame_index()` when it last moved.
    pub last_frame: u64,
}

impl Default for FrameWind {
    fn default() -> Self {
        Self {
            direction: [0.0; 3],
            scale: 0.0,
            random: Random(1),
            last_frame: 0,
        }
    }
}

/// Reach's least and greatest wind, either way.
pub const FRAME_WIND_LEAST: f32 = 0.05;

pub const FRAME_WIND_MOST: f32 = 0.2;

impl FrameWind {
    /// `real_random`: the upper half of the seed times the `f32` nearest
    /// 1/65535.
    #[allow(clippy::should_implement_trait, reason = "the engine wind's step, not an iterator")]
    pub fn next(&mut self) -> f32 {
        self.random.unit()
    }

    /// What the wind accelerates by, before the cloth's own scale. It moves
    /// only on a `frame` past the last it moved on; `t` is its clock,
    /// `game_time · game_tick_rate + (datum index & 0xFF) · 0.75`, ticks and
    /// rate together as both binaries have it.
    pub fn step(&mut self, frame: u64, t: f32) -> [f32; 3] {
        // Drawn once, and again only if it came out too short to turn.
        if self.direction == [0.0; 3] {
            let direction = random_direction3d(|| self.next());
            // Long enough from `NEARLY_ZERO` (1e-4) on, as `checked_unit` takes it.
            if let Some(direction) = checked_unit(direction) {
                self.direction = direction;
            }
        }
        if frame > self.last_frame {
            self.last_frame = frame;
            let turn = (t * 0.005).cos();
            let angle = self.next() * turn * turn * 0.15;
            // `random_direction3d` is taken to draw as Halo 3's does. [inferred]
            let about = random_direction3d(|| self.next());
            self.direction = turned_about(self.direction, about, angle);
            self.direction = away_from_pole([0.0, 0.0, 1.0], WIND_POLE_ANGLE, self.direction);
            let slow = (t * 0.0001).cos();
            let drift = 0.01 * (t * 0.005).sin() * slow
                + 0.01 * (t * 0.0006).cos() * (t * 0.001).cos() * slow;
            self.scale += drift;
            // Never stiller than its least: nothing at all counts as the other way.
            self.scale = if self.scale <= 0.0 {
                self.scale.min(-FRAME_WIND_LEAST)
            } else {
                self.scale.max(FRAME_WIND_LEAST)
            };
            self.scale = self.scale.clamp(-FRAME_WIND_MOST, FRAME_WIND_MOST);
        }
        self.direction.map(|axis| axis * self.scale.abs())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::math::real_math::dot;
    use crate::game::game_rules::MCC_TICK_RATE;

    /// Halo 2's `cloth_update_wind` (Sapien 0xA55120) holds its scale to
    /// ±0.1 and blows at `(|scale| + 0.0075) · 0.4 · 0.2` (0xA555BB..0xA555CB).
    #[test]
    fn the_halo_2_wind_stays_within_its_strength() {
        let mut wind = HeldWind::default();
        for tick in 0..5000 {
            let push = wind.step(tick as f32);
            assert!(dot(push, push).sqrt() <= (0.1 + 0.0075) * 0.4 * 0.2 + 1e-5);
        }
    }

    /// Reach's wind (`tag_test` 0x140D9932B..0x140D9936B) is never stiller
    /// than 0.05 nor stronger than 0.2.
    #[test]
    fn the_reach_wind_stays_between_its_least_and_most() {
        let mut wind = FrameWind::default();
        for frame in 1..5000 {
            let push = wind.step(frame, frame as f32 * MCC_TICK_RATE);
            let strength = dot(push, push).sqrt();
            assert!((FRAME_WIND_LEAST - 1e-3..=FRAME_WIND_MOST + 1e-3).contains(&strength), "{strength}");
        }
    }

    /// It moves once a drawn frame, however many ticks that frame runs.
    #[test]
    fn the_reach_wind_moves_only_on_a_new_frame() {
        let mut wind = FrameWind::default();
        let first = wind.step(1, 0.0);
        assert_eq!(wind.step(1, 30.0), first, "the same frame");
        assert_ne!(wind.step(2, 60.0), first);
    }
}
