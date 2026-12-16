//! Reach's antennas as they move: `antennas_update` (the 360's 0x82C932B0,
//! MCC's 0x140E52C90) springs each antenna's far end toward the line out of
//! its marker, once a game tick, under its point physics. The near end is the
//! marker itself; [`crate::objects::antennas::Antenna`] draws the curve between.

use crate::game::game_rules::MCC_TICK_RATE;
use crate::game::game_clock::SimClock;
use crate::game::game_clock::resume_point;
use crate::render::render_view::posed_on;
use crate::objects::antennas::Antenna;
use blam_tags::math::real_math::length;
use blam_tags::math::real_math::minus;
use blam_tags::math::real_math::plus;
use blam_tags::math::real_math::scaled;
use crate::physics::point_physics::PointPhysics;

/// The step `antennas_update` hands every antenna: MCC's `min(tick, 0.0333)`
/// (0x140E52D1B), a 60th of a second at MCC's 60 ticks a second
/// ([`MCC_TICK_RATE`], `ida_q2_tickrate.md`); the 360's, at its 30, was the
/// constant `flt_85251DE4`, 0.0333.
pub const STEP: f32 = if 1.0 / MCC_TICK_RATE < 0.0333 { 1.0 / MCC_TICK_RATE } else { 0.0333 };
/// The radius `antenna_update` (the 360's 0x82C93390) gives the far end's
/// `point_physics_update`.
pub const POINT_RADIUS: f32 = 0.02;
/// How far `antenna_update_attachment` (the 360's 0x82C93898) lets its marker
/// move along any axis in a tick before it carries both ends along.
pub const TELEPORT: f32 = 1.0;

/// What an antenna's tag gives its spring.
#[derive(Debug, Clone, Copy)]
pub struct AntennaSpring {
    /// `spring strength coefficient`: how much of the way to its rest the far
    /// end is pulled each tick.
    pub strength: f32,
    /// `runtime total length`.
    pub length: f32,
    /// Its `physics`, if it names one.
    pub physics: Option<PointPhysics>,
}

/// One antenna's two points as they stand: `point[0]` is the marker itself,
/// set afresh every tick, so only `point[1]`, the far end, is kept.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RunningAntenna {
    /// Where `antenna_update_attachment` last found the marker.
    pub attach: [f32; 3],
    pub far: [f32; 3],
    pub velocity: [f32; 3],
}

impl RunningAntenna {
    /// Both ends where the spring rests them. The game starts the far end
    /// straight up from the world's origin and lets it fall into place; that
    /// first transient is not something to reproduce. \[inferred\]
    pub fn at_rest(marker: [f32; 3], forward: [f32; 3], spring: &AntennaSpring) -> Self {
        Self {
            attach: marker,
            far: plus(marker, scaled(forward, spring.length)),
            velocity: [0.0; 3],
        }
    }

    /// One tick of `antenna_update`, with the marker at `marker` facing the
    /// unit `forward`.
    pub fn step(&mut self, marker: [f32; 3], forward: [f32; 3], spring: &AntennaSpring) {
        let moved = minus(marker, self.attach);
        if moved.iter().any(|axis| axis.abs() > TELEPORT) {
            self.far = plus(self.far, moved);
        }
        self.attach = marker;
        // `point[0]` is the marker; the rest its far end is pulled to is
        // the game's `global_up · length` swung onto the forward, which for a
        // unit forward is this.
        let rest = plus(marker, scaled(forward, spring.length));
        // `point[1]`.
        let mut place = self.far;
        if let Some(physics) = &spring.physics {
            // In air alone: a preview has no structure to collide with.
            physics.step(
                &mut place,
                &mut self.velocity,
                POINT_RADIUS,
                f32::NEG_INFINITY,
                STEP,
            );
        }
        // Held at its length from the near end, then eased toward its rest.
        let out = minus(place, marker);
        let distance = length(out);
        if distance > 0.0 {
            place = plus(marker, scaled(out, spring.length / distance));
        }
        place = plus(
            scaled(place, 1.0 - spring.strength),
            scaled(rest, spring.strength),
        );
        self.velocity = scaled(minus(place, self.far), 1.0 / STEP);
        self.far = place;
    }
}

/// What a slot keeps of its Reach antennas from frame to frame.
#[derive(Debug, Clone, Default)]
pub struct AntennaSprings {
    /// When it began, and the last time it was run to.
    pub start: f32,
    pub clock: SimClock,
    /// The ticks run since `start`.
    pub ticks: u64,
    pub running: Vec<Option<RunningAntenna>>,
}

impl AntennaSprings {
    /// Run the ticks up to `time`, and hand back where each antenna's far end
    /// is; none for one that is not Reach's.
    pub fn advance(
        &mut self,
        antennas: &[Antenna],
        bones: Option<&[[f32; 4]]>,
        time: f32,
        load: u64,
    ) -> Vec<Option<[f32; 3]>> {
        let marker_of = |antenna: &Antenna| antenna.marker(bones);
        if self.clock.needs_reset(time, load) {
            self.running = antennas
                .iter()
                .map(|antenna| {
                    let spring = antenna.spring()?;
                    let (marker, forward) = marker_of(antenna);
                    Some(RunningAntenna::at_rest(marker, forward, spring))
                })
                .collect();
            (self.start, self.ticks) = (time, 0);
        }
        // After a stall (a hidden pane, a long load) the springs pick up a
        // frame gap short of `time`, as every frame-advanced simulation does,
        // rather than stepping every tick of the gap in one frame.
        let last = self.clock.last().filter(|last| *last <= time).unwrap_or(time);
        let resume = resume_point(last, time, 0.0);
        let skipped = ((resume - self.start) * MCC_TICK_RATE).floor().max(0.0) as u64;
        self.ticks = self.ticks.max(skipped);
        self.clock.record(time);
        // `game_time > last_update_tick`: at most one step a tick.
        let due = ((time - self.start) * MCC_TICK_RATE).floor() as u64;
        while self.ticks < due {
            self.ticks += 1;
            for (antenna, running) in antennas.iter().zip(&mut self.running) {
                if let (Some(spring), Some(running)) = (antenna.spring(), running.as_mut()) {
                    let (marker, forward) = marker_of(antenna);
                    running.step(marker, forward, spring);
                }
            }
        }
        self.running
            .iter()
            .map(|running| running.map(|running| running.far))
            .collect()
    }
}

/// A marker's place and unit forward on `node`, where the pose puts them.
pub fn posed_marker(
    node: usize,
    position: [f32; 3],
    forward: [f32; 3],
    bones: Option<&[[f32; 4]]>,
) -> ([f32; 3], [f32; 3]) {
    let (place, forward) = posed_on(node, position, forward, bones);
    (
        place,
        blam_tags::math::real_math::unit_by_reciprocal_or_unchanged(forward),
    )
}

#[cfg(test)]
mod tests {
    use crate::objects::antennas::spring::*;

    /// `warthog_antenna_steel.point_physics`: steel, a little air friction.
    fn steel() -> PointPhysics {
        PointPhysics::new(7.7, false, false, 0.05, 0.0, 0.0)
    }

    fn warthog(physics: Option<PointPhysics>) -> AntennaSpring {
        AntennaSpring {
            strength: 0.1,
            length: 0.4,
            physics,
        }
    }

    fn settled(spring: &AntennaSpring, forward: [f32; 3], ticks: usize) -> [f32; 3] {
        let mut running = RunningAntenna::at_rest([0.0; 3], forward, spring);
        for _ in 0..ticks {
            running.step([0.0; 3], forward, spring);
        }
        running.far
    }

    /// `sim_antenna.py`'s 600 ticks: an antenna standing up stays straight,
    /// its length taking out what gravity does along it; one lying flat sags
    /// to where the spring holds the weight, some 6 degrees; without its
    /// physics it does not sag at all.
    #[test]
    fn an_antenna_stands_straight_and_one_lying_flat_sags_under_its_weight() {
        let up = settled(&warthog(Some(steel())), [0.0, 0.0, 1.0], 600);
        assert!(
            up[0].abs() < 1e-6 && up[1].abs() < 1e-6 && (up[2] - 0.4).abs() < 1e-5,
            "{up:?}"
        );
        let flat = settled(&warthog(Some(steel())), [1.0, 0.0, 0.0], 600);
        assert!(
            // MCC's step, a 60th of a second, sags it a quarter as far as
            // the 360's 0.0333 did (−0.041).
            (flat[0] - 0.39985).abs() < 2e-4
                && flat[1].abs() < 1e-6
                && (flat[2] + 0.010416).abs() < 5e-4,
            "{flat:?}"
        );
        let weightless = settled(&warthog(None), [1.0, 0.0, 0.0], 600);
        assert_eq!(weightless, [0.4, 0.0, 0.0]);
    }

    /// A marker that moves within a unit drags the far end through its spring;
    /// one that jumps past it takes both ends along.
    #[test]
    fn a_marker_that_jumps_takes_the_antenna_along() {
        let spring = warthog(None);
        let mut running = RunningAntenna::at_rest([0.0; 3], [0.0, 0.0, 1.0], &spring);
        running.step([0.5, 0.0, 0.0], [0.0, 0.0, 1.0], &spring);
        assert!(
            running.far[0] < 0.5 - 1e-3,
            "trailing behind: {:?}",
            running.far
        );
        let mut jumped = RunningAntenna::at_rest([0.0; 3], [0.0, 0.0, 1.0], &spring);
        jumped.step([2.0, 0.0, 0.0], [0.0, 0.0, 1.0], &spring);
        assert!(
            (jumped.far[0] - 2.0).abs() < 1e-6 && (jumped.far[2] - 0.4).abs() < 1e-6,
            "{:?}",
            jumped.far
        );
    }

    /// `antennas_update` runs at most once a tick, at MCC's rate, however
    /// many frames come between.
    #[test]
    fn an_antenna_steps_by_the_tick_whatever_the_frame_rate() {
        let ticks_over_a_second = |frames: usize| {
            let mut field = AntennaSprings::default();
            field.advance(&[], None, 10.0, 0);
            (1..=frames).for_each(|frame| {
                _ = field.advance(&[], None, 10.0 + frame as f32 / frames as f32, 0)
            });
            field.ticks
        };
        assert_eq!(ticks_over_a_second(60), MCC_TICK_RATE as u64);
        assert_eq!(ticks_over_a_second(240), MCC_TICK_RATE as u64);
    }
}
