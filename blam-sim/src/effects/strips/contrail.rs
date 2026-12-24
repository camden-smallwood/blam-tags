//! A running contrail and its profiles.

use blam_tags::math::real_math::{dot, minus};

use crate::effects::strips::load::{
    ContrailDefinition, EPSILON, MOST_PULSED_EMISSION_RATE, PROFILE_SEEDS, StripLook, StripState,
};
use crate::math::random_math::{high24_over_2_24, lcg_step};

/// What a contrail steps by: its element of the tag.
#[derive(Clone, Copy)]
pub(super) struct ContrailRun<'a> {
    pub contrail: &'a ContrailDefinition,
    pub look: &'a StripLook,
    pub most_profiles: usize,
    /// The lightmap tint of the effect's lightprobe now, which each profile
    /// laid down keeps (Halo 3 Sapien 0x1406E2126, ODST 0x140771976; Reach
    /// 0x14092FFA3 and 0x140931390 store
    /// `effect_lightprobe_get_lightmap_tint_rgbe` 0x14092B0B0 into the new
    /// profile's +0x38). None: tinted as it is drawn.
    pub tint: Option<[f32; 3]>,
}

/// `c_contrail_profile`, and what its update keeps.
#[derive(Debug, Clone, Copy)]
pub(super) struct ContrailProfile {
    pub place: [f32; 3],
    velocity: [f32; 3],
    pub age: f32,
    lifespan: f32,
    pub length: f32,
    pub seeds: [f32; PROFILE_SEEDS],
    pub alpha: f32,
    /// [`ContrailRun::tint`] when it was laid down.
    pub tint: Option<[f32; 3]>,
    /// The end that follows the location, until a profile that stays takes its
    /// place.
    temporary: bool,
}

/// `c_contrail`.
#[derive(Debug, Clone, Default)]
pub(super) struct RunningContrail {
    /// Oldest first.
    pub profiles: Vec<ContrailProfile>,
    accumulator: f32,
    /// Where the last profile that stays was let go.
    previous: [f32; 3],
    length: f32,
    initialized: bool,
    /// Where it was at the last step, and how fast it moved in it.
    location: Option<[f32; 3]>,
    pub speed: f32,
    random: u32,
}

impl RunningContrail {
    pub(super) fn new(seed: u32) -> Self {
        Self { random: seed, ..Self::default() }
    }

    /// Moves it to `at`, which its speed goes by and its first profile stands
    /// on.
    pub(super) fn locate(&mut self, at: [f32; 3], dt: f32) {
        let last = self.location.replace(at);
        if last.is_none() {
            self.previous = at;
        }
        self.speed = last.map_or(0.0, |last| {
            let moved = minus(at, last);
            dot(moved, moved).sqrt() / dt
        });
    }

    fn next_seed(&mut self) -> f32 {
        self.random = lcg_step(self.random);
        high24_over_2_24(self.random)
    }

    /// `create_profile`.
    fn create(
        &mut self,
        run: ContrailRun<'_>,
        state: &StripState,
        temporary: bool,
        direction: [f32; 3],
        distance: f32,
    ) {
        if self
            .profiles
            .last()
            .is_some_and(|profile| profile.temporary)
        {
            self.profiles.pop();
        }
        if self.profiles.len() >= run.most_profiles {
            return;
        }
        let seeds: [f32; PROFILE_SEEDS] = std::array::from_fn(|_| self.next_seed());
        let place = std::array::from_fn(|axis| self.previous[axis] + direction[axis] * distance);
        let length = if self.initialized {
            distance + self.length
        } else {
            0.0
        };
        let lifespan = run.contrail.lifespan.scalar(&StripState {
            profile_seeds: seeds,
            ..*state
        });
        self.profiles.push(ContrailProfile {
            place,
            velocity: [0.0; 3],
            age: 0.0,
            lifespan,
            length,
            seeds,
            alpha: if run.contrail.opacity_from_a {
                state.effect_a
            } else {
                1.0
            },
            tint: run.tint,
            temporary,
        });
        if !temporary {
            self.initialized = true;
            self.previous = place;
            self.length = length;
        }
    }

    /// `extend`: origin fades need profiles at their ends.
    fn extend(
        &mut self,
        run: ContrailRun<'_>,
        state: &StripState,
        temporary: bool,
        direction: [f32; 3],
        by: f32,
    ) {
        let mut current = self.length;
        let last = self.length + by;
        if let (true, Some([inverse, cutoff])) = (self.initialized, run.look.origin_fade) {
            for boundary in [cutoff, cutoff + inverse.recip()] {
                if boundary > current + EPSILON && boundary < last - EPSILON {
                    self.create(run, state, false, direction, boundary - current);
                    current = boundary;
                }
            }
        }
        self.create(run, state, temporary, direction, last - current);
    }

    /// `c_contrail::pulse`.
    pub(super) fn pulse(&mut self, run: ContrailRun<'_>, state: &StripState, at: [f32; 3], dt: f32) {
        let moved = minus(at, self.previous);
        let total = dot(moved, moved).sqrt();
        // `normalize3d`: what is too short to have a direction has no length.
        let (total, direction) = if total < EPSILON {
            (0.0, [0.0; 3])
        } else {
            (total, moved.map(|axis| axis / total))
        };
        // `event_initialize_contrail_system` (Halo 3 X360 0x829F9BA0, Reach's
        // by name) pulses a new system once with no time and its flag set,
        // which `c_contrail::pulse` turns into a permanent profile where it
        // starts; `pulse_all` then pulses with the flag clear.
        if !self.initialized {
            self.extend(run, state, false, direction, total);
            return;
        }
        if total <= EPSILON {
            return;
        }
        let mut remaining = total;
        let rate = run.contrail.emission_rate.scalar(state);
        let rate = if run.look.own_terms {
            rate.min(MOST_PULSED_EMISSION_RATE)
        } else {
            rate
        };
        self.accumulator += rate * dt;
        if self.accumulator >= 1.0 {
            let each = total / self.accumulator;
            while self.accumulator >= 1.0 {
                // Full, `create` refuses every profile after, so the rest of
                // the count changes nothing. Halo 3 leaves the rate uncapped,
                // and a long step can owe more than an `f32` can count down
                // by ones.
                let full = self.profiles.len() >= run.most_profiles
                    && !self.profiles.last().is_some_and(|profile| profile.temporary);
                if full {
                    let skipped = self.accumulator.floor();
                    remaining -= each * skipped;
                    self.accumulator -= skipped;
                    break;
                }
                self.extend(run, state, false, direction, each);
                remaining -= each;
                self.accumulator -= 1.0;
            }
        }
        if remaining > EPSILON {
            self.extend(run, state, true, direction, remaining);
        }
    }

    /// `contrail_main`.
    pub(super) fn update(&mut self, contrail: &ContrailDefinition, state: &StripState, dt: f32) {
        self.profiles.retain_mut(|profile| {
            let state = StripState {
                profile_age: profile.age,
                profile_seeds: profile.seeds,
                ..*state
            };
            profile.age += dt / profile.lifespan.max(1e-4);
            if profile.age >= 1.0 {
                return false;
            }
            let acceleration = contrail.acceleration.vector(&state);
            for axis in 0..3 {
                profile.place[axis] += profile.velocity[axis] * dt;
                profile.velocity[axis] += acceleration[axis] * dt;
            }
            true
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::strips::load::MOST_PROFILES;
    use crate::effects::strips::tests::{contrail, look, reach_look};

    fn run<'a>(contrail: &'a ContrailDefinition, look: &'a StripLook) -> ContrailRun<'a> {
        ContrailRun { contrail, look, most_profiles: MOST_PROFILES, tint: None }
    }

    /// A new system's first pulse lays a permanent profile where it starts,
    /// so moving on extends from there instead of replacing it.
    #[test]
    fn a_new_contrail_is_anchored_where_it_starts() {
        let (contrail, look) = (contrail(20.0, 10.0), look(None));
        let state = StripState::default();
        let mut running = RunningContrail { previous: [2.0, 0.0, 0.0], ..Default::default() };
        running.pulse(run(&contrail, &look), &state, [2.0, 0.0, 0.0], 0.1);
        assert_eq!(running.profiles.len(), 1);
        assert!(!running.profiles[0].temporary, "the start is permanent");
        assert!(running.initialized);
        running.pulse(run(&contrail, &look), &state, [2.01, 0.0, 0.0], 0.001);
        assert_eq!(running.profiles[0].place, [2.0, 0.0, 0.0], "the start stays put");
        assert!(running.profiles.last().unwrap().temporary, "the far end is the tip");
    }

    #[test]
    fn a_contrail_left_where_it_stands_lays_down_nothing_after_its_start() {
        let (contrail, look) = (contrail(30.0, 1.0), look(None));
        let mut running = RunningContrail::default();
        let state = StripState::default();
        running.pulse(run(&contrail, &look), &state, [0.0; 3], 0.1);
        let first = running.profiles.len();
        assert!(first > 0);
        for _ in 0..10 {
            running.pulse(run(&contrail, &look), &state, [0.0; 3], 0.1);
        }
        assert_eq!(running.profiles.len(), first);
    }

    /// `normalize3d`: a move under `k_real_epsilon` has no direction, and no
    /// length.
    #[test]
    fn a_move_under_the_epsilon_is_no_move() {
        let (contrail, look) = (contrail(100.0, 10.0), look(None));
        let state = StripState::default();
        let mut running = RunningContrail::default();
        running.pulse(run(&contrail, &look), &state, [0.0; 3], 0.1);
        let started = running.profiles.len();
        running.pulse(run(&contrail, &look), &state, [0.00005, 0.0, 0.0], 0.1);
        assert_eq!(running.profiles.len(), started, "too little to have a direction");
        running.pulse(run(&contrail, &look), &state, [0.0002, 0.0, 0.0], 0.1);
        assert!(running.profiles.len() > started, "and this is enough");
    }

    #[test]
    fn moving_lays_profiles_along_the_way_and_the_tip_is_replaced() {
        let (contrail, look) = (contrail(20.0, 10.0), look(None));
        let mut running = RunningContrail { initialized: true, ..Default::default() };
        let state = StripState::default();
        running.pulse(run(&contrail, &look), &state, [1.0, 0.0, 0.0], 0.1);
        assert_eq!(running.profiles.len(), 2, "two laid, none left over for a tip");
        assert!((running.profiles[1].place[0] - 1.0).abs() < 1e-5);
        assert!((running.length - 1.0).abs() < 1e-5);
        running.pulse(run(&contrail, &look), &state, [1.5, 0.0, 0.0], 0.025);
        assert_eq!(running.profiles.len(), 3);
        assert!(running.profiles[2].temporary);
        running.pulse(run(&contrail, &look), &state, [1.75, 0.0, 0.0], 0.0125);
        assert_eq!(running.profiles.len(), 3, "the tip moved rather than grew");
        assert!((running.profiles[2].place[0] - 1.75).abs() < 1e-5);
    }

    /// `extend`: an origin fade from 0.25 over 0.5 gets permanent profiles at
    /// 0.25 and 0.75, then the tip.
    #[test]
    fn a_fade_gets_profiles_at_both_its_ends() {
        let (contrail, look) = (contrail(0.0, 10.0), look(Some([2.0, 0.25])));
        let mut running = RunningContrail { initialized: true, ..Default::default() };
        running.pulse(run(&contrail, &look), &StripState::default(), [1.0, 0.0, 0.0], 0.1);
        let lengths: Vec<f32> = running.profiles.iter().map(|profile| profile.length).collect();
        assert_eq!(lengths, [0.25, 0.75, 1.0]);
    }

    /// `c_contrail::pulse` holds Reach's emission rate to 100000; Halo 3's
    /// is uncapped.
    #[test]
    fn reach_holds_a_contrails_emission_rate_down() {
        let contrail = contrail(1.0e6, 10.0);
        let state = StripState::default();
        let pulsed = |look: &StripLook| {
            let mut running = RunningContrail { initialized: true, ..Default::default() };
            running.pulse(run(&contrail, look), &state, [1.0, 0.0, 0.0], 5.0e-6);
            running
        };
        let reach = pulsed(&reach_look(None));
        assert!((reach.accumulator - 0.5).abs() < 1e-4, "{}", reach.accumulator);
        assert_eq!(reach.profiles.len(), 1, "only the tip");
        let halo3 = pulsed(&look(None));
        assert!(halo3.accumulator < 1.0, "Halo 3's laid five, and has what is left");
        assert_eq!(halo3.profiles.len(), 5);
    }

    /// Halo 3 leaves the emission rate uncapped, so a long step can owe more
    /// profiles than an `f32` counts down by ones: the count stops once the
    /// contrail is full, as every profile after would be refused.
    #[test]
    fn an_uncapped_rate_over_a_long_step_stops_once_the_contrail_is_full() {
        let (contrail, look) = (contrail(1.0e9, 10.0), look(None));
        let mut running = RunningContrail { initialized: true, ..Default::default() };
        running.pulse(run(&contrail, &look), &StripState::default(), [1.0, 0.0, 0.0], 1.0);
        assert_eq!(running.profiles.len(), MOST_PROFILES);
        assert!(running.accumulator < 1.0, "{}", running.accumulator);
    }

    /// `contrail_main`: a profile goes at the end of its lifespan.
    #[test]
    fn profiles_age_out() {
        let (contrail, look) = (contrail(10.0, 0.5), look(None));
        let mut running = RunningContrail { initialized: true, ..Default::default() };
        let state = StripState::default();
        running.pulse(run(&contrail, &look), &state, [1.0, 0.0, 0.0], 0.1);
        assert!(!running.profiles.is_empty());
        running.update(&contrail, &state, 0.25);
        assert!(!running.profiles.is_empty());
        running.update(&contrail, &state, 0.25);
        assert!(running.profiles.is_empty());
    }
}
