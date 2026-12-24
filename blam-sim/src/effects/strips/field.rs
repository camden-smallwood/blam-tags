//! One running beam or contrail.

use blam_tags::math::real_math::BoundingSphere;

use crate::effects::effect_world::CarriedNow;
use crate::effects::particles::shader::{ParticleCorner, ParticleDraw};
use crate::effects::strips::contrail::{ContrailRun, RunningContrail};
use crate::effects::strips::geometry::{beam_bounds, beam_vertices, contrail_bounds, contrail_vertices};
use crate::effects::strips::load::{OWN_SEEDS, StripDefinition, StripKind, StripState};
use crate::game::game_clock::{TimeWrap, game_time_input};
use crate::math::random_math::indexed_seeds;

/// Where and when a strip runs: what its properties read besides its own
/// numbers.
#[derive(Clone, Copy)]
pub(in crate::effects) struct StripMoment<'a> {
    pub now: CarriedNow<'a>,
    /// How far its event is, 0 to 1; none while its event isn't running.
    pub progress: Option<f32>,
    /// `secondary location (beams)`: where a beam runs to, instead of its
    /// length.
    pub end: Option<[f32; 3]>,
}

impl StripMoment<'_> {
    /// Its location.
    pub(super) fn place(&self) -> [f32; 3] {
        let frame = &self.now.frame;
        [frame[9], frame[10], frame[11]]
    }

    pub(super) fn forward(&self) -> [f32; 3] {
        let frame = &self.now.frame;
        [frame[0], frame[1], frame[2]]
    }

    fn game_time(&self) -> f32 {
        game_time_input(TimeWrap::Fraction, self.now.time)
    }

    /// The states of a strip that runs; none while its event isn't running or
    /// its scale is nothing.
    pub(super) fn state(&self, seeds: [f32; OWN_SEEDS]) -> Option<StripState> {
        let [effect_a, effect_b] = self.now.scales.map(|scale| scale.or_zero());
        if effect_a <= 0.0 {
            return None;
        }
        Some(StripState { game_time: self.game_time(), age: self.progress?, seeds, effect_a, effect_b, ..Default::default() })
    }

    /// The states of a contrail that lets no profile go any more: what is left
    /// of it goes on aging.
    pub(super) fn rest(&self, seeds: [f32; OWN_SEEDS]) -> StripState {
        StripState { game_time: self.game_time(), age: 1.0, seeds, ..Default::default() }
    }
}

/// What a strip keeps from frame to frame: its own numbers and, for a
/// contrail, its profiles. A beam is worked out whole each time it is drawn.
#[derive(Debug, Clone)]
pub(in crate::effects) struct RunningStrip {
    seeds: [f32; OWN_SEEDS],
    contrail: RunningContrail,
}

impl RunningStrip {
    /// `seed` is the strip's alone, and always the same for the same strip.
    pub(in crate::effects) fn new(strip: &StripDefinition, seed: u32) -> Self {
        let mut seeds = indexed_seeds::<OWN_SEEDS>(seed as usize);
        seeds.iter_mut().skip(usize::from(strip.own_seeds)).for_each(|unread| *unread = 0.0);
        Self { seeds, contrail: RunningContrail::new(seed.wrapping_mul(977) | 1) }
    }

    /// Whether nothing of it is left to draw once it doesn't run.
    pub(in crate::effects) fn is_spent(&self) -> bool {
        self.contrail.profiles.is_empty()
    }

    /// Runs a contrail for `dt` seconds, up to `moment`; what it lays down
    /// keeps `tint` ([`ContrailRun::tint`]).
    pub(in crate::effects) fn step(&mut self, strip: &StripDefinition, moment: &StripMoment<'_>, tint: Option<[f32; 3]>, dt: f32) {
        let StripKind::Contrail(contrail) = &strip.kind else { return };
        let at = moment.place();
        let running = &mut self.contrail;
        running.locate(at, dt);
        match moment.state(self.seeds) {
            Some(state) => {
                let state = StripState { speed: running.speed, ..state };
                let run = ContrailRun { contrail, look: &strip.look, most_profiles: usize::from(strip.most_profiles), tint };
                running.pulse(run, &state, at, dt);
                running.update(contrail, &state, dt);
            }
            None => running.update(contrail, &moment.rest(self.seeds), dt),
        }
    }

    /// A sphere round it. A beam's is the one the game tests against the view,
    /// round its origin by its length (Halo 3 0x1406E9580, ODST 0x140776A50,
    /// Reach 0x14093B050); a contrail, which no game tests (ODST 0x140773170,
    /// Reach 0x1409325F0), has the one its profiles fill.
    pub(in crate::effects) fn bounds(&self, strip: &StripDefinition, moment: &StripMoment<'_>) -> BoundingSphere {
        match &strip.kind {
            StripKind::Beam(beam) => beam_bounds(beam, moment, self.seeds),
            StripKind::Contrail(contrail) => contrail_bounds(contrail, &self.contrail, moment, self.seeds),
        }
    }

    /// Its triangles, seen from `draw.view`.
    pub(in crate::effects) fn vertices(
        &self,
        strip: &StripDefinition,
        moment: &StripMoment<'_>,
        draw: &ParticleDraw<'_>,
        out: &mut Vec<ParticleCorner>,
    ) {
        match &strip.kind {
            StripKind::Beam(beam) => beam_vertices(beam, &strip.look, moment, self.seeds, draw, out),
            StripKind::Contrail(contrail) => contrail_vertices(contrail, &strip.look, &self.contrail, moment, self.seeds, draw, out),
        }
    }
}
