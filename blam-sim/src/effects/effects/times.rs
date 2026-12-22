//! When the events of one run of an effect begin and end, and the seed that
//! decides it.

use crate::effects::effects::definition::{EffectDefinition, EffectSetup};
use crate::effects::effects::rolls::{EffectDraws, Halo1Stop, RolledPass, Rolls};
use crate::game::game_rules::GameRules;
use crate::math::random_math::Random;
use crate::objects::object_placement::ObjectIndex;
use blam_tags::game::GameId;
use std::sync::Arc;

/// `effect_compute_event_runtime_data`'s shortest duration from Halo 3 on, a
/// tick.
pub const ONE_TICK: f32 = 1.0 / 60.0;

/// When each event of one run begins and ends. A pure function of the seed, so
/// a run can be looked at at any time. Times are seconds since the effect was
/// made.
#[derive(Debug, Clone)]
pub struct EffectTimes {
    rolls: Arc<Rolls>,
}

impl EffectTimes {
    /// Of a run that plays its events once, as an event, a part of another
    /// effect or a hand starts it. Without the draw for a part's origin moved
    /// away from geometry, which only the tag of a running effect tells.
    pub fn of(effect: &EffectDefinition, seed: u32) -> Self {
        Self::once(&Arc::new(EffectDraws::of(effect, &EffectSetup::default())), seed)
    }

    /// The same, of `draws` that every run of the effect shares.
    pub(super) fn once(draws: &Arc<EffectDraws>, seed: u32) -> Self {
        Self { rolls: Arc::new(Rolls::new(Arc::clone(draws), seed, false, Halo1Stop::default())) }
    }

    /// Of a run that goes on until it is stopped: an attachment's, or one the
    /// scenario places (`effect_new_looping`). `marked`: in Halo CE, one that
    /// went past its loop before.
    pub(super) fn looping(draws: &Arc<EffectDraws>, seed: u32, marked: bool) -> Self {
        Self { rolls: Arc::new(Rolls::new(Arc::clone(draws), seed, true, Halo1Stop { marked, off: None })) }
    }

    /// Halo CE: the same run, its function off since `off`; none: on.
    pub(super) fn switched_off(&self, off: Option<f64>) -> Self {
        Self { rolls: Arc::new(self.rolls.stopped(Halo1Stop { marked: self.rolls.stop().marked, off })) }
    }

    /// Halo CE: whether it was past its loop when it was made, so that its
    /// function going off never cut it short.
    pub(super) fn stays_marked(&self) -> bool {
        self.rolls.stop().marked
    }

    /// `event_update_time`: event `event`'s age, 0 to 1, or none while it does
    /// not run. An event of a tick is seen at 0.
    pub fn age(&self, event: usize, since_start: f64) -> Option<f32> {
        let pass = self.rolls.under_way(event, since_start)?;
        if since_start < pass.begins() {
            return None;
        }
        if pass.duration <= self.rolls.draws().tick {
            return Some(0.0);
        }
        Some((((since_start - pass.begins()) / f64::from(pass.duration)) as f32).min(1.0))
    }

    /// How far through its delay event `event` is, 0 to 1, while it waits in
    /// it: `effect_start_event` (Ares `effects.cpp:5498-5517`) runs a delay as a
    /// phase of its own, `event->time` from 0 over `event->duration` = the delay
    /// with `_event_in_duration_bit` off, which `effect_generate_lens_flares`
    /// (5894-5944) reads as the age a flare falls off by.
    pub fn delay_progress(&self, event: usize, since_start: f64) -> Option<f32> {
        let pass = self.rolls.under_way(event, since_start)?;
        (since_start < pass.begins()).then(|| ((since_start - pass.start) / f64::from(pass.delay)) as f32)
    }

    /// Seconds into the run that event `event` begins for the first time, its
    /// delay over: none where it never does.
    pub fn begins_at(&self, event: usize) -> Option<f32> {
        self.rolls.first_pass(event).map(|pass| pass.begins() as f32)
    }

    /// Seconds since event `event` last began, still running or not, for what
    /// outlives its event.
    pub fn since_begun(&self, event: usize, since_start: f64) -> Option<f64> {
        self.rolls.last_begun(event, since_start).map(|pass| since_start - pass.begins())
    }

    /// Whether all its events are through: never for a run that loops.
    pub fn is_over(&self, since_start: f64) -> bool {
        self.rolls.is_over(since_start)
    }

    /// When all its events are through: none for a run that loops.
    pub(super) fn ends_at(&self) -> Option<f64> {
        self.rolls.finished()
    }

    /// How long event `event` runs on its first pass, in seconds.
    pub fn duration(&self, event: usize) -> Option<f32> {
        self.rolls.first_pass(event).map(|pass| pass.duration)
    }

    /// What every draw of the run comes from.
    pub(crate) fn seed(&self) -> u32 {
        self.rolls.seed()
    }

    /// The seed the game's `event_create_particle_systems` drew for a system
    /// (its index in the tag's event) on the event's first pass.
    pub fn system_seed(&self, event: usize, system: usize) -> Option<u32> {
        self.rolls.system_seed(event, system)
    }

    /// Whether an event's age, or its being on, changes as time passes.
    pub fn moves(&self) -> bool {
        let draws = self.rolls.draws();
        self.switches() || draws.events.iter().any(|event| event.duration[1] > draws.tick)
    }

    /// Whether an event comes on or goes off as time passes. One event that
    /// loops without a delay is always on.
    pub(super) fn switches(&self) -> bool {
        let draws = self.rolls.draws();
        !self.rolls.looping()
            || self.rolls.stop().off.is_some()
            || draws.events.len() > 1
            || draws.events.iter().any(|event| event.delay[1] > 0.0 || event.skip > 0.0)
    }

    /// Every pass that starts by `to` and ends after `from`, put after what
    /// `passes` holds.
    pub(in crate::effects) fn passes_within(&self, from: f64, to: f64, passes: &mut Vec<RolledPass>) {
        self.rolls.passes_within(from, to, passes);
    }

    pub(super) fn offset_radius(&self, pass: &RolledPass, index: u16, bounds: [f32; 2]) -> Option<f32> {
        self.rolls.offset_radius(pass, index, bounds)
    }
}

/// Seed of a run. A `fixed random seed` that is not 0 is taken as it is; for
/// any other the game takes a new random number at each start (Halo 3
/// 0x1404FAC70, ODST 0x140562890, Halo 4 0x1406520C0), or draws from one stream
/// all effects share (Halo CE 0x4D3A70, Halo 2 0x6FE1D0). Ours is mixed from
/// what is started where and how often, so that no two runs move in step and a
/// level still repeats. Halo 3's and ODST's number has 16 bits.
///
/// Halo 4 and H2A draw a second number beside it (stored at +160), which would be
/// this function's of `seed ^ 1`; no reader of it was found.
pub fn effect_seed(game: GameId, fixed: u32, object: Option<ObjectIndex>, slot: u32, marker: u16, starts: u32) -> u32 {
    if fixed != 0 {
        return fixed;
    }
    let object = object.map_or(u32::MAX, |object| object.0);
    Random::seeded(&[object, slot, u32::from(marker), starts]).0 & GameRules::of(Some(game)).effects.seed_mask
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two copies of one effect do not move in step, a second start is not the
    /// first again, and a tag's own seed stands.
    #[test]
    fn every_start_has_a_seed_of_its_own() {
        let seed = |object, slot, starts| effect_seed(GameId::Halo4, 0, Some(ObjectIndex(object)), slot, 0, starts);
        let seeds = [seed(1, 0, 0), seed(2, 0, 0), seed(1, 1, 0), seed(1, 0, 1)];
        for (at, one) in seeds.iter().enumerate() {
            assert!(!seeds[..at].contains(one), "{seeds:?}");
        }
        assert_eq!(seed(1, 0, 0), seeds[0]);
        assert_eq!(effect_seed(GameId::Halo3, 0x1234_5678, None, 0, 0, 3), 0x1234_5678);
        assert!(effect_seed(GameId::Halo3, 0, None, 9, 0, 3) <= 0xFFFF);
    }
}
