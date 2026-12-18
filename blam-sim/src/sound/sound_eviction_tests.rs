//! How a voice displaced by the channel limits stops, per title
//! ([`SoundWorld::preemption_fade_ms`]). Halo 3 and Reach release a running
//! voice over 55 ms; Halo CE, Halo 2 and ODST stop at once; Halo 4 and
//! H2AMP leave limits to the Wwise middleware, whose kill has a zero
//! transition, and the world never displaces a Wwise post. Synthetic
//! plans; no kit.

use std::sync::Arc;

use blam_tags::game::GameId;

use crate::sound::sound_admission::{Admission, AdmissionState, Candidate, StopReason};
use crate::sound::sound_ids::WorldId;
use crate::sound::sound_scene::SoundPlan;
use crate::sound::sound_world::{RUNNING_VOICE_RELEASE_MS, SoundWorld, WWISE_LIMIT_KILL_TRANSITION_MS};

fn world(game: GameId) -> SoundWorld {
    SoundWorld::new(WorldId { slot: 1, generation: 0 }, Arc::new(SoundPlan::empty(game)))
}

const LIMIT_REASONS: [StopReason; 5] = [StopReason::PerObject, StopReason::PerTag, StopReason::Preempted, StopReason::NoChannel, StopReason::DuplicateStart];

/// Halo CE (`haloce_mcc_tag_test`): the channel search `0x881B80` deletes a
/// won channel's incumbent (`0x886030`), whose platform stop `0x87E770` →
/// `0x8810E0` calls `IDirectSoundBuffer::Stop` or silences the ring: no
/// volume ramp, whether the voice was running or not.
#[test]
fn halo_ce_stops_a_displaced_voice_at_once() {
    let mut ce = world(GameId::HaloCe);
    for reason in LIMIT_REASONS {
        for started in [false, true] {
            assert_eq!(ce.preemption_fade_ms(reason, started), 0.0, "Halo CE {reason:?} started={started}: immediate stop");
        }
    }
    // Speech takes its owner's speech channel; its stop is the same channel stop.
    assert_eq!(ce.preemption_fade_ms(StopReason::Speech, true), 0.0, "Halo CE: a replaced speech line stops at once");
    let _ = ce.set_paused(true);
    assert_eq!(ce.preemption_fade_ms(StopReason::PerObject, true), 0.0, "Halo CE: paused or not, no release");
}

/// The Halo CE world does reach the displacement path (unlike the Wwise
/// titles): its per-object limit evicts the incumbent.
#[test]
fn halo_ce_limits_do_evict() {
    let mut s = AdmissionState::new(GameId::HaloCe);
    let mut first = Candidate { request: 1, owner: Some(7), definition: "fx\\impact".to_owned(), distance: 2.0, ..Candidate::default() };
    first.rules.max_per_object = 1;
    first.rules.preemption_ms = 100;
    assert!(matches!(s.admit(GameId::HaloCe, &first, 0.0), Admission::Admitted { .. }));
    let second = Candidate { request: 2, distance: 2.0, ..first.clone() };
    match s.admit(GameId::HaloCe, &second, 200.0) {
        Admission::Admitted { evicted, .. } => assert_eq!(evicted, vec![(1, StopReason::PerObject)]),
        other => panic!("Halo CE: the second start should win the channel: {other:?}"),
    }
}

/// Halo 4 and H2AMP: the game's impulse start (H4 `0x1400D0EC0`, H2AMP
/// `0x1400CDBD0`) posts with no channel search, so the admission never
/// evicts; the middleware's limiter kill (`0x14139F960` / `0x14139D010`)
/// stops over `{0 ms, linear}`.
#[test]
fn wwise_titles_displace_nothing_and_kill_without_a_transition() {
    assert_eq!(WWISE_LIMIT_KILL_TRANSITION_MS, 0.0);
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        let mut s = AdmissionState::new(game);
        let mut base = Candidate { owner: Some(7), definition: "fx\\impact".to_owned(), distance: 2.0, ..Candidate::default() };
        base.rules.max_per_object = 1;
        base.rules.max_per_tag = 1;
        base.rules.preemption_ms = 0;
        for request in 0..64 {
            match s.admit(game, &Candidate { request, ..base.clone() }, f64::from(u32::try_from(request).unwrap_or(0)) * 10.0) {
                Admission::Admitted { evicted, .. } => assert!(evicted.is_empty(), "{game:?}: the game evicts nothing ({evicted:?})"),
                other => panic!("{game:?}: every post is admitted: {other:?}"),
            }
        }
        let mut w = world(game);
        for reason in LIMIT_REASONS.into_iter().chain([StopReason::Speech]) {
            for started in [false, true] {
                assert_eq!(w.preemption_fade_ms(reason, started), WWISE_LIMIT_KILL_TRANSITION_MS, "{game:?} {reason:?} started={started}");
            }
        }
        let _ = w.set_paused(true);
        assert_eq!(w.preemption_fade_ms(StopReason::PerObject, true), WWISE_LIMIT_KILL_TRANSITION_MS);
    }
}

/// The measured rules side by side: only Halo 3 and Reach release a
/// running voice.
#[test]
fn only_halo3_and_reach_release_a_running_voice() {
    for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
        let expected = if matches!(game, GameId::Halo3 | GameId::HaloReach) { RUNNING_VOICE_RELEASE_MS } else { 0.0 };
        assert_eq!(world(game).preemption_fade_ms(StopReason::PerTag, true), expected, "{game:?}: a running voice displaced by max sounds per tag");
        assert_eq!(world(game).preemption_fade_ms(StopReason::PerTag, false), 0.0, "{game:?}: a voice that never started");
    }
}
