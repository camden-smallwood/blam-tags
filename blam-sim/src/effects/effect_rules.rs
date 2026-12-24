//! What the games' effects do differently (`GameRules::effects`): when they
//! step, what an effect's events and parts may do, and which of the engine's
//! terms its strips, screen effects and light volumes carry.
//!
//! The rules of the particle systems themselves are
//! [`ParticleRules`](crate::effects::particles::rules::ParticleRules).

use crate::game::game_clock::StepPolicy;

/// One game's effects.
#[derive(Debug, Clone, Copy)]
pub struct EffectRules {
    /// How often effects advance. Halo CE's run on the game's own ticks, at most
    /// two a frame (`sub_57F980`); the later games' once per drawn frame.
    pub step: StepPolicy,
    /// Whether an effect carries vectors of its own, `up` and `gravity`, which
    /// a location's name is looked up among before the markers: Halo 3's
    /// `effect_new_looping` (halo3.dll 0x18014D0B8), Reach's (X 0x82EA77B8),
    /// Halo 4's (X 0x82F08FB0, `effect_build_locations` 0x82F0F9D0).
    pub vectors: bool,
    /// Whether those vectors stand at the object's origin and not at the
    /// attachment's marker (`object_get_origin`, Ares `effects.cpp:1602`).
    pub vectors_at_origin: bool,
    /// Whether a vector's up is set in the world when the vector is made, and
    /// not in the node's space when a location is built on it. Halo 4's
    /// `build_gravity_effect_vectors` (Sapien 0x140645570) sets it to
    /// `perpendicular3d` of the forward in the world (0x1406495B0), and
    /// `effect_marker_list_get_marker` (0x14064E210) turns the whole frame
    /// into the node's space. Halo 3's vectors (halo3.dll 0x18014FE30) and
    /// Reach's (Sapien 0x1405C0EE0) carry a forward alone.
    pub vector_up_in_world: bool,
    /// Whether a part that names another `effect` plays it. `event_generate_part`
    /// has no case for one in Halo 2 (0x6FD280), Halo 3 (halo3.dll
    /// 0x180154288; "unsupported tag type", Ares `effects.cpp:6528`), ODST and
    /// Reach (Sapien 0x1405CA510).
    pub parts_play_effects: bool,
    /// Whether an attached effect rolls its events' delays and durations, the
    /// chance to skip one and its systems' seeds from its own seed, in the
    /// game's order (Reach `effect_start` 0x82EAB1D8, `effect_start_event`
    /// 0x82EB1890, `effect_get_next_event_index` 0x82EB15B0,
    /// `effect_should_skip_event` 0x82EB75A0; Halo 4 Sapien 0x1406523B0).
    pub rolls_event_times: bool,
    /// Whether the load turns an event's duration that can be 0 into one tick,
    /// both bounds (Halo 2 0x6C56E0, 1/30 s: lower <= 0 <= upper; Halo 4
    /// Sapien 0x1406B4E90 and Halo 2 Anniversary 0x1406B47D0, 1/60 s).
    ///
    /// MCC Halo 3, ODST and Reach Sapien do not: their effect postprocess
    /// walks the events and changes nothing (Halo 3 0x1405BFE0D, Reach
    /// 0x14063EF19..0x14063EF37; only the 360 cache build's scrubber bakes,
    /// Reach `s_effect_scrubber::build_flags` 0x83082A30). Their
    /// `effect_start_event` rolls the duration as authored (Halo 3
    /// 0x1404FAF61, ODST 0x140562B91, Reach 0x1405C4621), and
    /// `event_update_time` (Halo 3 0x1405027E0, ODST 0x14056A0D0, Reach
    /// 0x1405CCD60) passes an event of 0 within the update that reached it:
    /// it generates its parts, and the next event starts at the same moment.
    pub bakes_event_durations: bool,
    /// Whether the load deletes events, parts and particle systems marked
    /// `disabled for debugging`, so that they take no draw from the seed
    /// (Halo 3's tool 0x140A82D60 and 0x140A82B20, ODST's 0x140AE9EE0 and
    /// 0x140AE9CA0, Reach's `s_effect_scrubber` 0x83081FC8, 0x830824A0,
    /// 0x83082758).
    pub scrubs_disabled: bool,
    /// Whether the load gives a part without a location, or with a nameless
    /// one, a location at the object's root in place of deleting it
    /// (`s_effect_scrubber`, Reach on).
    pub relocates_unplaced_parts: bool,
    /// Whether a real of an effect's seed is the state's high 16 bits times the
    /// `f32` 1/65535, and not their quotient (`effect_real_random_range`,
    /// halo3.dll 0x18014EAC0, ODST 0x140498030, Reach haloreach.dll
    /// 0x18011A850, Halo 4 Sapien 0x140242730).
    pub draws_by_product: bool,
    /// Groups of parts that make an effect draw its delays, durations, skips
    /// and origin offset from the game's global seed, the same at every start;
    /// its systems and locations keep the effect's own. An empty list: never.
    /// Halo 3's tool 0x140A82D60 (flag 0x800), Reach's 0x140DD62C0
    /// (`effect_seed` 0x82EB0598), Halo 4 Sapien 0x1406B6190 and 0x140650B10.
    pub deterministic_groups: &'static [[u8; 4]],
    /// Reach's beams and contrails: their sort bias, clock, exposure and step
    /// fade, and for a beam `effects__beam.hlsl`'s `sample_diffuse`, one
    /// texcoord, a `particle_alpha` of 1 and no palette shift, fading by its
    /// range.
    pub strip_terms: bool,
    /// Reach's screen effects: shown by `is_visible` (0x83033AB0) to a viewer
    /// who is nobody's unit, with exposure deboost and bright and dark noise,
    /// and strict on their delay.
    pub screen_terms: bool,
    /// Reach's light volumes: circular albedo, depth fade, level of detail and
    /// precompiled profiles.
    pub light_volume_terms: bool,
    /// ODST's `screen_effect_evaluate_falloff`: on a live object, a screen
    /// effect older than its `object falloff` is multiplied by a function that
    /// nothing fills in, so it does not show.
    pub screen_object_falloff: bool,
    /// The bits of a start's random number that make the effect's seed. From
    /// Halo 3 on an effect keeps the number's 16 high bits, 0 to 65,535 (Halo 3
    /// 0x1404FAC70, ODST 0x140562890, Reach 0x1405C42F6, Halo 4 0x1406521CC,
    /// Halo 2 Anniversary 0x1406500AC). Halo CE's and Halo 2's effects have no
    /// seed of their own but draw from one shared stream (0x4D3A70, 0x6FE1D0),
    /// whose whole 32-bit state ours stands in for.
    pub seed_mask: u32,
    /// Whether an effect that a particle starts runs. Reach works out its place
    /// (Sapien 0x14092A2B0) and hands it to a function that does nothing
    /// (0x1405C1420).
    pub particles_run_effects: bool,
    /// Effects within effects at most, counted from the object's own.
    pub deepest: u8,
    pub screen_starts: ScreenStarts,
}

/// What a second start of a screen effect does while the first one lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScreenStarts {
    /// Every start adds up.
    Overlap,
    /// The tag's `force max one per object` holds: an object with one that
    /// lives starts no other (Halo 4 Sapien 0x1406E3EC0). Without the flag they
    /// add up here, too. The earlier games' tags have no such flag.
    OnePerObject,
}

impl EffectRules {
    pub const HALO1: Self = Self {
        step: StepPolicy::OwedTicks { rate: 30.0, most: 2 },
        vectors: false,
        vectors_at_origin: false,
        vector_up_in_world: false,
        parts_play_effects: true,
        rolls_event_times: false,
        bakes_event_durations: false,
        scrubs_disabled: false,
        relocates_unplaced_parts: false,
        draws_by_product: false,
        deterministic_groups: &[],
        strip_terms: false,
        screen_terms: false,
        light_volume_terms: false,
        screen_object_falloff: false,
        seed_mask: u32::MAX,
        particles_run_effects: true,
        deepest: 8,
        screen_starts: ScreenStarts::Overlap,
    };

    pub const HALO2: Self = Self {
        step: StepPolicy::PerFrame,
        parts_play_effects: false,
        rolls_event_times: true,
        bakes_event_durations: true,
        ..Self::HALO1
    };

    pub const HALO3: Self = Self {
        vectors: true,
        vectors_at_origin: true,
        bakes_event_durations: false,
        scrubs_disabled: true,
        draws_by_product: true,
        deterministic_groups: &[*b"jpt!", *b"obje", *b"char"],
        seed_mask: 0xFFFF,
        ..Self::HALO2
    };

    pub const ODST: Self = Self { screen_object_falloff: true, ..Self::HALO3 };

    pub const REACH: Self = Self {
        relocates_unplaced_parts: true,
        deterministic_groups: &[*b"jpt!", *b"obje", *b"char", *b"ligh"],
        strip_terms: true,
        screen_terms: true,
        light_volume_terms: true,
        particles_run_effects: false,
        screen_starts: ScreenStarts::OnePerObject,
        ..Self::HALO3
    };

    pub const HALO4: Self = Self {
        vector_up_in_world: true,
        parts_play_effects: true,
        bakes_event_durations: true,
        relocates_unplaced_parts: true,
        deterministic_groups: &[*b"jpt!", *b"obje", *b"char", *b"airs"],
        screen_starts: ScreenStarts::OnePerObject,
        ..Self::HALO3
    };

    pub const H2A: Self = Self::HALO4;

    /// A game whose effects were not read: Halo CE's, which add nothing.
    pub const PLAIN: Self = Self::HALO1;
}

#[cfg(test)]
mod tests {
    use crate::game::game_rules::GameRules;
    use blam_tags::game::GameId;

    /// Halo 3, ODST, Reach and Halo 4 make their effect draws as MCC does, the
    /// high bits times the `f32` 1/65535 (halo3.dll 0x18014EAC0, ODST
    /// 0x140498030, haloreach.dll 0x18011A850, Halo 4 Sapien 0x140242730).
    /// Control: Halo 2, whose map is not traced, keeps the quotient.
    #[test]
    fn gen3_effect_draws_multiply_by_the_inverse_of_65535() {
        let by_product = |game| GameRules::of(Some(game)).effects.draws_by_product;
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            assert!(by_product(game), "{game:?}");
        }
        assert!(!by_product(GameId::Halo2), "the control: Halo 2's is untraced");
    }
}
