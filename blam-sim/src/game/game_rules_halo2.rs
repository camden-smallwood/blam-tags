//! Halo 2's load and simulation rules (no Ares counterpart: Halo 2's own
//! choices beside [`game_rules`](crate::game::game_rules)' Halo 3 family).

use crate::effects::particles::{OwnParticleSystem, ParticleRules};
use crate::game::game_rules::{LoadRules, SimRules};

/// Halo 2's loads: a unit holds its weapons, and materials resolve to
/// textures.
pub const HALO2_LOAD_RULES: LoadRules = LoadRules { unit_weapons: true, textures: true, ..LoadRules::DEFAULT };

/// Halo 2's simulation: its particle systems read their own parts and baked
/// LOD, and roll their events' times.
pub const HALO2_SIM_RULES: SimRules = SimRules {
    particles: ParticleRules {
        own_system: Some(OwnParticleSystem {
            read: crate::effects::particles_halo2::read_h2_system_parts,
            baked_lod: crate::effects::particles_halo2::h2_baked_lod_of,
        }),
        // H2-FX-AUDIT: an event's delay is rolled as it starts (`sub_7D1C00`,
        // MCC halo2_mcc_tool, when its bounds differ) and its duration as it
        // enters it (`sub_7D28C0`), and `skip fraction` passes an event over
        // while it exceeds a draw (`sub_7CF840`), each pass. Halo 2 draws
        // them from the game's shared random streams (`sub_7CFAE0`: the
        // global one under the effect's flag 4, else the local one), which a
        // still cannot know, so the effect's own stream stands in
        // (`effects::rolls`): the same draws in the same order, not the
        // game's values.
        rolls_event_times: true,
        ..ParticleRules::DEFAULT
    },
    ..SimRules::DEFAULT
};
