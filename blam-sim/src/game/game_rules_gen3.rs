//! What each Halo 3 family game's loads do differently: part of its
//! `GameRules` (Baboon's `app::model_preview::load::rules`).

use crate::render::parameter_animation_gen3::Gen3Clock;

/// One game's gen3 choices, flag by flag.
#[derive(Debug, Clone, Copy)]
pub struct Gen3Rules {
    /// The clock a material's animated parameters run by, and a screen
    /// shader's.
    pub clock: Gen3Clock,
    pub screen_clock: Gen3Clock,
    /// Reach's `select_mesh_entry_point_for_pass` (MCC `sub_14084C910`)
    /// lights what blends in a single pass, by the mesh's policy: one probe,
    /// or the ambient transfer.
    pub single_pass_entries: bool,
    /// Whether an opaque material compiles its `shadow_generate` pass.
    pub shadow_generate: bool,
    /// Whether each pass binds the material's environment maps as Reach's do.
    pub environment_maps: bool,
}


impl Gen3Rules {
    /// Halo 3's, which the others start from.
    pub const DEFAULT: Self = Self {
        clock: Gen3Clock::IndexShift,
        screen_clock: Gen3Clock::IndexShift,
        single_pass_entries: false,
        shadow_generate: false,
        environment_maps: false,
    };
}

impl Gen3Rules {
    /// `game`'s: ODST's clocks, Reach's clocks, single-pass entries, shadow
    /// generate pass and environment maps; Halo 3's for every other game.
    pub const fn of_game(game: Option<blam_tags::game::GameId>) -> Self {
        use crate::render::parameter_animation_gen3::Gen3Clock;
        use blam_tags::game::GameId;
        match game {
            Some(GameId::Halo3Odst) => Self { clock: Gen3Clock::ScaledIndexShift, screen_clock: Gen3Clock::ScaledIndexScreen, ..Self::DEFAULT },
            Some(GameId::HaloReach) => Self {
                clock: Gen3Clock::PeriodicIndexShift,
                screen_clock: Gen3Clock::PeriodicIndexShift,
                single_pass_entries: true,
                shadow_generate: true,
                environment_maps: true,
            },
            _ => Self::DEFAULT,
        }
    }
}
