//! What each game does differently, one value per game: [`GameRules::of`].
//! Every part is a `'static` table that stands beside the code that reads it,
//! with the game address of each number.

use blam_tags::game::GameId;

use crate::bitmaps::bitmap_rules::BitmapRules;
use crate::camera::camera_rules::CameraRules;
use crate::decorators::decorator_rules::DecoratorRules;
use crate::effects::effect_rules::EffectRules;
use crate::effects::lens_flares::FlareRules;
use crate::effects::particles::rules::ParticleRules;
use crate::game::game_time::TimeRules;
use crate::objects::cloth::rules::ClothRules;
use crate::objects::light_rules::LightRules;
use crate::objects::object_functions::shield::ShieldRules;
use crate::objects::object_rules::ObjectRules;
use crate::render::camera_fx_settings::ExposureRules;
use crate::render_methods::material_rules::MaterialRules;
use crate::scenario::scenario_rules::ScenarioRules;
use crate::sky_atm::sky_rules::SkyRules;
use crate::sound::sound_rules::SoundRules;
use crate::tag_files::load_steps::LoadSteps;
use crate::visibility::visibility_collection::VisibilityRules;

/// What one game does differently, in one value.
pub struct GameRules {
    /// `None`: the plain rules.
    pub game: Option<GameId>,
    /// What Sapien does to a tag when it loads it.
    pub steps: &'static LoadSteps,
    pub time: &'static TimeRules,
    pub objects: &'static ObjectRules,
    pub shields: &'static ShieldRules,
    pub cloth: &'static ClothRules,
    pub effects: &'static EffectRules,
    pub particles: &'static ParticleRules,
    pub flares: &'static FlareRules,
    pub lights: &'static LightRules,
    pub materials: &'static MaterialRules,
    pub bitmaps: &'static BitmapRules,
    pub scenario: &'static ScenarioRules,
    /// With the version of the visibility sets.
    pub visibility: &'static VisibilityRules,
    pub decorators: &'static DecoratorRules,
    pub sky: &'static SkyRules,
    /// Field of view and flying camera.
    pub camera: &'static CameraRules,
    pub exposure: &'static ExposureRules,
    pub sound: &'static SoundRules,
}

impl std::fmt::Debug for GameRules {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("GameRules").field("game", &self.game).finish_non_exhaustive()
    }
}

impl GameRules {
    /// The one `match` on the game for numbers in this crate. Campaign Evolved
    /// (Reach's tag format, but its own engine, whose load was not read), Halo 5
    /// (no editing kit) and an unknown game get the plain rules.
    pub fn of(game: Option<GameId>) -> &'static GameRules {
        match game {
            Some(GameId::HaloCe) => &HALO1,
            Some(GameId::Halo2) => &HALO2,
            Some(GameId::Halo2Amp) => &H2A,
            Some(GameId::Halo3) => &HALO3,
            Some(GameId::Halo3Odst) => &ODST,
            Some(GameId::HaloReach) => &REACH,
            Some(GameId::Halo4) => &HALO4,
            Some(GameId::HaloCeSpeartest) => &SPEARTEST,
            Some(GameId::CampaignEvolved | GameId::Halo5) | None => &PLAIN,
        }
    }
}

/// The 1999 Halo CE: its bitmaps and its lights' flares are drawn as the game has
/// them; no other rule of its engine was read.
static SPEARTEST: GameRules = GameRules {
    game: Some(GameId::HaloCeSpeartest),
    objects: &ObjectRules::SPEARTEST,
    cloth: &ClothRules::HALO1,
    flares: &FlareRules::SPEARTEST,
    bitmaps: &BitmapRules::SPEARTEST,
    ..PLAIN
};

static HALO1: GameRules = GameRules {
    game: Some(GameId::HaloCe),
    steps: &LoadSteps::HALO1,
    time: &TimeRules::HALO1,
    objects: &ObjectRules::HALO1,
    shields: &ShieldRules::HALO1,
    cloth: &ClothRules::HALO1,
    effects: &EffectRules::HALO1,
    particles: &ParticleRules::HALO1,
    flares: &FlareRules::HALO1,
    lights: &LightRules::HALO1,
    materials: &MaterialRules::HALO1,
    bitmaps: &BitmapRules::HALO1,
    scenario: &ScenarioRules::HALO1,
    visibility: &VisibilityRules::HALO1,
    decorators: &DecoratorRules::HALO1,
    sky: &SkyRules::HALO1,
    camera: &CameraRules::HALO1,
    exposure: &ExposureRules::HALO1,
    sound: &SoundRules::HALO1,
};

static HALO2: GameRules = GameRules {
    game: Some(GameId::Halo2),
    steps: &LoadSteps::HALO2,
    time: &TimeRules::HALO2,
    objects: &ObjectRules::HALO2,
    shields: &ShieldRules::HALO2,
    cloth: &ClothRules::HALO2,
    effects: &EffectRules::HALO2,
    particles: &ParticleRules::HALO2,
    flares: &FlareRules::HALO2,
    lights: &LightRules::HALO2,
    materials: &MaterialRules::HALO2,
    bitmaps: &BitmapRules::HALO2,
    scenario: &ScenarioRules::HALO2,
    visibility: &VisibilityRules::HALO2,
    decorators: &DecoratorRules::HALO2,
    sky: &SkyRules::HALO2,
    camera: &CameraRules::HALO2,
    exposure: &ExposureRules::HALO2,
    sound: &SoundRules::HALO2,
};

static HALO3: GameRules = GameRules {
    game: Some(GameId::Halo3),
    steps: &LoadSteps::HALO3,
    time: &TimeRules::HALO3,
    objects: &ObjectRules::HALO3,
    shields: &ShieldRules::HALO3,
    cloth: &ClothRules::HALO3,
    effects: &EffectRules::HALO3,
    particles: &ParticleRules::HALO3,
    flares: &FlareRules::HALO3,
    lights: &LightRules::HALO3,
    materials: &MaterialRules::HALO3,
    bitmaps: &BitmapRules::HALO3,
    scenario: &ScenarioRules::HALO3,
    visibility: &VisibilityRules::HALO3,
    decorators: &DecoratorRules::HALO3,
    sky: &SkyRules::HALO3,
    camera: &CameraRules::HALO3,
    exposure: &ExposureRules::HALO3,
    sound: &SoundRules::HALO3,
};

static ODST: GameRules = GameRules {
    game: Some(GameId::Halo3Odst),
    steps: &LoadSteps::ODST,
    time: &TimeRules::ODST,
    objects: &ObjectRules::ODST,
    shields: &ShieldRules::ODST,
    cloth: &ClothRules::ODST,
    effects: &EffectRules::ODST,
    particles: &ParticleRules::ODST,
    flares: &FlareRules::ODST,
    lights: &LightRules::ODST,
    materials: &MaterialRules::ODST,
    bitmaps: &BitmapRules::ODST,
    scenario: &ScenarioRules::ODST,
    visibility: &VisibilityRules::ODST,
    decorators: &DecoratorRules::ODST,
    sky: &SkyRules::ODST,
    camera: &CameraRules::ODST,
    exposure: &ExposureRules::ODST,
    sound: &SoundRules::ODST,
};

static REACH: GameRules = GameRules {
    game: Some(GameId::HaloReach),
    steps: &LoadSteps::REACH,
    time: &TimeRules::REACH,
    objects: &ObjectRules::REACH,
    shields: &ShieldRules::REACH,
    cloth: &ClothRules::REACH,
    effects: &EffectRules::REACH,
    particles: &ParticleRules::REACH,
    flares: &FlareRules::REACH,
    lights: &LightRules::REACH,
    materials: &MaterialRules::REACH,
    bitmaps: &BitmapRules::REACH,
    scenario: &ScenarioRules::REACH,
    visibility: &VisibilityRules::REACH,
    decorators: &DecoratorRules::REACH,
    sky: &SkyRules::REACH,
    camera: &CameraRules::REACH,
    exposure: &ExposureRules::REACH,
    sound: &SoundRules::REACH,
};

static HALO4: GameRules = GameRules {
    game: Some(GameId::Halo4),
    steps: &LoadSteps::HALO4,
    time: &TimeRules::HALO4,
    objects: &ObjectRules::HALO4,
    shields: &ShieldRules::HALO4,
    cloth: &ClothRules::HALO4,
    effects: &EffectRules::HALO4,
    particles: &ParticleRules::HALO4,
    flares: &FlareRules::HALO4,
    lights: &LightRules::HALO4,
    materials: &MaterialRules::HALO4,
    bitmaps: &BitmapRules::HALO4,
    scenario: &ScenarioRules::HALO4,
    visibility: &VisibilityRules::HALO4,
    decorators: &DecoratorRules::HALO4,
    sky: &SkyRules::HALO4,
    camera: &CameraRules::HALO4,
    exposure: &ExposureRules::HALO4,
    sound: &SoundRules::HALO4,
};

static H2A: GameRules = GameRules {
    game: Some(GameId::Halo2Amp),
    steps: &LoadSteps::H2A,
    time: &TimeRules::H2A,
    objects: &ObjectRules::H2A,
    shields: &ShieldRules::H2A,
    cloth: &ClothRules::H2A,
    effects: &EffectRules::H2A,
    particles: &ParticleRules::H2A,
    flares: &FlareRules::H2A,
    lights: &LightRules::H2A,
    materials: &MaterialRules::H2A,
    bitmaps: &BitmapRules::H2A,
    scenario: &ScenarioRules::H2A,
    visibility: &VisibilityRules::H2A,
    decorators: &DecoratorRules::H2A,
    sky: &SkyRules::H2A,
    camera: &CameraRules::H2A,
    exposure: &ExposureRules::H2A,
    sound: &SoundRules::H2A,
};

/// The shared readers' own behavior and no load steps.
static PLAIN: GameRules = GameRules {
    game: None,
    steps: &LoadSteps::PLAIN,
    time: &TimeRules::PLAIN,
    objects: &ObjectRules::PLAIN,
    shields: &ShieldRules::PLAIN,
    cloth: &ClothRules::PLAIN,
    effects: &EffectRules::PLAIN,
    particles: &ParticleRules::PLAIN,
    flares: &FlareRules::PLAIN,
    lights: &LightRules::PLAIN,
    materials: &MaterialRules::PLAIN,
    bitmaps: &BitmapRules::PLAIN,
    scenario: &ScenarioRules::PLAIN,
    visibility: &VisibilityRules::PLAIN,
    decorators: &DecoratorRules::PLAIN,
    sky: &SkyRules::PLAIN,
    camera: &CameraRules::PLAIN,
    exposure: &ExposureRules::PLAIN,
    sound: &SoundRules::PLAIN,
};

/// Halo CE's game tick rate: `sub_57F980` (game_time.c) steps `floor((carry
/// + dt) · speed · 30)` ticks a frame, objects and their functions once a
/// tick, effects with dt 1/30 (`ida_q_halo1.md` §4).
pub const HALO1_TICK_RATE: f32 = 30.0;

/// MCC's game tick rate for Halo 2, Halo 3, ODST, Reach, Halo 4 and Halo 2
/// Anniversary multiplayer: each
/// game's `game_options_new` writes `game_options.game_tick_rate` beside
/// `k_initial_random_seed` (30888), and every one writes 60
/// (`ida_q2_tickrate.md`): Halo 2 `0x46A5C0` (halo2_tag_test; options +8 =
/// `sub_4258D0()`, the vblank rate 60), Halo 3 `0x1800EF66C` (halo3.dll;
/// `override ? override : 60`, the override byte `0x180B1887A` never
/// written), ODST `0x140390180` (atlas_tag_test; `60 / interval`, the
/// interval 1 but for a debug setter), Reach `0x180057B6C` (haloreach.dll;
/// an immediate 60, which the MCC launch `0x18040A81C` keeps), Halo 4
/// `0x14052E600` (sapien; `(int)(sub_140BD2530() + 0.5) / interval`, 60 /
/// 1, `ida_q_halo4.md` §2). `game_time_initialize` makes `tick_length = 1 /
/// rate` (Halo 2 `0x4CF680`, Reach `sub_18005C338`, Ares `game_time.cpp:266`).
/// Halo 2 Anniversary multiplayer: `game_options_new` `0x14013ABE0`
/// (halo2a_tag_test; options +12 = `sub_1400B9F60()`, `round(60.0)`, 60 if
/// not positive; `game_tick_rate_scalar_get` `sub_1400C5950` = rate / 30;
/// `ida_q3.md` §1).
/// The Xbox builds ran 30; MCC's Halo 2, ODST and Halo 2 Anniversary MP
/// game dlls are not in the kits, so for those the tag_test builds stand in.
pub const MCC_TICK_RATE: f32 = 60.0;

#[cfg(test)]
mod tests {
    use super::*;

    /// Halo 2 Anniversary multiplayer runs MCC's 60 (halo2a_tag_test
    /// `game_options_new` `0x14013ABE0`), a scalar of 2 over the authored
    /// 30. Control: Halo CE's 30.
    #[test]
    fn halo2_anniversary_mp_ticks_at_sixty() {
        let h2a = GameRules::of(Some(GameId::Halo2Amp)).time;
        assert_eq!((h2a.tick_rate, h2a.ticks_per_authored), (60.0, 2.0));
        let halo1 = GameRules::of(Some(GameId::HaloCe)).time;
        assert_eq!((halo1.tick_rate, halo1.ticks_per_authored), (30.0, 1.0), "control");
    }

    /// Every game with a Sapien of its own gets its own rules, the others the
    /// plain ones.
    #[test]
    fn a_game_gets_its_own_rules() {
        for game in GameId::ALL {
            let own = game != GameId::CampaignEvolved;
            assert_eq!(GameRules::of(Some(game)).game, own.then_some(game));
        }
        assert_eq!(GameRules::of(Some(GameId::Halo5)).game, None);
        assert_eq!(GameRules::of(None).game, None);
    }
}
