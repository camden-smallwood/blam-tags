//! What the renderer does differently for each game, one value per game:
//! [`RenderRules::of`]. Every part is a constant that stands beside the code
//! that reads it, with the game address of each number.

use blam_tags::game::GameId;

use crate::decorators::decorator_draw_rules::DecoratorDrawRules;
use crate::render::picture_rules::PictureRules;
use crate::render::render_stages::{HdrFormat, StippleMode};
use crate::render::shadow_rules::ShadowRules;
use crate::render_methods::material_pass_rules::MaterialPassRules;

/// Numbers and yes/no answers of the renderer for one game; what the simulation
/// needs is in `blam_sim::game::game_rules::GameRules`.
pub struct RenderRules {
    /// `None`: [`RenderRules::of`] had no rules for the game, or no game was
    /// named.
    pub game: Option<GameId>,
    pub materials: &'static MaterialPassRules,
    pub shadows: &'static ShadowRules,
    /// Bloom sizes, tone, the end of the picture.
    pub picture: &'static PictureRules,
    pub decorators: &'static DecoratorDrawRules,
    /// How a faded instance or object draws by a stencil pattern. `None`: the
    /// game blends or cuts.
    pub stipple: Option<StippleMode>,
    pub hdr: HdrFormat,
    /// The cull sphere of an object is its root's, widened over the children:
    /// Halo 3 (sapien `0x140946F90`), ODST (`0x1409E2220`), Reach
    /// (`0x141078F00`), Halo 4 (`0x1412085C0`), Halo 2 Anniversary
    /// (`0x1411C4AB0`). `false`: each object its own (Halo CE `0x5E6D50`, Halo 2
    /// `0x9C7870`).
    pub family_sphere: bool,
    /// naga's loop counters in translated shaders: on in every game. Off saves
    /// 0 to 0.7 ms, and Metal's compiler then gets Halo 4's light arrays wrong
    /// as soon as it can unroll the loop that reads them: lit surfaces of m020
    /// turn black. Bounds checks are always on.
    pub loop_bounding: bool,
}

impl RenderRules {
    /// The one `match` on the game for numbers in this crate. Campaign Evolved,
    /// Halo 5 and an unknown game draw with the plain look.
    pub fn of(game: Option<GameId>) -> &'static RenderRules {
        match game {
            Some(GameId::HaloCe) => &HALO1,
            Some(GameId::Halo2) => &HALO2,
            Some(GameId::Halo2Amp) => &H2A,
            Some(GameId::Halo3) => &HALO3,
            Some(GameId::Halo3Odst) => &ODST,
            Some(GameId::HaloReach) => &REACH,
            Some(GameId::Halo4) => &HALO4,
            Some(GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest) | None => &PLAIN,
        }
    }
}

static HALO1: RenderRules = RenderRules {
    game: Some(GameId::HaloCe),
    materials: &MaterialPassRules::HALO1,
    shadows: &ShadowRules::HALO1,
    picture: &PictureRules::HALO1,
    decorators: &DecoratorDrawRules::HALO1,
    stipple: None,
    hdr: HdrFormat::Unused,
    family_sphere: false,
    loop_bounding: true,
};

static HALO2: RenderRules = RenderRules {
    game: Some(GameId::Halo2),
    materials: &MaterialPassRules::HALO2,
    shadows: &ShadowRules::HALO2,
    picture: &PictureRules::HALO2,
    decorators: &DecoratorDrawRules::HALO2,
    stipple: None,
    hdr: HdrFormat::Unused,
    family_sphere: false,
    loop_bounding: true,
};

static HALO3: RenderRules = RenderRules {
    game: Some(GameId::Halo3),
    materials: &MaterialPassRules::HALO3,
    shadows: &ShadowRules::HALO3,
    picture: &PictureRules::HALO3,
    decorators: &DecoratorDrawRules::HALO3,
    stipple: Some(StippleMode::Halo3),
    hdr: HdrFormat::Srgb8,
    family_sphere: true,
    loop_bounding: true,
};

static ODST: RenderRules = RenderRules {
    game: Some(GameId::Halo3Odst),
    materials: &MaterialPassRules::ODST,
    shadows: &ShadowRules::ODST,
    picture: &PictureRules::ODST,
    decorators: &DecoratorDrawRules::ODST,
    stipple: Some(StippleMode::OdstPairs),
    hdr: HdrFormat::Srgb8,
    family_sphere: true,
    loop_bounding: true,
};

static REACH: RenderRules = RenderRules {
    game: Some(GameId::HaloReach),
    materials: &MaterialPassRules::REACH,
    shadows: &ShadowRules::REACH,
    picture: &PictureRules::REACH,
    decorators: &DecoratorDrawRules::REACH,
    stipple: Some(StippleMode::Reach { inverted: false }),
    hdr: HdrFormat::Packed,
    family_sphere: true,
    loop_bounding: true,
};

static HALO4: RenderRules = RenderRules {
    game: Some(GameId::Halo4),
    materials: &MaterialPassRules::HALO4,
    shadows: &ShadowRules::HALO4,
    picture: &PictureRules::HALO4,
    decorators: &DecoratorDrawRules::HALO4,
    stipple: Some(StippleMode::Halo4 { inverted: false }),
    hdr: HdrFormat::Packed,
    family_sphere: true,
    loop_bounding: true,
};

static H2A: RenderRules = RenderRules {
    game: Some(GameId::Halo2Amp),
    materials: &MaterialPassRules::H2A,
    shadows: &ShadowRules::H2A,
    picture: &PictureRules::H2A,
    decorators: &DecoratorDrawRules::H2A,
    stipple: Some(StippleMode::Halo4 { inverted: false }),
    hdr: HdrFormat::Packed,
    family_sphere: true,
    loop_bounding: true,
};

static PLAIN: RenderRules = RenderRules {
    game: None,
    materials: &MaterialPassRules::PLAIN,
    shadows: &ShadowRules::PLAIN,
    picture: &PictureRules::PLAIN,
    decorators: &DecoratorDrawRules::PLAIN,
    stipple: None,
    hdr: HdrFormat::Unused,
    family_sphere: false,
    loop_bounding: true,
};
