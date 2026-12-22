//! What a game's sky does for the level under it: which light stands in for
//! missing lightmap data, whether a planar fog or a cloud shadow takes part,
//! and when the patchy fog moves (`GameRules::sky`).

use crate::scenario::scenario_sky::DefaultSkyRule;

/// The sky's rules of one game.
#[derive(Clone, Copy, Debug)]
pub struct SkyRules {
    pub patchy_advance: PatchyAdvance,
    /// Reach on: a planar fog far below stops the camera's light terms.
    pub planar: bool,
    /// Reach on: the cloud shadow of `skies[0]`, whose sun row holds
    /// `1 / max(z, 0.001)`. The decorators' `v_cloud_motion` comes from the
    /// same sky, by `ScenarioSky::cloud`'s scale, speed and direction:
    /// `(0, 1 / max(scale, 1), cos(a) · t · speed / scale', sin(a) · t ·
    /// speed / scale')`.
    pub cloud: bool,
    pub default_light: DefaultSkyRule,
}

impl SkyRules {
    pub const HALO1: Self = Self::PLAIN;

    pub const HALO2: Self = Self::PLAIN;

    pub const HALO3: Self = Self { default_light: DefaultSkyRule::FirstVisible, ..Self::PLAIN };

    pub const ODST: Self = Self { default_light: DefaultSkyRule::FirstEntry, ..Self::PLAIN };

    pub const REACH: Self =
        Self { patchy_advance: PatchyAdvance::WhenDrawnAndNear, planar: true, cloud: true, default_light: DefaultSkyRule::ClusterThenBsp };

    pub const HALO4: Self = Self { default_light: DefaultSkyRule::Bsp, ..Self::REACH };

    pub const H2A: Self = Self::HALO4;

    /// A game whose levels are not drawn here.
    pub const PLAIN: Self =
        Self { patchy_advance: PatchyAdvance::WhenDrawn, planar: false, cloud: false, default_light: DefaultSkyRule::None };
}

/// When a view's patchy fog moves. Its state stands still while no fog is
/// drawn, in every game (Halo 3 `0x1405C7A90`, ODST the same).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchyAdvance {
    /// Halo 3, ODST.
    WhenDrawn,
    /// Reach, Halo 4, Halo 2 Anniversary: also not while the eye is far
    /// above the fog.
    WhenDrawnAndNear,
}
