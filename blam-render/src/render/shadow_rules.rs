//! What differs between the games in who casts a shadow, how its map is made
//! and what it darkens, as constants. `RenderRules::shadows` points at the
//! game's set; the code that reads them is one for all games.
//!
//! Numbers of a level (`performance_throttles`) come first where it has them:
//! every `limit` here stands in for a level that names no throttle tag.
//!
//! `S` marks addresses of a game's Sapien, `T` of its tag test, `X` of the
//! 360 build.

use blam_sim::render::rasterizer_performance_throttles::{BudgetRestore, BudgetRules};
use blam_sim::render::render_lightmap_shadows::{DeadShadow, ObjectShadowRules, ShadowAlpha, ShadowSide};
use blam_sim::render::render_lights::{LightChoiceRules, LightOrder};

use crate::rasterizer::rasterizer_states::CullKey;
use crate::render::render_shadow_pass::{AngleFade, ApplyInside, ApplyTargets, CasterBias, ShadowApplyRules};

/// One game's shadows and the choice of its lights.
#[derive(Clone, Copy, Debug)]
pub struct ShadowRules {
    /// Shadows of objects with a depth map. `None`: Halo CE and Halo 2, which
    /// have their own kind (`classic`), and games without any.
    pub object: Option<ObjectShadowRules>,
    pub classic: Option<ClassicShadowRules>,
    pub apply: ShadowApplyRules,
    /// Maps of single lights. `None`: the game's lights cast no shadow.
    pub lamp: Option<LampShadowRules>,
    pub lights: LightChoiceRules,
    /// Objects have a map of their own that falls on themselves only. Off in
    /// Reach: there the object's one map falls on it too.
    pub self_shadow: bool,
    /// The sun draws live maps in slices of the view's depth.
    pub sun_cascades: bool,
    pub ssao: SsaoKind,
}

/// Halo CE and Halo 2: the caster's outline as a picture, blurred, and drawn
/// over the triangles below it. No depth is compared.
#[derive(Clone, Copy, Debug)]
pub struct ClassicShadowRules {
    /// Side of a map in texels.
    pub side: u32,
    /// What the map is cleared to: the value of "no shadow".
    pub clear: f32,
    /// Most maps of one view.
    pub casters: usize,
    /// Reach of the taps of each blur pass, in texels.
    pub blur: &'static [f32],
    pub darkening: f32,
    pub fade: ShadowAlpha,
}

/// The map of one light.
#[derive(Clone, Copy, Debug)]
pub struct LampShadowRules {
    /// Side in texels, and the side in a cinematic.
    pub side: u32,
    pub cinematic_side: u32,
    /// The least near plane in world units. A light's own counts where it is
    /// farther out (start of its cone, Halo 4's `shadow near` or a hundredth
    /// of its reach).
    pub near: f32,
    /// What the caster is pushed back by: a share of the depth range, and per
    /// unit of its slope.
    pub bias: f32,
    pub slope: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SsaoKind {
    None,
    /// Two blurred passes from depth and normal (S 0x140845880).
    Halo3,
    /// Its own `global ssao` definition, and the mask shared with the shadows.
    ReachHdao,
}

/// The camera's share of who casts: a caster out of view still counts while a
/// ball of three times its radius meets the view (Reach S 0x140A53F80). Halo 4
/// and H2A have no such ball.
const SPHERE_SCALE: f32 = 3.0;

/// Texels of an object's map: `clamp(int(512 x resolution), 16, 512)`, never
/// rounded (Halo 3 S 0x140829D34, ODST S 0x1408B6DBD, Reach S 0x140BA94F0,
/// Halo 4 S 0x140C3CAF0).
const SIDE: ShadowSide = ShadowSide { surface: 512.0, least: 16, most: 512, high_quality: false };

/// Halo 3, ODST, Halo 4 and H2A: the scale multiplies the distance in the
/// fade, so it grows while too many cast and eases back to 1 (Halo 4
/// S 0x140BFC4A0). Between the limit and one below it stands still; without
/// that a full view would flicker.
const fn growing_budget(limit: usize) -> BudgetRules {
    BudgetRules { limit, over_twice: 1.1, over: 1.01, restore: BudgetRestore::Blend { keep: 0.99, add: 0.01 }, least: 1.0, most: f32::MAX, dead_band: 1 }
}

/// Reach: the scale multiplies the distance at which the shadow is gone, so it
/// shrinks (X 0x852106BC, 0x852106C0, 0x852106C4).
const REACH_BUDGET: BudgetRules =
    BudgetRules { limit: 5, over_twice: 0.9, over: 0.985, restore: BudgetRestore::Times(1.01), least: 0.000_1, most: 1.0, dead_band: 1 };

/// Halo 3 and ODST. The direction is turned down and falls at least 0.1
/// (Halo 3 S 0x140814F30, ODST S 0x1408B16EB). A dead biped's shadow goes from 2
/// to 3 seconds after its death, one placed dead counting from when it is made
/// (Halo 3 S 0x140815A10, ODST S 0x1408B19F0): at rest it has none.
const HALO3_OBJECT: ObjectShadowRules = ObjectShadowRules {
    direction_floor: Some(-0.1),
    sphere_scale: Some(SPHERE_SCALE),
    budget: growing_budget(5),
    alpha: ShadowAlpha::Halo3,
    side: SIDE,
    dead: DeadShadow::None,
};

/// Halo 4 and H2A: at least 0.4 down (Halo 4 S 0x140BD6120, H2A S 0x140BD5F5A).
/// The distance of a dead unit counts three times (Halo 4 S 0x140ADEA43).
const HALO4_OBJECT: ObjectShadowRules = ObjectShadowRules {
    direction_floor: Some(-0.4),
    sphere_scale: None,
    budget: growing_budget(4),
    alpha: ShadowAlpha::Halo4,
    side: SIDE,
    dead: DeadShadow::Distance(3.0),
};

/// Halo 3 and ODST: the whole bias belongs to the caster (Halo 3 S 0x1416108D0
/// and 0x1416108D4, ODST S 0x1416F7130 and 0x1416F7134), which culls its back
/// faces as any draw does. The four shaders of the apply compare every tap
/// with the depth of the place itself; only `shadow_apply`, which nothing
/// runs, has a slope. The darkness follows the cosine toward the light.
const HALO3_APPLY: ShadowApplyRules = ShadowApplyRules {
    caster: CasterBias { constant: 0.003, slope: 1.414, cull: CullKey::BACK },
    compare_bias: 0.0,
    angle: AngleFade::Contrast,
    writes: ApplyTargets::Lit,
    inside: ApplyInside::DrawBackFaces,
};

/// Halo 4 and H2A: bias S 0x14277E76C and slope S 0x14277E770, back faces
/// culled (S 0x140C7E310). The darkness follows `0.65 + 5 x cosine`.
const HALO4_APPLY: ShadowApplyRules = ShadowApplyRules {
    caster: CasterBias { constant: 1e-4, slope: 1.414, cull: CullKey::BACK },
    compare_bias: 0.0,
    angle: AngleFade::Ambient,
    writes: ApplyTargets::Mask,
    inside: ApplyInside::DrawBackFaces,
};

/// Halo CE and Halo 2 draw over the receivers' own triangles: nothing is
/// compared, no angle counts, and the lit picture itself is darkened.
const fn classic_apply(cull: CullKey) -> ShadowApplyRules {
    ShadowApplyRules {
        caster: CasterBias { constant: 0.0, slope: 0.0, cull },
        compare_bias: 0.0,
        angle: AngleFade::None,
        writes: ApplyTargets::Lit,
        inside: ApplyInside::DrawBackFaces,
    }
}

/// Lights in the order of the list, none cut.
const LISTED: LightChoiceRules = LightChoiceRules { order: LightOrder::Listed, budget: None, cheap_cap: 0, cut: None, fade_scale: 1.0 };

/// Halo 3 and ODST: by priority, with fades over time. The order alone caps
/// them, by the level's throttles.
const FADING: LightChoiceRules = LightChoiceRules { order: LightOrder::Fading, ..LISTED };

/// Halo 4 and H2A: the scale multiplies the camera's distance in each light's
/// fade (Halo 4 S 0x140C5E6A0 and 0x140C5BB20). Screen lights and forward
/// lights step a scale each (S 0x140C5E8DB, 0x140C5E8F9). 20 is the limit of
/// most levels of both kits.
///
/// A light that the level's lighting info places is off past its `fade out
/// distance`; the load step makes that 255 where it and `fade start distance`
/// are both 0 (Halo 4 S 0x1406E0550 and 0x1412FBEB0, H2A S 0x1406DEC40 and
/// 0x1412FAA30). Lights that hang on objects have no such cut.
const HALO4_LIGHTS: LightChoiceRules = LightChoiceRules { budget: Some(growing_budget(20)), cut: Some(255.0), ..LISTED };

/// Halo 4 and H2A: 512, or 800 in a cinematic (Halo 4 S 0x140C5F9B0); bias T
/// 0x1424A2884, slope T 0x1424A2888. A light adds its own `shadow bias offset`.
const HALO4_LAMP: LampShadowRules = LampShadowRules { side: 512, cinematic_side: 800, near: 1e-4, bias: 1e-4, slope: 1.414 };

/// Halo 3 (S 0x14085E750, mode 4: 0x141610A20, 0x141610A24) and ODST
/// (S 0x1408C8FD0: 0x1416F7280, 0x1416F7284).
const HALO3_LAMP: LampShadowRules = LampShadowRules { side: 512, cinematic_side: 512, near: 1e-3, bias: 0.000_8, slope: 1.414 };

impl ShadowRules {
    /// Every visible object that casts draws its map each frame (S 0x505690);
    /// the game sets no number, and its list of objects in view ends at 512
    /// (S 0x66FAC0). The map is black where nothing casts; the blur is one
    /// pass of four taps half a texel off, a 3 x 3 tent (T 0x85D740). The
    /// caster's `two-sided` parts are not culled.
    pub const HALO1: Self = Self {
        object: None,
        classic: Some(ClassicShadowRules { side: 128, clear: 0.0, casters: 512, blur: &[0.5], darkening: 1.0, fade: ShadowAlpha::Halo1 }),
        apply: classic_apply(CullKey::BACK),
        lamp: None,
        lights: LISTED,
        self_shadow: false,
        sun_cascades: false,
        ssao: SsaoKind::None,
    };

    /// 256 texels (T 0x6BA7F0), white where nothing casts, two blur passes
    /// with a tap reach of 1 and 1.5 texels, each at half strength. The
    /// tracker keeps **four** casters at full strength (S 0x813300); the
    /// others fade out within 20 frames, so more than four draw for a moment,
    /// and `casters` is the room for them. Lights: maps of 1,024 (S 0x800E40),
    /// biased by the light's own `shadow tap bias` alone.
    pub const HALO2: Self = Self {
        object: None,
        classic: Some(ClassicShadowRules { side: 256, clear: 1.0, casters: 8, blur: &[1.0, 1.5], darkening: 1.0, fade: ShadowAlpha::Halo2 }),
        apply: classic_apply(CullKey::NONE),
        lamp: Some(LampShadowRules { side: 1024, cinematic_side: 1024, near: 1e-3, bias: 0.0, slope: 0.0 }),
        lights: LISTED,
        self_shadow: false,
        sun_cascades: false,
        ssao: SsaoKind::None,
    };

    pub const HALO3: Self = Self {
        object: Some(HALO3_OBJECT),
        classic: None,
        apply: HALO3_APPLY,
        lamp: Some(HALO3_LAMP),
        lights: FADING,
        self_shadow: true,
        sun_cascades: false,
        ssao: SsaoKind::Halo3,
    };

    /// Halo 3's, without its ambient occlusion: the shaders are named
    /// `(UNUSED)` and no pass runs them (S 0x1408CCA80).
    pub const ODST: Self = Self { ssao: SsaoKind::None, ..Self::HALO3 };

    /// The direction falls at least 0.1 (S 0x140B77C30). With high quality
    /// shadows a map has twice the side. The shadow of a dead unit is gone at
    /// 0.3 of its distance. The caster's bias is that of its `model` tag; the
    /// pair here is what the load step puts in for a slope of 0
    /// (T 0x140283E60). At most 120 cheap lights, in list order
    /// (S 0x140B95610).
    pub const REACH: Self = Self {
        object: Some(ObjectShadowRules {
            direction_floor: Some(-0.1),
            sphere_scale: Some(SPHERE_SCALE),
            budget: REACH_BUDGET,
            alpha: ShadowAlpha::Reach,
            side: ShadowSide { high_quality: true, ..SIDE },
            dead: DeadShadow::Reach(0.3),
        }),
        classic: None,
        apply: ShadowApplyRules {
            caster: CasterBias { constant: 0.002, slope: 1.414, cull: CullKey::BACK },
            compare_bias: 0.0,
            angle: AngleFade::Ambient,
            writes: ApplyTargets::Mask,
            inside: ApplyInside::DrawBackFaces,
        },
        lamp: Some(LampShadowRules { side: 512, cinematic_side: 512, near: 0.05, bias: 0.003, slope: 1.414 }),
        lights: LightChoiceRules { order: LightOrder::Priority, cheap_cap: 120, ..LISTED },
        self_shadow: false,
        sun_cascades: false,
        ssao: SsaoKind::ReachHdao,
    };

    pub const HALO4: Self = Self {
        object: Some(HALO4_OBJECT),
        classic: None,
        apply: HALO4_APPLY,
        lamp: Some(HALO4_LAMP),
        lights: HALO4_LIGHTS,
        self_shadow: true,
        sun_cascades: true,
        ssao: SsaoKind::None,
    };

    /// Halo 4's: the same functions with the same numbers.
    pub const H2A: Self = Self::HALO4;

    /// Halo 5 and Campaign Evolved: the plain look has no shadows.
    pub const PLAIN: Self = Self {
        object: None,
        classic: None,
        apply: classic_apply(CullKey::NONE),
        lamp: None,
        lights: LISTED,
        self_shadow: false,
        sun_cascades: false,
        ssao: SsaoKind::None,
    };
}
