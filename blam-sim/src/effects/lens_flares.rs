//! Lens flares: the `lens_flare` tag as every game keeps it, and what one
//! flare draws and tests in a view.
//!
//! A flare is a row of sprites on the line from the flare through the middle
//! of the screen. Its first reflection, the corona, turns with the view. How
//! bright it is hangs on its distance, on the angle it is seen from, and on how
//! much of a square at its place the world leaves uncovered.
//!
//! The arithmetic comes in three kinds ([`FlareMath`]): Halo CE's
//! ([`level_flare`]), Halo 2's ([`flares`]) and that of the five games after
//! them ([`lens_flares_halo4`], their reflections read by
//! [`lens_flares_gen3`]). What a game does its own way stands in
//! [`FlareRules`]. Nothing here draws: a renderer gets [`FlareSprite`]s and
//! [`FlareSquare`]s in world space and counts the squares' samples itself.

use std::f32::consts::{PI, TAU};
use std::sync::Arc;

use blam_tags::math::color_math::RgbInterpolation;
use blam_tags::math::real_math::{cross, dot, minus, plus};
use blam_tags::{TagFunction, TagLoadError, TagReferenceAt, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::effects::{lens_flares_gen3, lens_flares_halo4, lens_flares_speartest};
use crate::math::function_definitions::tag_function_at;
use crate::objects::lights_halo1::level_flare;
use crate::objects::lights_halo2::flares;
use crate::objects::object_functions::{FunctionName, FunctionsAt};
use crate::render::render_view::{Mat4, View, ViewFrame, mat_row, mat_vec, view_frame_of};
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::tag_fields::has_flag_in_any;
use crate::tag_files::tag_options_halo1::PeriodicFunction;
use blam_tags::bitmap::BitmapHeader;

/// Under this a tint power, a cutoff angle or an opacity counts as none.
pub(crate) const SMALLEST: f32 = 1e-4;

/// The `occlusion radius` that makes a flare the sun (Halo CE 0x850360, Halo 2
/// 0xA85830).
const SUN_RADIUS: f32 = 50.0;

// ---------------------------------------------------------------------------
// The games' rules

/// Whose arithmetic a game's flares follow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlareMath {
    Halo1,
    Halo2,
    /// Halo 3, ODST, Reach, Halo 4 and Halo 2 Anniversary's multiplayer.
    Later,
    /// The 1999 Halo CE: one sprite of a light ([`lens_flares_speartest`]).
    Speartest,
}

/// Where a reflection's radius and brightness come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlareBounds {
    /// The curves alone; Reach keeps the two bounds fields and reads neither.
    Unread,
    /// Halo 3 (H3 Sapien 0x1405C7D10): a reflection with any bound set draws
    /// by the bounds in place of its curves, through the legacy pass and
    /// unstretched. The rest draw by their curves.
    BeforeCurves,
    /// Halo CE, Halo 2 and ODST have no curves.
    Only,
}

/// The angles a flare's cone dims it between.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlareCone {
    /// Halo CE and Halo 2: between the angles' cosines
    /// ([`LensFlareDefinition::cones_cos`]), which their own arithmetic does.
    Cosines,
    /// Halo 4: none past the cutoff, dimmed from the falloff to it.
    Cutoff,
    /// Halo 3 (H3 Sapien 0x1408357D0): only a falloff over 1e-4 with a wider
    /// cutoff dims anything.
    WiderCutoff,
    /// ODST and Reach: any two angles that differ (Reach 0x14085B000).
    Unequal,
}

/// When a quad takes its size, which way it turns and which way up its picture
/// is: [`Self::axes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlareQuad {
    /// Halo 3 and Halo 4: sized, then turned clockwise, so it keeps its shape.
    SizedThenTurned,
    /// Halo 2: the same with the picture's top edge below (0xA9E7D0).
    SizedThenTurnedHeadDown,
    /// ODST: the unit square turned counterclockwise, then sized.
    TurnedThenSized,
    /// Halo CE and Reach: the unit square turned clockwise, then sized.
    TurnedBackThenSized,
}

/// How a reflection's pass reads its map and makes its hot center. Halo CE and
/// Halo 2 have a program of their own ([`FlareSprite::tint`],
/// [`FlareSprite::highlight`]) and read the map upright.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlarePass {
    /// The map upright, its green to the tint power.
    Upright,
    /// Halo 3's legacy system and ODST: the map on its side, each channel to
    /// the tint power times itself.
    Legacy,
    /// Reach: the map on its side, its green (at least 1e-5) to the power.
    SidewaysGreen,
}

/// How a flare's tested square is made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlareBox {
    /// It covers its inner share however small the flare is on screen, as
    /// `use simple occlusion box test` has it elsewhere.
    pub always_simple: bool,
    /// It is stretched as the reflection's picture is.
    pub keeps_aspect: bool,
    /// It turns with the flare without being asked to.
    pub always_turned: bool,
    /// Its sides in pixels take in the projection's scale (Reach 0x140B935C0
    /// multiplies by it; Halo 3 0x1408360F0 hands it out separately).
    pub projected: bool,
}

/// How the byte a flare shows follows its share from frame to frame: the part
/// of the way it goes in one ([`LensFlareDefinition::eased`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlareEasing {
    pub rise: f32,
    /// With `fade in more quickly`.
    pub quick_rise: f32,
    pub fall: f32,
    /// With `fade out more quickly`.
    pub quick_fall: f32,
    /// A share of 0 is shown at once.
    pub out_at_once: bool,
}

/// What a game's lens flares do their own way; the rest is shared.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlareRules {
    pub math: FlareMath,
    /// The reflection's field for a map of its own.
    pub bitmap_override: Option<&'static str>,
    pub bounds: FlareBounds,
    /// Curves also stretch a reflection's width and height.
    pub stretch_curves: bool,
    /// Reflections have the flags that lock, mirror and flip them and feed
    /// them how near the middle of the screen the flare is.
    pub placement_flags: bool,
    /// A reflection flagged `draw in world space instead of screen space` lies
    /// in the plane of its marker's left and up. Halo 3's tag has the flag and
    /// its draw does not read it.
    pub world_space: bool,
    /// Every reflection draws, or only the first.
    pub every_reflection: bool,
    /// Reflections flagged `disabled for debugging` are dropped on load. ODST
    /// and Reach have no such flag.
    pub drops_disabled: bool,
    /// Times the falloff function runs between one reflection's opacity and
    /// the next's.
    pub transitions: u32,
    /// Times a radius `scaled by occlusion factor` is scaled by it: as the
    /// parameters are worked out, and again in the draw.
    pub radius_scalings: u32,
    pub cone: FlareCone,
    /// What the corona's turn is divided by before `rotation function scale`
    /// multiplies it.
    pub corona_divisor: f32,
    /// The load puts the falloff angle into 0 to pi and the cutoff between it
    /// and pi.
    pub clamps_cone: bool,
    /// The power that stands in for one of at most 1e-4.
    pub default_tint_power: Option<f32>,
    /// Reach (0x14064EA60): only a reflection whose `version` is 0 or missing
    /// takes the default power, and then every power is one more.
    pub upgrades_unversioned: bool,
    pub quad: FlareQuad,
    pub pass: FlarePass,
    pub occlusion_box: FlareBox,
    /// `None`: the share is shown as it is counted.
    pub easing: Option<FlareEasing>,
}

/// A square that is tested at its own radius, upright.
const PLAIN_BOX: FlareBox =
    FlareBox { always_simple: false, keeps_aspect: false, always_turned: false, projected: false };

impl FlareRules {
    /// The draw MCC tag_test 0x839E40, the load steps 0x5A4040 and 0x5A4070,
    /// the easing 0x62BF70.
    pub const HALO1: Self = Self {
        math: FlareMath::Halo1,
        bitmap_override: None,
        bounds: FlareBounds::Only,
        stretch_curves: false,
        placement_flags: false,
        world_space: false,
        every_reflection: true,
        drops_disabled: false,
        transitions: 0,
        radius_scalings: 1,
        cone: FlareCone::Cosines,
        corona_divisor: TAU,
        clamps_cone: false,
        default_tint_power: None,
        upgrades_unversioned: false,
        quad: FlareQuad::TurnedBackThenSized,
        pass: FlarePass::Upright,
        occlusion_box: PLAIN_BOX,
        easing: Some(FlareEasing { rise: 0.25, quick_rise: 0.25, fall: 0.5, quick_fall: 0.5, out_at_once: true }),
    };

    /// The 1999 Halo CE, whose flares are of its lights: `blambeta.exe`
    /// 0x467620.
    pub const SPEARTEST: Self = Self { math: FlareMath::Speartest, quad: FlareQuad::SizedThenTurned, easing: None, ..Self::HALO1 };

    /// The draw 0xA98030, the load step 0xA85830, the easing 0xAA2760.
    pub const HALO2: Self = Self {
        math: FlareMath::Halo2,
        corona_divisor: PI,
        quad: FlareQuad::SizedThenTurnedHeadDown,
        easing: Some(FlareEasing { rise: 0.125, quick_rise: 0.5, fall: 0.5, quick_fall: 0.9375, out_at_once: false }),
        ..Self::HALO1
    };

    /// The load steps 0x1405C7D10 and 0x1405C8070, the parameters 0x1408357D0,
    /// the draw 0x140836330.
    pub const HALO3: Self = Self {
        math: FlareMath::Later,
        bitmap_override: Some("bitmapOverride"),
        bounds: FlareBounds::BeforeCurves,
        stretch_curves: true,
        placement_flags: true,
        world_space: false,
        every_reflection: true,
        drops_disabled: true,
        transitions: 2,
        radius_scalings: 1,
        cone: FlareCone::WiderCutoff,
        corona_divisor: PI,
        clamps_cone: false,
        default_tint_power: Some(4.0),
        upgrades_unversioned: false,
        quad: FlareQuad::SizedThenTurned,
        pass: FlarePass::Upright,
        occlusion_box: PLAIN_BOX,
        easing: None,
    };

    /// The load step 0x140650F40, the parameters 0x1408C31B0, the draw
    /// 0x1408C3900.
    pub const ODST: Self = Self {
        bitmap_override: None,
        bounds: FlareBounds::Only,
        stretch_curves: false,
        placement_flags: false,
        every_reflection: false,
        drops_disabled: false,
        transitions: 1,
        radius_scalings: 2,
        cone: FlareCone::Unequal,
        clamps_cone: true,
        quad: FlareQuad::TurnedThenSized,
        pass: FlarePass::Legacy,
        occlusion_box: FlareBox { always_simple: true, keeps_aspect: true, always_turned: true, projected: true },
        ..Self::HALO3
    };

    /// The load steps 0x14064EA60 and 0x14064EAA0, the parameters 0x140B92DE0,
    /// the draw 0x140B93860.
    pub const REACH: Self = Self {
        bitmap_override: None,
        bounds: FlareBounds::Unread,
        stretch_curves: false,
        placement_flags: false,
        drops_disabled: false,
        transitions: 1,
        radius_scalings: 2,
        cone: FlareCone::Unequal,
        clamps_cone: true,
        default_tint_power: Some(4.0),
        upgrades_unversioned: true,
        quad: FlareQuad::TurnedBackThenSized,
        pass: FlarePass::SidewaysGreen,
        occlusion_box: FlareBox { keeps_aspect: true, projected: true, ..PLAIN_BOX },
        ..Self::HALO3
    };

    /// The load step 0x1406E91A0, the draw 0x140C2AC80.
    pub const HALO4: Self = Self {
        bitmap_override: Some("bitmap override"),
        bounds: FlareBounds::Unread,
        world_space: true,
        transitions: 1,
        cone: FlareCone::Cutoff,
        clamps_cone: true,
        default_tint_power: None,
        ..Self::HALO3
    };

    /// Halo 4's code, function by function: the load step 0x1406E7890.
    pub const H2A: Self = Self::HALO4;

    /// A game whose flares were not read: Halo 4's shape, the widest.
    pub const PLAIN: Self = Self::HALO4;

    /// What `radius scaled by occlusion factor` leaves of a radius at
    /// `opacity`: half of it at none, and all of that again by the opacity
    /// where the draw scales it once more.
    pub fn occluded_radius(&self, opacity: f32) -> f32 {
        let share = (opacity * 0.5 + 0.5).clamp(0.0, 1.0);
        if self.radius_scalings > 1 { share * opacity } else { share }
    }
}

impl FlareCone {
    /// The share of its brightness a flare keeps seen `angle` off its
    /// forward, between its falloff and cutoff angles (all in radians).
    pub fn share(self, falloff: f32, cutoff: f32, angle: f32) -> f32 {
        let dimmed = || 1.0 - ((angle - falloff) / (cutoff - falloff)).clamp(0.0, 1.0);
        match self {
            Self::Cosines => 1.0,
            Self::Cutoff if cutoff <= SMALLEST => 1.0,
            Self::Cutoff if angle > cutoff => 0.0,
            Self::Cutoff | Self::WiderCutoff if cutoff <= falloff => 1.0,
            Self::Cutoff => dimmed(),
            Self::WiderCutoff if falloff > SMALLEST => dimmed(),
            Self::WiderCutoff => 1.0,
            Self::Unequal if falloff != cutoff && angle > falloff => dimmed(),
            Self::Unequal => 1.0,
        }
    }
}

impl FlareQuad {
    /// Where the middle of a sprite's right edge and of its top edge lie from
    /// its center, as its picture has them (u 1 and v 0), along the view's
    /// right and up. The whole quad follows: the corner with coordinates
    /// `(u, v)` is at `right * (2u - 1) + top * (1 - 2v)`.
    pub fn axes(self, [width, height]: [f32; 2], rotation: f32) -> [[f32; 2]; 2] {
        let (sine, cosine) = rotation.sin_cos();
        match self {
            Self::SizedThenTurned => [[width * cosine, -width * sine], [height * sine, height * cosine]],
            Self::SizedThenTurnedHeadDown => [[width * cosine, -width * sine], [-height * sine, -height * cosine]],
            Self::TurnedThenSized => [[width * cosine, height * sine], [-width * sine, height * cosine]],
            Self::TurnedBackThenSized => [[width * cosine, -height * sine], [width * sine, height * cosine]],
        }
    }
}

// ---------------------------------------------------------------------------
// The definition

/// A `lens_flare` tag as its game's load leaves it.
#[derive(Debug, Clone)]
pub struct LensFlareDefinition {
    pub tag: TagReference,
    pub rules: &'static FlareRules,
    pub flags: FlareFlags,
    /// `falloff angle` and `cutoff angle`, radians: full inside the first, gone
    /// outside the second.
    pub cones: [f32; 2],
    /// Their cosines, which Halo CE and Halo 2 compare.
    pub cones_cos: [f32; 2],
    /// `near fade begin distance` and `near fade end distance`, from Halo 3 on.
    pub near_fade: [f32; 2],
    /// `near fade distance` (brightest) and `far fade distance` (gone).
    pub far_fade: [f32; 2],
    /// `falloff function`: how the share seen becomes an opacity from Halo 3
    /// on, and how an effect's flare dims over its event from Halo 2 on.
    pub falloff: u8,
    pub occlusion: FlareOcclusion,
    pub rotation: CoronaRotation,
    pub rotation_scale: f32,
    /// The first reflection's stretch in Halo CE and Halo 2; 1 later.
    pub corona_scale: [f32; 2],
    pub reflections: Vec<FlareReflection>,
    pub bitmap: Option<TagReference>,
    /// By time and by age. Halo 2 has one curve each, in the time slot; Halo CE
    /// none.
    pub brightness: [Option<Arc<TagFunction>>; 2],
    /// Halves of a turn that are added to the corona's, or to every
    /// reflection's from Halo 3 on.
    pub turn: [Option<Arc<TagFunction>>; 2],
    pub color: [Option<FlareColorCurve>; 2],
    /// Halo 2: every instance runs on the same clock. Without it each has its
    /// own offset ([`RunningFlare::sprites`](crate::effects::flare_world::RunningFlare::sprites)).
    pub synchronized: bool,
    /// The 1999 Halo CE: what the attachment that hangs it makes of it. A
    /// definition of its own for each attachment.
    pub attached: Option<lens_flares_speartest::AttachedLight>,
}

/// A `lens_flare`'s `flags`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlareFlags {
    /// Halo CE and Halo 2: the flag, or an `occlusion radius` of 50.
    pub sun: bool,
    pub no_occlusion_test: bool,
    pub first_person_only: bool,
    pub third_person_only: bool,
    pub scale_by_marker: bool,
    pub rotate_occlusion_box: bool,
    pub simple_occlusion_box: bool,
    pub no_opacity_feedback: bool,
    /// Not `don't autofade`: an effect's flare loses color with its age. From
    /// Halo 3 on. Its scale falls by its falloff either way.
    pub autofades: bool,
    /// `fade in more quickly` and `fade out more quickly`: Halo 2, whose
    /// [`FlareEasing`] they hurry.
    pub quick_fade_in: bool,
    pub quick_fade_out: bool,
    /// `lens flare not screen facing`, the 1999 Halo CE: its cone is measured
    /// against the way the view looks and not the way to the eye.
    pub against_view: bool,
}

/// The square whose uncovered part says how much of a flare is seen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlareOcclusion {
    pub size: OcclusionSize,
    /// `occlusion offset distance`, from Halo 3 on. Halo CE and Halo 2 move the
    /// square by its own radius.
    pub offset: f32,
    pub direction: OcclusionOffset,
    /// The share of the radius its inner part has: from Halo 3 on what a large
    /// flare tests alone, in Halo 2 a second square under the first. 1 for
    /// none.
    pub inner_scale: f32,
}

/// How large the tested square is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OcclusionSize {
    /// Halo CE and Halo 2: `occlusion radius`, world units.
    Radius(f32),
    /// From Halo 3 on: as large as this reflection. `None`: the one the tag
    /// names was left out, and the last stands in.
    Reflection(Option<u16>),
}

/// One of a flare's `reflections`.
#[derive(Debug, Clone)]
pub struct FlareReflection {
    pub flags: ReflectionFlags,
    pub pass: FlarePass,
    /// Its own map in place of the flare's: Halo 3's and Halo 4's `bitmap
    /// override`.
    pub bitmap: Option<TagReference>,
    /// Which picture of its map; `None` where the map has none for it, and
    /// nothing is drawn.
    pub image: Option<u16>,
    /// The part of the picture it shows; `None` for all of it.
    pub frame: Option<FlareFrame>,
    /// Its picture's stretch from Halo 3 on ([`bitmap_aspect`]); 1 before.
    pub aspect: [f32; 2],
    /// On the axis: 0 at the flare, 0.5 in the middle of the screen, 1 as far
    /// beyond it.
    pub position: f32,
    /// The least and the most distance on screen from the flare, half the view
    /// being 1; no limits where both are 0.
    pub offset_bounds: [f32; 2],
    /// Radians.
    pub rotation_offset: f32,
    pub radius: FlareCurve,
    /// Its width's and its height's share of the radius.
    pub scale: [FlareCurve; 2],
    pub brightness: FlareCurve,
    pub color: ReflectionColor,
    pub modulation: f32,
    pub tint_power: f32,
}

/// A frame of a sprite sheet that a reflection shows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlareFrame {
    /// Of its left, top, right and bottom edge.
    pub uv: [f32; 4],
    /// Pixels wide and high.
    pub size: [f32; 2],
    /// How many pixels its middle lies to the right of the point it is placed
    /// by, and above.
    pub middle: [f32; 2],
}

/// A reflection's `flags`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReflectionFlags {
    /// `rotate from center of screen`, or `align rotation with screen center`.
    pub rotate_from_center: bool,
    /// The radius is multiplied by the flare's depth, so that it keeps its size
    /// on screen: `radius scaled by distance`, in Halo CE and Halo 2 `radius
    /// NOT scaled by distance`.
    pub radius_by_distance: bool,
    pub radius_by_occlusion: bool,
    pub occluded_by_solid_objects: bool,
    /// `ignore light color`, or `ignore external color`.
    pub ignore_light_color: bool,
    pub not_affected_by_inner_occlusion: bool,
    pub lock_x: bool,
    pub lock_y: bool,
    pub proximity_input: bool,
    pub mirror: bool,
    pub flip_u: bool,
    pub flip_v: bool,
    /// `draw in world space instead of screen space`.
    pub world_space: bool,
}

/// A reflection's own color.
#[derive(Debug, Clone)]
pub enum ReflectionColor {
    Constant([f32; 3]),
    Curve(Arc<TagFunction>),
    /// Halo CE's tint and what animates it
    /// ([`level_flare`]); colors are
    /// red, green, blue, alpha.
    Halo1 {
        tint: [f32; 4],
        lower: [f32; 4],
        upper: [f32; 4],
        interpolation: RgbInterpolation,
        function: PeriodicFunction,
        period: f32,
        phase: f32,
        /// `brightness scaled by`: none, rotation, rotation and strafing,
        /// distance from center.
        brightness_scaled_by: usize,
    },
}

/// What a reflection's radius, stretch or brightness follows as its input
/// (the flare's scale) grows.
#[derive(Debug, Clone)]
pub enum FlareCurve {
    Function(Arc<TagFunction>),
    /// The line from the lower bound at 0 to the upper at 1, past both ends.
    Bounds([f32; 2]),
    /// The same line, its value kept within 0 to 1.
    Fraction([f32; 2]),
}

impl FlareCurve {
    /// 1 whatever the input.
    pub(crate) const WHOLE: Self = Self::Bounds([1.0; 2]);

    /// The curve at `input`, `range` the function's second input.
    pub fn evaluate(&self, input: f32, range: f32) -> f32 {
        let line = |[lower, upper]: [f32; 2]| (upper - lower) * input + lower;
        match self {
            Self::Function(function) => function.evaluate(input, range),
            Self::Bounds(bounds) => line(*bounds),
            Self::Fraction(bounds) => line(*bounds).clamp(0.0, 1.0),
        }
    }
}

/// A flare's `time color` or `age color`: a color curve run by the clock or
/// the flare's age, or by the object function it names. The later games
/// evaluate it alike (`lens_flare_evaluate_parameters`: Ares
/// `render_lens_flares.cpp` 776-810, Reach 0x826A9978, Halo 4 0x83AE9730).
/// Halo 2's `color` names no function.
#[derive(Debug, Clone)]
pub struct FlareColorCurve {
    pub function: Arc<TagFunction>,
    pub input: FunctionName,
}

impl FlareColorCurve {
    /// The color at `clock` (game time or age). A curve that names an input
    /// reads that function of `functions`, 0 where it is off or missing, in
    /// place of the clock; `None`: the flare is no attachment of an object's
    /// own, and a light's or an effect's never reads the object.
    pub fn at(&self, clock: f32, functions: Option<FunctionsAt<'_>>) -> [f32; 3] {
        let input = match functions {
            Some(functions) if !self.input.is_none() => functions.get(self.input).or_zero(),
            _ => self.function.evaluate(clock, 0.0),
        };
        let color = self.function.evaluate_color(input, 1.0);
        [color.red, color.green, color.blue]
    }
}

/// A flare's `occlusion offset direction`: where its square lies from its
/// marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OcclusionOffset {
    /// Toward the eye; in Halo CE and Halo 2 against the view's forward.
    TowardViewer,
    MarkerForward,
    None,
}

impl OcclusionOffset {
    /// The option by name; `unnamed` for a value past the list.
    fn read(root: &TagStruct<'_>, unnamed: Self) -> Self {
        match &*root.option("occlusion offset direction") {
            "toward viewer" => Self::TowardViewer,
            "marker forward" => Self::MarkerForward,
            "none" => Self::None,
            _ => unnamed,
        }
    }
}

/// `rotation function`: how a corona turns against the view
/// ([`corona_rotation`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoronaRotation {
    None,
    RotationA,
    RotationB,
    RotationTranslation,
    Translation,
}

impl CoronaRotation {
    /// The option by name; [`Self::None`] for `none`, an unnamed value or no
    /// field.
    fn read(root: &TagStruct<'_>) -> Self {
        match &*root.option("rotation function") {
            "rotation A" => Self::RotationA,
            "rotation B" => Self::RotationB,
            "rotation-translation" => Self::RotationTranslation,
            "translation" => Self::Translation,
            _ => Self::None,
        }
    }
}

/// What a flare's reader asks for a reflection's picture: a bitmap and the
/// number the tag stores in; the image drawn and its stretch out. None where
/// the bitmap has no such image.
pub(crate) type PictureOf<'a> = dyn Fn(TagReferenceAt<'_>, u16) -> Option<(u16, [f32; 2])> + 'a;

impl RuntimeTag for LensFlareDefinition {
    type Params = ();
    /// Below a light, which holds its flare.
    const LAYER: u8 = layer::MATERIAL + 6;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let own = TagReference { group: Some(cx.key().group), path: cx.key().name.as_str().to_owned() };
        let rules = cx.rules().flares;
        if rules.math == FlareMath::Speartest {
            return lens_flares_speartest::read(cx, &tag.root(), own, rules);
        }
        let picture_of = |bitmap: TagReferenceAt<'_>, number: u16| {
            let header = cx.noted(cx.runtime::<BitmapHeader>(bitmap, &()))?;
            let (number, image) = header.image(u32::from(number), cx.rules().bitmaps.past_end)?;
            Some((u16::try_from(number).ok()?, bitmap_aspect(f32::from(image.width), f32::from(image.height))))
        };
        Ok(Self::read(&tag.root(), own, rules, &picture_of))
    }

    fn heap_bytes(&self) -> usize {
        self.reflections.capacity() * size_of::<FlareReflection>()
    }
}

impl LensFlareDefinition {
    /// The flare in `root` by `rules`, finished as its game's load does it.
    fn read(root: &TagStruct<'_>, tag: TagReference, rules: &'static FlareRules, picture_of: &PictureOf<'_>) -> Self {
        let bitmap = root.reference("bitmap");
        let (reflections, size) = match rules.math {
            FlareMath::Halo1 | FlareMath::Speartest => (level_flare::read_reflections(root, bitmap, picture_of), OcclusionSize::Radius(root.real("occlusion radius"))),
            FlareMath::Halo2 => (flares::read_reflections(root, bitmap, picture_of), OcclusionSize::Radius(root.real("occlusion radius"))),
            FlareMath::Later => {
                let (reflections, tested) = lens_flares_gen3::read_reflections(root, rules, bitmap, picture_of);
                (reflections, OcclusionSize::Reflection(tested))
            }
        };
        let [brightness, turn, color] = match rules.math {
            FlareMath::Halo1 | FlareMath::Speartest => [["", ""]; 3],
            FlareMath::Halo2 => [["brightness", ""], ["rotation", ""], ["color", ""]],
            FlareMath::Later => [["time brightness", "age brightness"], ["time rotation", "age rotation"], ["time color", "age color"]],
        };
        let corona_scale = match rules.math {
            FlareMath::Halo1 | FlareMath::Speartest => [root.real_or("horizontal scale", 1.0), root.real_or("vertical scale", 1.0)],
            FlareMath::Halo2 => {
                let scale = root.read_vec2("corona scale");
                [scale.i, scale.j]
            }
            FlareMath::Later => [1.0; 2],
        };
        let mut flare = Self {
            tag,
            rules,
            flags: FlareFlags::read(root, rules),
            cones: [root.real("falloff angle"), root.real("cutoff angle")],
            cones_cos: [1.0; 2],
            near_fade: match rules.math {
                FlareMath::Halo1 | FlareMath::Halo2 | FlareMath::Speartest => [0.0; 2],
                FlareMath::Later => [root.real("near fade begin distance"), root.real("near fade end distance")],
            },
            far_fade: [root.real("near fade distance"), root.real("far fade distance")],
            falloff: u8::try_from(root.int("falloff function")).unwrap_or(0),
            occlusion: FlareOcclusion {
                size,
                offset: root.real("occlusion offset distance"),
                direction: OcclusionOffset::read(
                    root,
                    match rules.math {
                        FlareMath::Halo2 => OcclusionOffset::None,
                        FlareMath::Halo1 | FlareMath::Later | FlareMath::Speartest => OcclusionOffset::TowardViewer,
                    },
                ),
                inner_scale: occlusion_inner_scale(root),
            },
            rotation: CoronaRotation::read(root),
            rotation_scale: root.real("rotation function scale"),
            corona_scale,
            reflections,
            bitmap: bitmap.map(|at| TagReference { group: Some(at.group), path: at.name.to_owned() }),
            brightness: brightness.map(|block| animation(root, block)),
            turn: turn.map(|block| animation(root, block)),
            color: color.map(|block| color_animation(root, block)),
            synchronized: match rules.math {
                // Its second `flags` field holds it.
                FlareMath::Halo2 => has_flag_in_any(*root, "flags", "synchronized"),
                FlareMath::Halo1 | FlareMath::Later | FlareMath::Speartest => true,
            },
            attached: None,
        };
        flare.postprocess();
        flare
    }

    /// `lens_flare_postprocess`: what the game's load does to the tag itself
    /// (Halo CE 0x5A4070, Halo 2 0xA85830, ODST 0x140650F40, Reach 0x14064EAA0,
    /// Halo 4 0x1406E91A0, Halo 2 Anniversary 0x1406E7890). What it does to the
    /// reflections is done as they are read.
    pub(crate) fn postprocess(&mut self) {
        if self.rules.clamps_cone {
            let falloff = if self.cones[0].is_nan() { 0.0 } else { self.cones[0].clamp(0.0, PI) };
            let cutoff = if self.cones[1].is_nan() { falloff } else { self.cones[1].clamp(falloff, PI) };
            self.cones = [falloff, cutoff];
        }
        self.cones_cos = self.cones.map(f32::cos);
        for scale in &mut self.corona_scale {
            if *scale == 0.0 {
                *scale = 1.0;
            }
        }
        if self.occlusion.size == OcclusionSize::Radius(SUN_RADIUS) {
            self.flags.sun = true;
        }
        // Neither a turn of nothing nor degrees typed as radians: a whole turn.
        if self.rules.math == FlareMath::Halo1 && (self.rotation_scale == 0.0 || self.rotation_scale == 360.0) {
            self.rotation_scale = TAU;
        }
    }

    /// The object functions its color curves name. Only an object's own
    /// attachment reads them.
    pub fn function_names(&self) -> impl Iterator<Item = FunctionName> + '_ {
        self.color.iter().flatten().map(|curve| curve.input).filter(|name| !name.is_none())
    }

    pub(crate) fn animates(&self) -> bool {
        self.attached.is_some_and(|light| light.animates()) || self.brightness[0].is_some() || self.turn[0].is_some() || self.color[0].is_some()
            || self.reflections.iter().any(|reflection| {
                matches!(&reflection.color, ReflectionColor::Halo1 { function, .. } if !function.is_constant())
            })
    }
}

impl FlareFlags {
    fn read(root: &TagStruct<'_>, rules: &FlareRules) -> Self {
        let set = |option: &str| root.has_flag("flags", option);
        let every_game = Self {
            no_occlusion_test: set("no occlusion test"),
            first_person_only: set("only render in first person"),
            third_person_only: set("only render in third person"),
            scale_by_marker: set("scale by marker"),
            ..Self::default()
        };
        match rules.math {
            FlareMath::Halo1 | FlareMath::Speartest => Self { sun: set("sun"), ..every_game },
            FlareMath::Halo2 => Self {
                sun: set("sun"),
                quick_fade_in: set("fade in more quickly"),
                quick_fade_out: set("fade out more quickly"),
                ..every_game
            },
            // ODST's tags have no flags for what its flares always do.
            FlareMath::Later => Self {
                rotate_occlusion_box: rules.occlusion_box.always_turned || set("rotate occlusion testing box with lens flare"),
                simple_occlusion_box: rules.occlusion_box.always_simple || set("use simple occlusion box test"),
                no_opacity_feedback: rules.every_reflection && set("no reflection opacity feedback"),
                autofades: !set("don't autofade"),
                ..every_game
            },
        }
    }
}

/// `occlusion inner radius scale`: Halo 2's, Halo 3's and ODST's options
/// (`none`, `1/2` to `1/64`), or the number the later games store. 1 where the
/// tag names none.
fn occlusion_inner_scale(root: &TagStruct<'_>) -> f32 {
    match &*root.option("occlusion inner radius scale") {
        "" => root.real_or("occlusion inner radius scale", 1.0),
        "1/2" => 0.5,
        "1/4" => 0.25,
        "1/8" => 0.125,
        "1/16" => 0.0625,
        "1/32" => 0.031_25,
        "1/64" => 0.015_625,
        _ => 1.0,
    }
}

/// The function of the one element of `root`'s animation block `block`; none
/// where the block is empty. The element holds a struct named `function`, and
/// that one the mapping of the same name; older layouts have the mapping in the
/// element itself.
fn animation(root: &TagStruct<'_>, block: &str) -> Option<Arc<TagFunction>> {
    if block.is_empty() {
        return None;
    }
    let element = root.elements(block).into_iter().next()?;
    let holder = element.descend("function").filter(|inner| inner.descend("function").is_some()).unwrap_or(element);
    tag_function_at(&holder, "function").map(Arc::new)
}

/// [`animation`] of a color: from Halo 3 on its struct `color animation` also
/// names the object function that runs it.
fn color_animation(root: &TagStruct<'_>, block: &str) -> Option<FlareColorCurve> {
    if block.is_empty() {
        return None;
    }
    let element = root.elements(block).into_iter().next()?;
    let Some(named) = element.descend("color animation") else {
        return Some(FlareColorCurve { function: animation(root, block)?, input: FunctionName::NONE });
    };
    Some(FlareColorCurve {
        function: Arc::new(tag_function_at(&named, "lens flare color mapping")?),
        input: FunctionName::of(named.string_id("Input Variable")),
    })
}

// ---------------------------------------------------------------------------
// One flare in one view

/// One flare as it stands at a moment, in world space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlareInput {
    pub position: [f32; 3],
    /// Unit length, as is [`Self::up`].
    pub forward: [f32; 3],
    pub up: [f32; 3],
    /// The light's color or the attachment's change color.
    pub color: [f32; 3],
    /// The value its reflections' curves and bounds read.
    pub scale: f32,
    /// From Halo 3 on what the age curves read: a light's seconds, an effect's
    /// flare's share of its event. In Halo 2, which has no such curves, the part
    /// it has faded out by, 1 nothing: only a sky's flares fade.
    pub age: f32,
    /// What the reflections' radii are multiplied by: the scale of the marker's
    /// matrix, and 1 for a flare whose game does not take that.
    pub light_scale: f32,
}

/// One quad, ready to place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlareSprite {
    pub center: [f32; 3],
    /// Half its width and height, in world units. A negative one mirrors the
    /// picture along that side.
    pub extent: [f32; 2],
    /// Radians, about the view axis, as [`FlareQuad::axes`] turns it.
    pub rotation: f32,
    /// [`FlareQuad::axes`] of a reflection that lies in the world and does not
    /// face the view, in the place of `extent` and `rotation`.
    pub world_axes: Option<[[f32; 2]; 2]>,
    pub color: [f32; 3],
    pub alpha: f32,
    /// Which image of its reflection's map.
    pub image: usize,
    /// Halo 2: how strongly the map's brightest parts run to white.
    pub highlight: Option<f32>,
    /// From Halo 3 on: how the map's own color adds, and the power that takes
    /// it to. Halo CE: the tint factor and 6 (`fx/widget_sprite.psh`
    /// `main_T0_P0`, `rgb = t^6 * factor + c * t`).
    pub tint: Option<[f32; 2]>,
    /// Halo 2: whether the world's depth hides it.
    pub depth_tested: bool,
    /// Which of the flare's reflections: its map, its pass and what the share
    /// that is seen still does to it.
    pub reflection: u16,
}

/// A square facing the view whose depth samples say how much of a flare is
/// seen, in world space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlareSquare {
    /// Where it is tested, moved by [`Self::offset`] already. Halo 2's `sun`
    /// ([`FlareFlags::sun`]) is tested on the far plane behind it.
    pub center: [f32; 3],
    /// Half a side. From Halo 3 on with the inner share for its size on screen;
    /// a side outside the screen is not cut off (Halo 3 0x140836BB0, ODST
    /// 0x1408C3900). Where [`FlareBox::keeps_aspect`] is set its two sides take
    /// the tested reflection's [`FlareReflection::aspect`].
    pub radius: f32,
    /// How far from the flare it was moved.
    pub offset: f32,
}

impl LensFlareDefinition {
    /// Adds the sprites of one flare in one view to `out`, none where
    /// [`Self::accepts`] refuses it. `time` is the clock of its curves,
    /// `functions` the object's that carries it. A light's or an effect's flare
    /// never reads those:
    /// [`RunningFlare::sprites`](crate::effects::flare_world::RunningFlare::sprites)
    /// knows which is which.
    ///
    /// `share` is the part of the flare that is seen. At 1 nothing of what the
    /// share does is done, from Halo 3 on not even the falloff function's
    /// easing of it, so whoever counts on the GPU does all of that there. In
    /// Halo 2 uses this share for both squares. Use
    /// [`RunningFlare::sprites_at_input`](crate::effects::flare_world::RunningFlare::sprites_at_input)
    /// when their results differ.
    pub fn sprites(&self, input: &FlareInput, functions: FunctionsAt<'_>, view: &View, time: f64, share: f32, out: &mut Vec<FlareSprite>) {
        self.sprites_read_by(input, Some(functions), view, time, [share; 2], out);
    }

    /// [`Self::sprites`], `functions` none for a flare that reads no object.
    pub(crate) fn sprites_read_by(
        &self,
        input: &FlareInput,
        functions: Option<FunctionsAt<'_>>,
        view: &View,
        time: f64,
        shares: [f32; 2],
        out: &mut Vec<FlareSprite>,
    ) {
        let [share, outer] = if self.flags.no_occlusion_test { [1.0; 2] } else { shares };
        if share <= 0.0 && (self.rules.math != FlareMath::Halo2 || outer <= 0.0) {
            return;
        }
        let camera = FlareCamera::of(view);
        if !self.accepts_from(input, &camera) {
            return;
        }
        match self.rules.math {
            FlareMath::Halo1 => level_flare::sprites(self, input, &camera, time, share, out),
            FlareMath::Halo2 => flares::sprites(self, input, &camera, time, [share, outer], out),
            FlareMath::Later => lens_flares_halo4::sprites(self, input, functions, &camera, time, share, out),
            FlareMath::Speartest => lens_flares_speartest::sprites(self, input, &camera, out),
        }
    }

    /// The squares whose depth samples are counted; Halo 2 has an inner one
    /// too. Both `None`: the flare takes no test, or is not in front of the eye.
    pub fn patches(&self, input: &FlareInput, view: &View) -> [Option<FlareSquare>; 2] {
        if self.flags.no_occlusion_test {
            return [None; 2];
        }
        let camera = FlareCamera::of(view);
        if !self.accepts_from(input, &camera) {
            return [None; 2];
        }
        match self.rules.math {
            FlareMath::Halo1 => [level_flare::square(self, input, &camera), None],
            FlareMath::Halo2 => flares::squares(self, input, &camera),
            FlareMath::Later => [lens_flares_halo4::square(self, input, &camera), None],
            FlareMath::Speartest => [None; 2],
        }
    }

    /// Whether the flare is submitted to this view: its distance and angle
    /// limits, its brightness, and whom it is for. False: neither counted nor
    /// drawn. Every view here is a third person's.
    pub fn accepts(&self, input: &FlareInput, view: &View) -> bool {
        self.accepts_from(input, &FlareCamera::of(view))
    }

    fn accepts_from(&self, input: &FlareInput, camera: &FlareCamera) -> bool {
        if self.flags.first_person_only || camera.depth_of(input.position) <= 0.0 {
            return false;
        }
        match self.rules.math {
            FlareMath::Halo1 => level_flare::accepts(self, input, camera),
            FlareMath::Halo2 => flares::accepts(self, input, camera),
            FlareMath::Later => lens_flares_halo4::accepts(self, input, camera),
            FlareMath::Speartest => lens_flares_speartest::accepts(self, input, camera),
        }
    }

    /// The byte a flare shows in a view one frame after it showed `shown`, its
    /// share now `share`. One that was not submitted to the frame before starts
    /// from 0 (Halo 2 0xAA12C0). `None` from Halo 3 on, where the share is
    /// shown as counted.
    ///
    /// Halo CE 0x62BF70, Halo 2 0xAA2760: a step per frame, not per second, in
    /// whole bytes, so that Halo 2's slow rise ends at 248 of 255.
    pub fn eased(&self, shown: u8, share: f32) -> Option<u8> {
        let easing = self.rules.easing?;
        let goal = byte(share);
        if goal == 0 && easing.out_at_once {
            return Some(0);
        }
        let part = match (goal > shown, self.flags) {
            (true, FlareFlags { quick_fade_in: true, .. }) => easing.quick_rise,
            (true, _) => easing.rise,
            (false, FlareFlags { quick_fade_out: true, .. }) => easing.quick_fall,
            (false, _) => easing.fall,
        };
        let step = (f32::from(goal) - f32::from(shown)) * part;
        // Both shift the sum right, so a fall ends at 0. Halo 2 keeps 1 while
        // any sample passes.
        let least = u8::from(share > 0.0 && !easing.out_at_once);
        Some(((f32::from(shown) + step.floor()) as u8).max(least))
    }
}

/// `value` as the byte a submit packs it into, the fraction dropped.
pub(crate) fn byte(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0) as u8
}

/// [`byte`], read back.
pub(crate) fn as_byte(value: f32) -> f32 {
    f32::from(byte(value)) / 255.0
}

/// A color with a channel over 1 as the submit splits it from Halo 3 on
/// (Halo 4 0x140C2CC30): the brightest channel 1, the scale taking the rest.
pub(crate) fn split_color(color: [f32; 3], scale: f32) -> ([f32; 3], f32) {
    let most = color.into_iter().fold(0.0, f32::max);
    if most > 1.0 { (color.map(|channel| channel / most), scale * most) } else { (color, scale) }
}

/// A view as the flares' arithmetic reads it.
pub(crate) struct FlareCamera {
    pub frame: ViewFrame,
    /// How far along the screen a world unit reaches at a clip w of 1, half the
    /// view being 1.
    pub focal: [f32; 2],
    /// Pixels.
    pub size: [f32; 2],
    clip: Mat4,
}

impl FlareCamera {
    pub fn of(view: &View) -> Self {
        let frame = view_frame_of(view);
        let clip = view.view_projection();
        let along = |row: usize, axis: [f32; 3]| {
            let [x, y, z, _] = mat_row(&clip, row);
            dot([x, y, z], axis)
        };
        Self {
            focal: [along(0, frame.right), along(1, frame.up)],
            size: view.size.map(|side| side.max(1) as f32),
            frame,
            clip,
        }
    }

    /// From the eye to `point`.
    pub fn to(&self, point: [f32; 3]) -> [f32; 3] {
        minus(point, self.frame.eye)
    }

    /// How far in front of the eye `point` lies.
    pub fn depth_of(&self, point: [f32; 3]) -> f32 {
        dot(self.frame.forward, self.to(point))
    }

    /// Where `point` is on screen, right and up from the middle to 1 at the
    /// view's edges, and its clip w; none behind the eye.
    pub fn on_screen(&self, [x, y, z]: [f32; 3]) -> Option<([f32; 2], f32)> {
        let [x, y, _, w] = mat_vec(&self.clip, [x, y, z, 1.0]);
        (w > 0.0).then_some(([x / w, y / w], w))
    }

    /// What the screen's right and up become for a reflection in the world: the
    /// way on screen from the flare at `position` to the ends of its marker's
    /// left and up, one unit long (Halo 4 Sapien 0x140C2BA80, register 0x580003;
    /// Halo 2 Anniversary 0x140C2AC10). It divides by w on either side of the
    /// eye, as the game does.
    pub fn marker_plane(&self, position: [f32; 3], forward: [f32; 3], up: [f32; 3]) -> [[f32; 2]; 2] {
        let place = |[x, y, z]: [f32; 3]| {
            let [x, y, _, w] = mat_vec(&self.clip, [x, y, z, 1.0]);
            [x / w, y / w]
        };
        let flare = place(position);
        [cross(up, forward), up].map(|axis| {
            let end = place(plus(position, axis));
            [end[0] - flare[0], end[1] - flare[1]]
        })
    }

    /// Twice the way from a flare to the middle of the screen, at its depth:
    /// what a reflection's place on the axis multiplies.
    pub fn axis_from(&self, position: [f32; 3]) -> [f32; 3] {
        let to = self.to(position);
        let depth = dot(self.frame.forward, to);
        std::array::from_fn(|axis| 2.0 * (self.frame.forward[axis] * depth - to[axis]))
    }
}

/// `rotate from center of screen`: the angle about the view axis of the line
/// from the middle of the screen to a flare `to_flare` from the eye, 0
/// straight up and growing to the right (ODST Sapien 0x1408C3602, Halo 4
/// Sapien 0x140C2B1C0: `atan2` of its right by its up).
pub fn screen_angle(to_flare: [f32; 3], view: &ViewFrame) -> f32 {
    dot(to_flare, view.right).atan2(dot(to_flare, view.up))
}

/// `lens_flares_evaluate_corona_rotation_function`: a corona's turn for how
/// the flare at `position`, facing `forward`, sits against the view, `atan2 *
/// rotation scale` over the game's divisor; none for `none`. It weighs the
/// camera's right against its forward. Every game has it (Halo CE tag_test
/// 0x839370, Halo 2 0x92D350, Halo 3 0x140837E30, ODST 0x1408C48C0, Halo 4
/// 0x140C2D170); Halo CE divides by a whole turn, the others by half of one.
pub fn corona_rotation(flare: &LensFlareDefinition, position: [f32; 3], forward: [f32; 3], view: &ViewFrame) -> f32 {
    let across = cross(cross(forward, view.right), forward);
    let to_flare = minus(position, view.eye);
    let back = forward.map(|axis| -axis);
    let (x, y) = match flare.rotation {
        CoronaRotation::RotationA => (dot(view.forward, across), dot(view.forward, back)),
        CoronaRotation::RotationB => (dot(back, view.right), dot(back, view.forward)),
        CoronaRotation::RotationTranslation => (dot(to_flare, across), dot(to_flare, back)),
        CoronaRotation::Translation => (dot(to_flare, view.right), dot(to_flare, view.forward)),
        CoronaRotation::None => return 0.0,
    };
    if x == 0.0 { 0.0 } else { x.atan2(y) * flare.rotation_scale / flare.rules.corona_divisor }
}

/// `lens_flare_get_bitmap_aspect_ratio` (H3 Sapien 0x140836020): a quad
/// stretched along its bitmap's shorter side by the whole times the longer
/// outruns it; square for a bitmap with no size.
pub fn bitmap_aspect(width: f32, height: f32) -> [f32; 2] {
    if width <= 0.0 || height <= 0.0 {
        [1.0, 1.0]
    } else if width > height {
        [1.0, (width / height).floor()]
    } else if height > width {
        [(height / width).floor(), 1.0]
    } else {
        [1.0, 1.0]
    }
}

/// For tests: flares without a tag.
#[cfg(any(test, feature = "test-support"))]
impl LensFlareDefinition {
    /// A flare of `reflections` by `rules` that nothing dims, fades or turns,
    /// tested by a square of radius 1 or by its first reflection.
    pub fn bare(rules: &'static FlareRules, reflections: Vec<FlareReflection>) -> Self {
        Self {
            tag: TagReference::default(),
            rules,
            flags: FlareFlags { autofades: rules.math == FlareMath::Later, ..FlareFlags::default() },
            cones: [0.0; 2],
            cones_cos: [1.0; 2],
            near_fade: [0.0; 2],
            far_fade: [0.0; 2],
            falloff: 0,
            occlusion: FlareOcclusion {
                size: match rules.math {
                    FlareMath::Halo1 | FlareMath::Halo2 | FlareMath::Speartest => OcclusionSize::Radius(1.0),
                    FlareMath::Later => OcclusionSize::Reflection(Some(0)),
                },
                offset: 0.0,
                direction: OcclusionOffset::None,
                inner_scale: 1.0,
            },
            rotation: CoronaRotation::None,
            rotation_scale: rules.corona_divisor,
            corona_scale: [1.0; 2],
            reflections,
            bitmap: None,
            brightness: [None, None],
            turn: [None, None],
            color: [None, None],
            synchronized: true,
            attached: None,
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl FlareReflection {
    /// A white reflection of a flare's first image, a unit in radius and at
    /// full brightness, on the flare itself.
    pub fn bare() -> Self {
        Self {
            flags: ReflectionFlags::default(),
            pass: FlarePass::Upright,
            bitmap: None,
            image: Some(0),
            frame: None,
            aspect: [1.0; 2],
            position: 0.0,
            offset_bounds: [0.0; 2],
            rotation_offset: 0.0,
            radius: FlareCurve::WHOLE,
            scale: [FlareCurve::WHOLE, FlareCurve::WHOLE],
            brightness: FlareCurve::WHOLE,
            color: ReflectionColor::Constant([1.0; 3]),
            modulation: 0.0,
            tint_power: 4.0,
        }
    }
}

/// For tests: a 640 by 480 view from the origin along +x, up +z.
#[cfg(test)]
pub(crate) fn view_ahead() -> View {
    use crate::render::render_view::{look_along, reversed_projection};
    View {
        view: look_along([0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        projection: reversed_projection(1.2, 640.0 / 480.0, 0.05, None),
        size: [640, 480],
        forward: [1.0, 0.0, 0.0],
        ..View::default()
    }
}

/// For tests: a white flare of scale 1 at `position`, facing back along x.
#[cfg(test)]
pub(crate) fn white_at(position: [f32; 3]) -> FlareInput {
    FlareInput { position, forward: [-1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], color: [1.0; 3], scale: 1.0, age: 0.0, light_scale: 1.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::game_rules::GameRules;
    use blam_tags::game::GameId::{self, Halo2, Halo2Amp, Halo3, Halo3Odst, Halo4, HaloCe, HaloReach};

    fn rules(game: GameId) -> &'static FlareRules {
        GameRules::of(Some(game)).flares
    }

    fn close(a: [f32; 2], b: [f32; 2]) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5)
    }

    #[test]
    fn a_coronas_rotation_follows_the_eye_only_when_it_has_a_function() {
        let view = ViewFrame { eye: [0.0; 3], forward: [1.0, 0.0, 0.0], right: [0.0, -1.0, 0.0], up: [0.0, 0.0, 1.0] };
        // A bare flare's scale is its game's divisor, so the turn is the angle
        // itself. The flare is ahead of the eye and as far to its right; its
        // height does not matter.
        let turn = |rules, rotation, position, forward| {
            corona_rotation(&LensFlareDefinition { rotation, ..LensFlareDefinition::bare(rules, Vec::new()) }, position, forward, &view)
        };
        let quarter = std::f32::consts::FRAC_PI_4;
        let beside = [1.0, -1.0, 5.0];
        // Facing back at the eye and off to its left.
        let facing = [-1.0f32, 1.0, 0.0].map(|axis| axis / std::f32::consts::SQRT_2);
        // The camera's right with its part along that forward taken out is
        // (-1/2, -1/2, 0).
        let leaning = (-0.5f32).atan2(std::f32::consts::FRAC_1_SQRT_2);
        for rules in [&FlareRules::HALO1, &FlareRules::HALO2, &FlareRules::HALO3] {
            for (rotation, position, forward, angle) in [
                (CoronaRotation::None, beside, facing, 0.0),
                (CoronaRotation::Translation, beside, [0.0, 1.0, 0.0], quarter),
                (CoronaRotation::Translation, [1.0, 0.0, 5.0], facing, 0.0),
                (CoronaRotation::RotationB, beside, facing, quarter),
                (CoronaRotation::RotationA, beside, facing, leaning),
                (CoronaRotation::RotationTranslation, [1.0, 0.0, 0.0], facing, leaning),
            ] {
                let turned = turn(rules, rotation, position, forward);
                assert!((turned - angle).abs() < 1e-5, "{rotation:?}: {turned}");
            }
        }
    }

    /// The angle from the middle of the screen is 0 straight up, a quarter
    /// turn to the right, wherever the camera looks.
    #[test]
    fn the_screen_angle_runs_from_straight_up() {
        let view = ViewFrame { eye: [0.0; 3], forward: [1.0, 0.0, 0.0], right: [0.0, -1.0, 0.0], up: [0.0, 0.0, 1.0] };
        let quarter = std::f32::consts::FRAC_PI_2;
        for (to_flare, angle) in [([10.0, 0.0, 2.0], 0.0), ([10.0, -2.0, 0.0], quarter), ([10.0, 2.0, 0.0], -quarter), ([3.0, -2.0, 2.0], quarter / 2.0)] {
            assert!((screen_angle(to_flare, &view) - angle).abs() < 1e-6, "{to_flare:?}");
        }
    }

    /// Each game's cone: which angles dim a flare, and from where.
    #[test]
    fn each_games_cone_dims_between_its_own_angles() {
        let share = |game, falloff, cutoff, angle| rules(game).cone.share(falloff, cutoff, angle);
        for game in [Halo3, Halo3Odst, HaloReach, Halo4, Halo2Amp] {
            assert!((share(game, 0.5, 1.0, 0.75) - 0.5).abs() < 1e-6, "{game:?}: halfway between");
            assert_eq!(share(game, 0.5, 1.0, 0.25), 1.0, "{game:?}");
            assert_eq!(share(game, 0.5, 1.0, 1.5), 0.0, "{game:?}");
            assert_eq!(share(game, 0.0, 0.0, 1.5), 1.0, "{game:?}: no cone");
        }
        // Equal angles put a flare out past them in Halo 4 alone.
        for (game, past) in [(Halo3, 1.0), (Halo3Odst, 1.0), (HaloReach, 1.0), (Halo4, 0.0), (Halo2Amp, 0.0)] {
            assert_eq!(share(game, 0.5, 0.5, 0.75), past, "{game:?}");
        }
        // Halo 3 leaves a cone with no falloff angle alone.
        for (game, halfway) in [(Halo3, 1.0), (Halo3Odst, 0.5), (HaloReach, 0.5), (Halo4, 0.5), (Halo2Amp, 0.5)] {
            assert_eq!(share(game, 0.0, 1.0, 0.5), halfway, "{game:?}");
        }
    }

    /// H4-B32: a cutoff under the falloff is raised to it by the load, so a
    /// flare stored as 30 / 0 is seen within 30 degrees only.
    #[test]
    fn the_load_raises_a_cutoff_to_the_falloff() {
        for (game, cutoff) in [(Halo3, 0.0), (Halo3Odst, 0.5), (HaloReach, 0.5), (Halo4, 0.5), (Halo2Amp, 0.5)] {
            let mut flare = LensFlareDefinition { cones: [0.5, 0.0], ..LensFlareDefinition::bare(rules(game), Vec::new()) };
            flare.postprocess();
            assert_eq!(flare.cones, [0.5, cutoff], "{game:?}");
        }
    }

    /// Bounds are a line along the input that runs past its ends; a
    /// fraction's stays within 0 to 1.
    #[test]
    fn bounds_run_along_the_scale() {
        let radius = FlareCurve::Bounds([1.0, 3.0]);
        assert_eq!([0.0, 0.5, 1.0, 2.0].map(|scale| radius.evaluate(scale, 0.0)), [1.0, 2.0, 3.0, 5.0]);
        let brightness = FlareCurve::Fraction([0.5, 1.0]);
        assert_eq!([0.0, 0.5, 1.0, 2.0].map(|scale| brightness.evaluate(scale, 0.0)), [0.5, 0.75, 1.0, 1.0]);
    }

    /// `radius scaled by occlusion factor`: once in Halo 3 and Halo 4, and
    /// again by the opacity in ODST and Reach.
    #[test]
    fn an_occluded_radius_shrinks_once_or_twice() {
        for (game, half) in [(HaloCe, 0.75), (Halo2, 0.75), (Halo3, 0.75), (Halo3Odst, 0.375), (HaloReach, 0.375), (Halo4, 0.75), (Halo2Amp, 0.75)] {
            assert_eq!(rules(game).occluded_radius(0.5), half, "{game:?}");
            assert_eq!(rules(game).occluded_radius(1.0), 1.0, "{game:?}");
        }
    }

    /// Which way each game's quad turns and which way up its picture is.
    #[test]
    fn each_games_quad_turns_its_own_way() {
        let quarter = std::f32::consts::FRAC_PI_2;
        for (game, right, top) in [
            // Clockwise, its shape kept.
            (Halo3, [0.0, -2.0], [1.0, 0.0]),
            (Halo4, [0.0, -2.0], [1.0, 0.0]),
            (Halo2, [0.0, -2.0], [-1.0, 0.0]),
            // The square turns inside its size: width stays across.
            (HaloCe, [0.0, -1.0], [2.0, 0.0]),
            (HaloReach, [0.0, -1.0], [2.0, 0.0]),
            (Halo3Odst, [0.0, 1.0], [-2.0, 0.0]),
        ] {
            let axes = rules(game).quad.axes([2.0, 1.0], quarter);
            assert!(close(axes[0], right) && close(axes[1], top), "{game:?}: {axes:?}");
            let head = if game == Halo2 { -1.0 } else { 1.0 };
            assert_eq!(rules(game).quad.axes([2.0, 1.0], 0.0), [[2.0, 0.0], [0.0, head]], "{game:?}");
        }
    }

    /// CE-B31, H2-B29: the rates, Halo 2's rise that ends short, and Halo CE's
    /// flare that goes out at once.
    #[test]
    fn a_flares_byte_follows_its_share_by_its_games_rates() {
        let step = |game, flags, shown, share| LensFlareDefinition { flags, ..LensFlareDefinition::bare(rules(game), Vec::new()) }.eased(shown, share);
        let plain = FlareFlags::default();
        assert_eq!(step(HaloCe, plain, 0, 1.0), Some(63), "a quarter of 255");
        assert_eq!(step(HaloCe, plain, 200, 0.2), Some(125), "half of the way from 200 to 51");
        assert_eq!(step(HaloCe, plain, 200, 0.0), Some(0));
        assert_eq!(step(Halo2, plain, 0, 1.0), Some(31), "an eighth");
        assert_eq!(step(Halo2, FlareFlags { quick_fade_in: true, ..plain }, 0, 1.0), Some(127));
        assert_eq!(step(Halo2, plain, 160, 0.0), Some(80));
        assert_eq!(step(Halo2, FlareFlags { quick_fade_out: true, ..plain }, 160, 0.0), Some(10));
        assert_eq!(step(Halo2, plain, 1, 0.0), Some(0), "nothing is left of a hidden flare");
        assert_eq!(step(Halo2, plain, 1, 0.001), Some(1), "one sample leaves the least");
        let mut shown = 0;
        for _ in 0..19 {
            shown = step(Halo2, plain, shown, 1.0).unwrap();
        }
        assert_eq!(shown, 231, "19 frames to nine tenths");
        assert_eq!(step(Halo2, plain, 248, 1.0), Some(248));
        assert_eq!(step(Halo4, plain, 0, 1.0), None);
    }

    /// An object's own flare whose curve names an input reads the object's
    /// function, 0 when the object lacks it (not the clock); a light's or an
    /// effect's runs on the clock whatever it names.
    #[test]
    fn a_flare_color_curve_reads_its_objects_function_only_as_an_attachment() {
        use blam_tags::tag_function::{FunctionEncoding, FunctionType, H2Function};
        let mut identity = H2Function::new(FunctionType::Identity);
        identity.set_clamp_range(0.0, 1.0).unwrap();
        let function = Arc::new(TagFunction::parse_encoded(FunctionEncoding::H2, &identity.to_bytes()).unwrap());
        let throttle = FunctionName::of("throttle");
        let curve = FlareColorCurve { function: Arc::clone(&function), input: throttle };
        let color = |input| {
            let color = function.evaluate_color(input, 1.0);
            [color.red, color.green, color.blue]
        };
        let clock = 0.25;
        let clocked = color(function.evaluate(clock, 0.0));
        let held = [(throttle, 0.75)];
        assert_eq!(curve.at(clock, Some(FunctionsAt::EMPTY)), color(0.0), "missing reads 0");
        assert_eq!(curve.at(clock, Some(FunctionsAt::fixed(&held))), color(0.75));
        assert_eq!(curve.at(clock, None), clocked, "a light's flare");
        let unnamed = FlareColorCurve { input: FunctionName::NONE, ..curve };
        assert_eq!(unnamed.at(clock, Some(FunctionsAt::fixed(&held))), clocked);
        assert_ne!(color(0.75), clocked, "the two inputs tell apart");
    }
}
