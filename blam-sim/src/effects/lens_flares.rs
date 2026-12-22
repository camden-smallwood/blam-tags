//! What a flare hands the sprite pass: where it tests its
//! occlusion from, and the quad it draws; and the gen3 games' corona turn.

use crate::bitmaps::bitmap_images::Image;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::dot;
use crate::render::render_view::ViewFrame;
use crate::tag_files::tag_fields::elements;
use crate::math::function_definitions::tag_function_at;
use crate::objects::object_functions::FunctionValues;
use crate::objects::object_functions::object_value;
use blam_tags::game::GameId;
use blam_tags::{TagFunction, TagStruct};
use std::sync::Arc;

/// A flare's `time color` or `age color` (`s_editing_function`): a colour
/// curve run by the clock or the flare's age, or by the object function it
/// names. Halo 3, ODST, Reach and Halo 4 evaluate it alike
/// (`lens_flare_evaluate_parameters`: Ares `render_lens_flares.cpp`
/// 776-810, Reach 0x826a9978, Halo 4 0x83ae9730).
#[derive(Debug, Clone)]
pub struct FlareColorCurve {
    pub function: Arc<TagFunction>,
    pub input: String,
}

impl FlareColorCurve {
    /// The first element of `root`'s block `block`, none where it is empty.
    pub fn read(root: TagStruct<'_>, block: &str) -> Option<Self> {
        let first = elements(root, block).into_iter().next()?;
        Some(Self {
            function: Arc::new(tag_function_at(&first, "function")?),
            input: first
                .read_string_id("input name")
                .or_else(|| first.read_string_id("Input Variable"))
                .unwrap_or_default(),
        })
    }

    /// The curve's input: the function at `clock` (game time or age), but
    /// for a flare attached to an object (`attachment_type == 2`) whose
    /// curve names an input, that object function's value instead, 0 when
    /// the object lacks it or it is off (`object_get_function_value_simple`).
    /// A light's or an effect's flare never reads the object.
    pub fn input(
        &self,
        clock: f32,
        object_attached: bool,
        values: Option<&FunctionValues>,
    ) -> f32 {
        if object_attached && !self.input.is_empty() {
            object_value(values, &self.input)
        } else {
            self.function.evaluate(clock, 0.0)
        }
    }

    /// The colour at [`Self::input`], as `evaluate_color(input, 1)`.
    pub fn at(
        &self,
        clock: f32,
        object_attached: bool,
        values: Option<&FunctionValues>,
    ) -> [f32; 3] {
        let color = self
            .function
            .evaluate_color(self.input(clock, object_attached, values), 1.0);
        [color.red, color.green, color.blue]
    }

    /// Whether the clock alone changes it: a varying curve not run by an
    /// object function.
    pub fn runs_on_the_clock(&self, object_attached: bool) -> bool {
        (self.input.is_empty() || !object_attached) && self.function.as_constant().is_none()
    }
}

/// The `function` of the first element of a flare's curve block `block`
/// (`time brightness`, `age rotation` …), none where the block is empty.
pub fn block_function(
    root: TagStruct<'_>,
    block: &str,
) -> Option<Arc<TagFunction>> {
    let first = elements(root, block).into_iter().next()?;
    tag_function_at(&first, "function").map(Arc::new)
}

/// A flare's `occlusion offset direction`: where it tests from, beside its
/// marker (gen3's `lens_flare_render_internal` moves its occlusion quad
/// `occlusion offset distance` that way).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OcclusionOffset {
    /// Along the flare-to-eye line.
    TowardViewer,
    MarkerForward,
    None,
}

/// Halo 2 and Halo 3's `occlusion inner radius scale`, an enum (`none`,
/// `1/2` … `1/64`), by option name: the share of the flare's radius its
/// occlusion patch covers, none for `none`, an unnamed value or no field.
pub fn occlusion_inner_scale(root: TagStruct<'_>) -> Option<f32> {
    let scale = match root.read_enum_option("occlusion inner radius scale")?.as_str() {
        "1/2" => 0.5,
        "1/4" => 0.25,
        "1/8" => 0.125,
        "1/16" => 0.0625,
        "1/32" => 0.031_25,
        "1/64" => 0.015_625,
        _ => return None,
    };
    Some(scale)
}

impl OcclusionOffset {
    /// The option by name; one with no name, or none, is `unnamed`: Halo CE
    /// and Halo 2 test from the marker ([`Self::None`]), the gen3 games
    /// toward the viewer.
    pub fn read(root: TagStruct<'_>, unnamed: Self) -> Self {
        match root
            .read_enum_option("occlusion offset direction")
            .as_deref()
        {
            Some("toward viewer") => Self::TowardViewer,
            Some("marker forward") => Self::MarkerForward,
            Some("none") => Self::None,
            _ => unnamed,
        }
    }
}

/// A gen3 `lens_flare`'s fades by distance and its cone (all 0 fades
/// nothing): `lens_flare_evaluate_parameters`
/// (Ares `render_lens_flares.cpp` 831-866; halo3.dll 0x1806B09F0; Reach
/// reach_tag_test 0x14085B000, the 360's 0x826A9978) dims a flare's
/// brightness by them before its curves.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FlareFade {
    /// `falloff angle` and `cutoff angle` (radians) off the flare's forward.
    pub cones: [f32; 2],
    /// `near fade begin distance` and `near fade end distance`.
    pub near_fade: [f32; 2],
    /// `near fade distance` (brightest) and `far fade distance` (gone).
    pub far_fade: [f32; 2],
}

impl FlareFade {
    /// The share of its brightness a flare keeps at `distance` along the
    /// view's forward, `angle` (radians) between its forward and the line to
    /// the eye. The game's order and tests (reach_tag_test 0x14085B27A-
    /// 0x14085B39A): the far fade where its two distances differ, as
    /// `saturate((d − far) / (near − far))`; the near fade where its two
    /// differ and `d` is under its end, as `saturate((d − begin) / (end −
    /// begin))`; the cone where its angles differ and `angle` is past the
    /// falloff, as `1 − saturate((angle − falloff) / (cutoff − falloff))`.
    pub fn at(&self, distance: f32, angle: f32) -> f32 {
        let mut share = 1.0;
        let [near, far] = self.far_fade;
        if near != far {
            share = ((distance - far) / (near - far)).clamp(0.0, 1.0);
        }
        let [begin, end] = self.near_fade;
        if begin != end && distance < end {
            share *= ((distance - begin) / (end - begin)).clamp(0.0, 1.0);
        }
        let [falloff, cutoff] = self.cones;
        if falloff != cutoff && angle > falloff {
            share *= 1.0 - ((angle - falloff) / (cutoff - falloff)).clamp(0.0, 1.0);
        }
        share
    }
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

/// Where a reflection's radius and brightness come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlareBounds {
    /// The curves alone; Reach keeps the two bounds fields and reads neither.
    Unread,
    /// Halo 3 (H3 Sapien 0x1405C7D10): a reflection with any bound set draws
    /// by the bounds in place of its curves, through the legacy pass and
    /// unstretched. The rest draw by their curves.
    BeforeCurves,
    /// ODST has no curves.
    Only,
}

/// The angles a flare's cone dims it between.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlareCone {
    /// Halo 4: none past the cutoff, dimmed from the falloff to it.
    Cutoff,
    /// Halo 3 (H3 Sapien 0x1408357D0): only a falloff over 1e-4 with a wider
    /// cutoff dims anything.
    WiderCutoff,
    /// ODST and Reach: any two angles that differ ([`FlareFade::at`]).
    Unequal,
}

/// When a quad takes its size: the order its corners are turned in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlareQuad {
    /// Sized, then turned against its rotation, so it keeps its shape.
    SizedThenTurned,
    /// ODST: the unit square turned by its rotation, then sized.
    TurnedThenSized,
    /// Reach: the unit square turned against its rotation, then sized.
    TurnedBackThenSized,
}

/// How a reflection's pass reads its map and makes its hot center.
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

/// How a flare's occlusion box is made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlareBox {
    /// It covers its inner share however small the flare is on screen, as
    /// `use simple occlusion box test` has it elsewhere.
    pub always_simple: bool,
    /// It is stretched as the bitmap is.
    pub keeps_aspect: bool,
    /// It turns with the flare without being asked to.
    pub always_turned: bool,
}

/// What a game's lens flares do their own way; the rest is shared.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlareRules {
    /// The reflection's field for a map of its own.
    pub bitmap_override: Option<&'static str>,
    pub bounds: FlareBounds,
    /// Curves also stretch a reflection's width and height.
    pub stretch_curves: bool,
    /// Every reflection draws, or only the first.
    pub every_reflection: bool,
    /// Reflections flagged `disabled for debugging` are dropped on load.
    pub drops_disabled: bool,
    /// Times the falloff function runs between one reflection's opacity and
    /// the next's.
    pub transitions: u32,
    /// Times a radius `scaled by occlusion factor` is scaled by it: as the
    /// parameters are worked out, and again in the draw.
    pub radius_scalings: u32,
    pub cone: FlareCone,
    /// The power that stands in for one of at most 1e-4.
    pub default_tint_power: Option<f32>,
    pub quad: FlareQuad,
    pub pass: FlarePass,
    pub occlusion_box: FlareBox,
}

impl FlareRules {
    /// H3 Sapien: the upgrade of old tags 0x1405C7D10 and 0x1405C8070, the
    /// parameters 0x1408357D0, the draw 0x140836330.
    pub const HALO3: Self = Self {
        bitmap_override: Some("bitmapOverride"),
        bounds: FlareBounds::BeforeCurves,
        stretch_curves: true,
        every_reflection: true,
        drops_disabled: true,
        transitions: 2,
        radius_scalings: 1,
        cone: FlareCone::WiderCutoff,
        default_tint_power: Some(4.0),
        quad: FlareQuad::SizedThenTurned,
        pass: FlarePass::Upright,
        occlusion_box: FlareBox { always_simple: false, keeps_aspect: false, always_turned: false },
    };

    /// ODST Sapien: the parameters 0x1408C31B0, the draw 0x1408C3900.
    pub const ODST: Self = Self {
        bitmap_override: None,
        bounds: FlareBounds::Only,
        stretch_curves: false,
        every_reflection: false,
        drops_disabled: false,
        transitions: 1,
        radius_scalings: 2,
        cone: FlareCone::Unequal,
        default_tint_power: Some(4.0),
        quad: FlareQuad::TurnedThenSized,
        pass: FlarePass::Legacy,
        occlusion_box: FlareBox { always_simple: true, keeps_aspect: true, always_turned: true },
    };

    /// Reach Sapien: the parameters 0x140B92DE0, the draw 0x140B93860.
    pub const REACH: Self = Self {
        bitmap_override: None,
        bounds: FlareBounds::Unread,
        stretch_curves: false,
        every_reflection: true,
        drops_disabled: false,
        transitions: 1,
        radius_scalings: 2,
        cone: FlareCone::Unequal,
        default_tint_power: None,
        quad: FlareQuad::TurnedBackThenSized,
        pass: FlarePass::SidewaysGreen,
        occlusion_box: FlareBox { always_simple: false, keeps_aspect: true, always_turned: false },
    };

    /// Halo 4 and Halo 2 Anniversary's multiplayer.
    pub const HALO4: Self = Self {
        bitmap_override: Some("bitmap override"),
        bounds: FlareBounds::Unread,
        stretch_curves: true,
        every_reflection: true,
        drops_disabled: false,
        transitions: 1,
        radius_scalings: 1,
        cone: FlareCone::Cutoff,
        default_tint_power: None,
        quad: FlareQuad::SizedThenTurned,
        pass: FlarePass::Upright,
        occlusion_box: FlareBox { always_simple: false, keeps_aspect: false, always_turned: false },
    };

    /// `game`'s rules; Halo 4's for a game with no such flares.
    pub fn of_game(game: Option<GameId>) -> &'static Self {
        match game {
            Some(GameId::Halo3) => &Self::HALO3,
            Some(GameId::Halo3Odst) => &Self::ODST,
            Some(GameId::HaloReach) => &Self::REACH,
            _ => &Self::HALO4,
        }
    }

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
    /// forward, its `falloff` and `cutoff` angles as the tag has them (all in
    /// radians).
    pub fn share(self, falloff: f32, cutoff: f32, angle: f32) -> f32 {
        const SMALLEST: f32 = 1e-4;
        let dimmed = || 1.0 - ((angle - falloff) / (cutoff - falloff)).clamp(0.0, 1.0);
        match self {
            Self::Cutoff if cutoff <= SMALLEST => 1.0,
            Self::Cutoff if angle > cutoff => 0.0,
            Self::Cutoff | Self::WiderCutoff if cutoff <= falloff => 1.0,
            Self::Cutoff => dimmed(),
            Self::WiderCutoff if falloff > SMALLEST => dimmed(),
            Self::WiderCutoff => 1.0,
            Self::Unequal => FlareFade { cones: [falloff, cutoff], ..FlareFade::default() }.at(0.0, angle),
        }
    }
}

/// One quad, ready to place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlareSprite {
    pub center: [f32; 3],
    /// Half its width and height, in world units.
    pub extent: [f32; 2],
    /// Radians, about the view axis.
    pub rotation: f32,
    pub color: [f32; 3],
    pub alpha: f32,
    pub image: usize,
    /// Halo 2: how strongly the map's brightest parts run to white.
    pub highlight: Option<f32>,
    /// Halo 3: how the map's own color adds, and the power that takes it to.
    /// Halo CE: the tint factor and 6 (`fx/widget_sprite.psh` `main_T0_P0`,
    /// `rgb = t⁶ · factor + c · t`).
    pub tint: Option<[f32; 2]>,
    /// Halo 2: whether the world's depth hides it.
    pub depth_tested: bool,
}

/// A gen3 flare's `rotation function`: how its corona turns against the view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoronaRotation {
    None,
    RotationA,
    RotationB,
    RotationTranslation,
    Translation,
}

impl CoronaRotation {
    /// `root`'s `rotation function`, by option name; [`Self::None`] for
    /// `none`, an unnamed value or no field.
    pub fn read(root: TagStruct<'_>) -> Self {
        match root.read_enum_option("rotation function").as_deref() {
            Some("rotation A") => Self::RotationA,
            Some("rotation B") => Self::RotationB,
            Some("rotation-translation") => Self::RotationTranslation,
            Some("translation") => Self::Translation,
            _ => Self::None,
        }
    }
}

/// `rotate from center of screen`: the angle about the view axis of the line
/// from the middle of the screen to a flare `to_flare` from the eye, 0
/// straight up and growing to the right (ODST Sapien 0x1408C3602, Halo 4
/// Sapien 0x140C2B1C0: `atan2` of its right by its up).
pub fn screen_angle(to_flare: [f32; 3], view: &ViewFrame) -> f32 {
    dot(to_flare, view.right).atan2(dot(to_flare, view.up))
}

/// `lens_flares_evaluate_corona_rotation_function` (H3 Sapien 0x140837E30,
/// ODST 0x1408C48C0, Halo 4 0x140C2D170, which agree): a corona's turn for
/// how the flare at `position`, facing `forward`, sits against the view, in
/// units of `atan2 * scale / pi`; none for `none`. It weighs the camera's
/// right against its forward. Halo 2's and Halo CE's are their own.
pub fn corona_rotation(
    function: CoronaRotation,
    scale: f32,
    position: [f32; 3],
    forward: [f32; 3],
    view: &ViewFrame,
) -> f32 {
    let across = cross(cross(forward, view.right), forward);
    let to_flare: [f32; 3] = std::array::from_fn(|axis| position[axis] - view.eye[axis]);
    let back = forward.map(|axis| -axis);
    let (x, y) = match function {
        CoronaRotation::RotationA => (dot(view.forward, across), dot(view.forward, back)),
        CoronaRotation::RotationB => (dot(back, view.right), dot(back, view.forward)),
        CoronaRotation::RotationTranslation => (dot(to_flare, across), dot(to_flare, back)),
        CoronaRotation::Translation => (dot(to_flare, view.right), dot(to_flare, view.forward)),
        CoronaRotation::None => return 0.0,
    };
    if x == 0.0 {
        0.0
    } else {
        x.atan2(y) * scale / std::f32::consts::PI
    }
}

/// [`bitmap_aspect`] of a decoded image; square for anything but a flat one.
pub fn image_aspect(image: &Image) -> [f32; 2] {
    match image {
        Image::Flat(image) => bitmap_aspect(image.width as f32, image.height as f32),
        _ => [1.0; 2],
    }
}

/// `lens_flare_get_bitmap_aspect_ratio` (H3 Sapien 0x140836020): a gen3
/// flare's quad stretched along its bitmap's shorter side by the whole times
/// the longer outruns it; square for a bitmap with no size.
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


/// A lens flare's images, each distinct `bitmap index` of its reflections
/// decoded once.
#[derive(Default)]
pub struct FlareImages {
    pub images: Vec<std::sync::Arc<Image>>,
    /// The bitmap index each of `images` was decoded from.
    indices: Vec<usize>,
}

impl FlareImages {
    /// The slot in `images` of `bitmap`'s image `index`, decoded on first
    /// asking; none when it won't decode (asked again next time).
    pub fn slot(
        &mut self,
        reader: &crate::tag_files::tag_loader::TagLoader,
        bitmap: &str,
        index: usize,
    ) -> Option<usize> {
        self.indices.iter().position(|known| *known == index).or_else(|| {
            let image = reader.decode_image(bitmap,
                blam_tags::bitmap::SamplerKind::Texture2D,
                index,
            )?;
            self.images.push(std::sync::Arc::new(image));
            self.indices.push(index);
            Some(self.images.len() - 1)
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::effects::lens_flares::*;

    #[test]
    fn a_coronas_rotation_follows_the_eye_only_when_it_has_a_function() {
        let view = ViewFrame {
            eye: [0.0; 3],
            forward: [1.0, 0.0, 0.0],
            right: [0.0, -1.0, 0.0],
            up: [0.0, 0.0, 1.0],
        };
        assert_eq!(
            corona_rotation(CoronaRotation::None, 1.0, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], &view),
            0.0
        );
        // At a scale of pi the turn is the angle itself. The flare is ahead
        // of the eye and as far to its right; its height does not matter.
        let turn = |function, position, forward| corona_rotation(function, std::f32::consts::PI, position, forward, &view);
        let quarter = std::f32::consts::FRAC_PI_4;
        let beside = [1.0, -1.0, 5.0];
        let turned = turn(CoronaRotation::Translation, beside, [0.0, 1.0, 0.0]);
        assert!((turned - quarter).abs() < 1e-5, "{turned}");
        // Facing back at the eye and off to its left.
        let facing = [-1.0f32, 1.0, 0.0].map(|axis| axis / std::f32::consts::SQRT_2);
        let turned = turn(CoronaRotation::RotationB, beside, facing);
        assert!((turned - quarter).abs() < 1e-5, "{turned}");
        // The camera's right with its part along that forward taken out is
        // (-1/2, -1/2, 0).
        let expected = (-0.5f32).atan2(std::f32::consts::FRAC_1_SQRT_2);
        let turned = turn(CoronaRotation::RotationA, beside, facing);
        assert!((turned - expected).abs() < 1e-5, "{turned}");
        let turned = turn(CoronaRotation::RotationTranslation, [1.0, 0.0, 0.0], facing);
        assert!((turned - expected).abs() < 1e-5, "{turned}");
        assert_eq!(turn(CoronaRotation::Translation, [1.0, 0.0, 5.0], facing), 0.0, "straight ahead");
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
        use GameId::{Halo2Amp, Halo3, Halo3Odst, Halo4, HaloReach};
        let share = |game, falloff, cutoff, angle| FlareRules::of_game(Some(game)).cone.share(falloff, cutoff, angle);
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
        use GameId::{Halo2Amp, Halo3, Halo3Odst, Halo4, HaloReach};
        for (game, half) in [(Halo3, 0.75), (Halo3Odst, 0.375), (HaloReach, 0.375), (Halo4, 0.75), (Halo2Amp, 0.75)] {
            let rules = FlareRules::of_game(Some(game));
            assert_eq!(rules.occluded_radius(0.5), half, "{game:?}");
            assert_eq!(rules.occluded_radius(1.0), 1.0, "{game:?}");
        }
    }

    /// WP17a-S2-06: an object attachment's curve that names an input reads
    /// the object's function, 0 when the object lacks it (not the clock); a
    /// light's or effect's flare runs on the clock whatever it names.
    #[test]
    fn a_flare_color_curve_reads_its_objects_function_only_as_an_attachment() {
        use blam_tags::TagFunction;
        use blam_tags::tag_function::{FunctionEncoding, FunctionType, H2Function};
        let mut identity = H2Function::new(FunctionType::Identity);
        identity.set_clamp_range(0.0, 1.0).unwrap();
        let function =
            TagFunction::parse_encoded(FunctionEncoding::H2, &identity.to_bytes()).unwrap();
        let curve = FlareColorCurve {
            function: Arc::new(function),
            input: "throttle".to_owned(),
        };
        let clock = 0.25;
        let clocked = curve.function.evaluate(clock, 0.0);
        let none = FunctionValues::default();
        let some = FunctionValues::from([("throttle".to_owned(), 0.75)]);
        assert_eq!(curve.input(clock, true, Some(&none)), 0.0, "missing reads 0");
        assert_eq!(curve.input(clock, true, None), 0.0);
        assert_eq!(curve.input(clock, true, Some(&some)), 0.75);
        assert_eq!(curve.input(clock, false, Some(&some)), clocked, "a light's flare");
        let unnamed = FlareColorCurve {
            input: String::new(),
            ..curve.clone()
        };
        assert_eq!(unnamed.input(clock, true, Some(&some)), clocked);
        assert!(!curve.runs_on_the_clock(true) || curve.function.as_constant().is_some());
        assert_eq!(
            curve.runs_on_the_clock(false),
            curve.function.as_constant().is_none()
        );
    }
}
