//! What the game does with a baked material's functions at each draw
//! (`material_submit.cpp`): re-run each dynamic function on the object's
//! function values and write it over the static constant the bake left.
//!
//! X360 `midnight_tag_debug`: `MaterialSubmitUpdateConstants` 0x83B06240,
//! `EvaluateFunctionOutput` 0x83B06628, `EvaluateFunction` 0x83B068C8 and
//! its input lambda 0x83B06B48. MCC `halo4_tag_test`: 0x1408CAE80 and
//! 0x1408C9E60, which agree.

use super::{MaterialFunctionParameter, MaterialFunctionType, MaterialOutputModifier};
use crate::math::color_math::color_degamma;
use crate::tag_function::FunctionType;

/// What a material's functions read at one draw: the drawn object's function
/// values, the scenario's interpolators, the clock, and the object's number.
pub trait FunctionContext {
    /// How the caller tells function names apart, so that a draw compares no
    /// text ([`FunctionInputs::of`]).
    type Name: Copy;
    /// `object_get_function_value` for the drawn object. `None` when no object
    /// stands behind the draw (a cluster, an instance, water): the input then
    /// runs on the clock, whatever it names (Halo 4 Sapien `0x140C26550`, its
    /// first test; H2A `0x140C251A0`).
    fn object_function(&self, name: Self::Name) -> Option<f32>;
    /// `scenario_interpolator1` to `scenario_interpolator32`, which come from
    /// the scenario with an object and without one (`0x1406EAB60`).
    fn interpolator(&self, name: Self::Name) -> f32;
    /// Seconds, as the game's materials count them.
    fn time(&self) -> f64;
    /// The number `unique_id` spreads draws apart by. Its low 12 bits count.
    fn object_index(&self) -> u32;
}

/// `unique_id`: each object's own value.
const UNIQUE_ID: &str = "unique_id";
/// How far apart `unique_id` sets neighboring objects.
const UNIQUE_ID_STEP: f32 = 1.37317;
const SCENARIO_INTERPOLATOR: &str = "scenario_interpolator";

/// The register ranges `SetMaterial*Constants` update (MCC 0x1408CA980), as
/// (first, count): the transforms by sampler, then the pixel and vertex
/// constants by register.
pub const TEXTURE_TRANSFORM_REGISTERS: (u8, u8) = (0, 12);
pub const PIXEL_REGISTERS: (u8, u8) = (160, 24);
pub const VERTEX_REGISTERS: (u8, u8) = (240, 8);

/// What an input, range or modifier name of a function reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FunctionInput<N> {
    /// No name: the clock.
    Clock,
    /// `unique_id`: the clock, set apart by the object's number.
    UniqueId,
    /// One of the scenario's interpolators.
    Interpolator(N),
    /// A function of the drawn object.
    Object(N),
}

impl<N> FunctionInput<N> {
    fn of(name: &str, key: &impl Fn(&str) -> N) -> Self {
        let numbered = |number: &str| !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit());
        match name {
            "" => Self::Clock,
            UNIQUE_ID => Self::UniqueId,
            _ if name.strip_prefix(SCENARIO_INTERPOLATOR).is_some_and(numbered) => Self::Interpolator(key(name)),
            _ => Self::Object(key(name)),
        }
    }
}

/// A function's names, sorted out once when its material is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FunctionInputs<N> {
    pub input: FunctionInput<N>,
    pub range: FunctionInput<N>,
    /// `Output Modifier Input`; `None` without a name.
    pub modifier: Option<FunctionInput<N>>,
}

impl<N: Copy> FunctionInputs<N> {
    /// `function`'s names, each other than the clock's as `key` gives it.
    pub fn of(function: &MaterialFunctionParameter, key: impl Fn(&str) -> N) -> Self {
        let modifier = function.output_modifier_input.as_str();
        Self {
            input: FunctionInput::of(&function.input_name, &key),
            range: FunctionInput::of(&function.range_name, &key),
            modifier: (!modifier.is_empty()).then(|| FunctionInput::of(modifier, &key)),
        }
    }

    /// Whether `function`'s output changes while time passes and the values
    /// it reads by name stay as they are. `object`: an object stands behind
    /// the draw; without one every name but an interpolator's is the clock.
    pub fn moves(&self, function: &MaterialFunctionParameter, object: bool) -> bool {
        let Some(curve) = function.function.as_ref() else { return false };
        let clocked = |input: FunctionInput<N>| match input {
            FunctionInput::Clock => true,
            // Off a periodic curve it is the object's number, which stays.
            FunctionInput::UniqueId => is_periodic(function),
            FunctionInput::Object(_) => !object,
            FunctionInput::Interpolator(_) => false,
        };
        let modified = function.output_modifier != MaterialOutputModifier::None && self.modifier.is_some_and(clocked);
        modified || (!curve.is_constant() && (clocked(self.input) || (curve.is_ranged() && clocked(self.range))))
    }

    /// Whether two objects can see different values: something reads a
    /// function by name or the object's number.
    pub fn follows_object(&self) -> bool {
        [Some(self.input), Some(self.range), self.modifier]
            .into_iter()
            .flatten()
            .any(|input| matches!(input, FunctionInput::UniqueId | FunctionInput::Object(_)))
    }
}

fn is_periodic(function: &MaterialFunctionParameter) -> bool {
    function.function.as_ref().is_some_and(|curve| curve.function_type() == FunctionType::Periodic)
}

/// The input lambda. The clock runs over the function's period, wrapped to
/// 0..1 unless the curve is periodic. `unique_id` shifts it by the object's
/// number for a periodic curve; any other curve reads that number itself.
fn input<C: FunctionContext>(function: &MaterialFunctionParameter, input: FunctionInput<C::Name>, context: &C) -> f32 {
    let spread = match input {
        FunctionInput::Interpolator(name) => return context.interpolator(name),
        FunctionInput::Object(name) => match context.object_function(name) {
            Some(value) => return value,
            None => None,
        },
        FunctionInput::Clock => None,
        FunctionInput::UniqueId => Some((context.object_index() & 0xFFF) as f32 * UNIQUE_ID_STEP),
    };
    let period = f64::from(function.time_period);
    match (spread, is_periodic(function)) {
        (Some(spread), false) => spread % 1.0,
        (None, false) => (context.time() / period % 1.0) as f32,
        (spread, true) => ((context.time() + f64::from(spread.unwrap_or(0.0))) / period) as f32,
    }
}

/// `EvaluateFunction`: the curve's normalized output, and the scale and
/// offset an `Output Modifier` puts on the mapped value. A modifier with an
/// input name scales (multiply) or offsets (add) the output by that input; a
/// ranged curve with none instead takes its range curve's value at the range
/// input onto the input, and is then read at range 0.
fn evaluate<C: FunctionContext>(
    function: &MaterialFunctionParameter,
    inputs: &FunctionInputs<C::Name>,
    context: &C,
) -> Option<(f32, f32, f32, f32)> {
    let curve = function.function.as_ref()?;
    let mut value = input(function, inputs.input, context);
    let mut range = input(function, inputs.range, context);
    let (mut scale, mut offset) = (1.0, 0.0);
    if function.output_modifier != MaterialOutputModifier::None {
        let modifier = if let Some(modifier) = inputs.modifier {
            Some((input(function, modifier, context), false))
        } else if curve.is_ranged() {
            let onto_input = curve.evaluate_legacy(range, 1.0);
            range = 0.0;
            Some((onto_input, true))
        } else {
            None
        };
        match (function.output_modifier, modifier) {
            (MaterialOutputModifier::Add, Some((by, true))) => value += by,
            (MaterialOutputModifier::Add, Some((by, false))) => offset = by,
            (MaterialOutputModifier::Multiply, Some((by, true))) => value *= by,
            (MaterialOutputModifier::Multiply, Some((by, false))) => scale = by,
            (MaterialOutputModifier::None, _) | (_, None) => {}
        }
    }
    Some((value, range, scale, offset))
}

/// A color function's three lanes, red, green and blue, each through
/// [`color_degamma`].
pub(super) fn degamma_lanes(color: crate::math::RealRgbColor) -> [f32; 3] {
    [color_degamma(color.red), color_degamma(color.green), color_degamma(color.blue)]
}

/// The lanes, from its register's first, that a scalar function of `kind`
/// writes: by what it drives, and the first for a kind with no lane of its
/// own (value, alpha, frame index). A color's are [`degamma_lanes`].
pub(super) fn scalar_lanes(kind: MaterialFunctionType) -> &'static [usize] {
    match kind {
        MaterialFunctionType::ScaleUniform => &[0, 1],
        MaterialFunctionType::ScaleV => &[1],
        MaterialFunctionType::OffsetU => &[2],
        MaterialFunctionType::OffsetV => &[3],
        _ => &[0],
    }
}

/// `EvaluateFunctionOutput`: hands `write` each lane the function sets,
/// counted from its register's, and the value. A color fills three lanes; a
/// scalar goes by what it drives, and a kind with no lane of its own (value,
/// alpha, frame index) writes the first.
pub fn evaluate_function_output<C: FunctionContext>(
    function: &MaterialFunctionParameter,
    inputs: &FunctionInputs<C::Name>,
    context: &C,
    mut write: impl FnMut(usize, f32),
) {
    let Some(curve) = function.function.as_ref() else { return };
    let Some((value, range, scale, offset)) = evaluate(function, inputs, context) else { return };
    if function.kind == MaterialFunctionType::Color {
        let color = curve.evaluate_color(value, range);
        for (lane, channel) in degamma_lanes(color).into_iter().enumerate() {
            write(lane, channel * scale + offset);
        }
        return;
    }
    let value = curve.evaluate(value, range) * scale + offset;
    for &lane in scalar_lanes(function.kind) {
        write(lane, value);
    }
}

/// `MaterialSubmitGetBitmapIndex` (X360 0x83B07060): which of a bitmap's
/// `image_count` images a frame-index function picks,
/// `floor(fmod(mapped · scale + offset, count))` (the game adds `sgn · 0.5`
/// before truncating, which changes nothing for a whole number). A bitmap of
/// one image, or a function of another kind, picks the first. Negative when
/// the value is.
pub fn bitmap_index<C: FunctionContext>(
    function: &MaterialFunctionParameter,
    inputs: &FunctionInputs<C::Name>,
    context: &C,
    image_count: usize,
) -> i32 {
    if image_count <= 1 || function.kind != MaterialFunctionType::FrameIndex {
        return 0;
    }
    let Some(curve) = function.function.as_ref() else { return 0 };
    let Some((value, range, scale, offset)) = evaluate(function, inputs, context) else { return 0 };
    let mapped = curve.evaluate(value, range) * scale + offset;
    (mapped % image_count as f32).floor() as i32
}
