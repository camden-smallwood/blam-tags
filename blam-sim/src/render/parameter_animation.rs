//! A material's animated values: what drives each, and the clock and the
//! object they read. Halo 3 to Reach animate a render method's parameters
//! ([`Gen3Animation`]), Halo 2 a shader's ([`Dx9Animation`]); Halo CE's waves
//! are its own (`pass_animation_halo1`), behind [`PassAnimation`]. Halo 4's
//! functions write registers
//! ([`H4Submit`](crate::render_methods::material_submit_halo4::H4Submit)) and
//! pick images ([`MaterialFunction`]).
//!
//! Time is the world's, in seconds, as an `f64`. What a game rounds or wraps
//! of it is [`MaterialTime`](crate::render_methods::material_rules::MaterialTime)'s.

use std::sync::{Arc, LazyLock, OnceLock};

use blam_tags::material::{FunctionContext, FunctionInputs, MaterialFunctionParameter, bitmap_index};
use blam_tags::tag_function::FunctionType;
use blam_tags::{TagFunction, TagStruct};

use crate::math::function_definitions::tag_function_at;
use crate::objects::object_functions::names::{FunctionName, FunctionsAt};
use crate::render::render_globals_dx9::DX9_TEXTURE_ROWS;
use crate::render_methods::material_rules::{MaterialRules, NoObjectInput};

// ------------------------------------------------ who owns the surface

/// Whose values an animated shader value follows.
#[derive(Clone, Copy)]
pub enum AnimationOwner<'a> {
    /// The object's functions; a name it does not have reads 0.
    Object {
        functions: FunctionsAt<'a>,
        /// The object's index: what keeps like objects out of step.
        /// [`Gen3Clock`] masks and scales it.
        number: f32,
        /// Scenario interpolators still come from the level on objects.
        interpolators: FunctionsAt<'a>,
    },
    /// A cluster part, an instance or a sky, which no object stands behind:
    /// [`MaterialRules::no_object`] says what a named input reads.
    Level {
        /// From [`level_phase`].
        number: f32,
        /// `scenario_interpolator1` and on, at their start values.
        interpolators: FunctionsAt<'a>,
    },
}

/// What a level surface belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LevelOwner {
    Cluster { bsp: u16, cluster: u16, part: u16 },
    Instance(u32),
    Sky,
}

/// The number a level surface adds to its clock: for a cluster part Halo 3
/// Sapien's `0x1407F3C00` (ODST `0x14087DCB0`, the same), for an instance its
/// index (`0x1407F4F00`).
pub fn level_phase(owner: LevelOwner) -> f32 {
    match owner {
        LevelOwner::Cluster { bsp, cluster, part } => {
            (16 * (u32::from(bsp) + 16 * u32::from(cluster)) + 255 * u32::from(part)) as f32
        }
        LevelOwner::Instance(index) => index as f32,
        LevelOwner::Sky => 0.0,
    }
}

/// Seconds to a cycle: a stored period of about 0 is 1 (Halo 2 `0x839710`,
/// ODST `0x14088D140`, Reach `0x140B20C11`).
fn cycle(period: f32) -> f64 {
    if period.abs() < 0.0001 { 1.0 } else { f64::from(period) }
}

/// Seconds in cycles, as `function` reads them: around 0..1 but for a periodic
/// function, which has a period of its own.
fn cycles(function: &TagFunction, seconds: f64, period: f32) -> f32 {
    let input = seconds / cycle(period);
    if function.function_type() == FunctionType::Periodic {
        input as f32
    } else {
        input.rem_euclid(1.0) as f32
    }
}

// ------------------------------------------------ Halo 3 to Reach

/// Which part of a constant an animation writes, as `update_constants` does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gen3Animated {
    First,
    Second,
    ScaleUniform,
    Third,
    Fourth,
    Color,
    /// Which of a bitmap's images binds.
    Frame,
}

/// How `evaluate_function` reads an animated parameter's input when it names
/// the clock rather than an object function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Gen3Clock {
    /// Halo 3 (Sapien `0x14081E880`): `unique_id` is time shifted by the
    /// owner's number.
    #[default]
    IndexShift,
    /// ODST (Sapien `0x1408A8080`): `unique_id` shifted by the number's low 12
    /// bits times 1.37317.
    ScaledIndexShift,
    /// An ODST screen shader (`sub_14096D0E0`): `time` and `render_time` are
    /// the clock as well.
    ScaledIndexScreen,
    /// Reach and later (Sapien `0x140B58EC0`, Halo 4 `0x140C26550`):
    /// `unique_id` is ODST's shift, which only a periodic function adds to the
    /// clock; any other reads the shift alone and holds still.
    PeriodicIndexShift,
}

/// The input names that no object answers.
struct ClockNames {
    unique_id: FunctionName,
    time: FunctionName,
    render_time: FunctionName,
    /// `scenario_interpolator1` and on.
    interpolators: [FunctionName; 32],
}

static CLOCK_NAMES: LazyLock<ClockNames> = LazyLock::new(|| ClockNames {
    unique_id: FunctionName::of("unique_id"),
    time: FunctionName::of("time"),
    render_time: FunctionName::of("render_time"),
    interpolators: std::array::from_fn(|index| FunctionName::of(&format!("scenario_interpolator{}", index + 1))),
});

impl Gen3Clock {
    /// Seconds `input` runs ahead of the clock for the owner of `number`;
    /// `None` if it does not name the clock here.
    fn phase(self, input: FunctionName, number: f32) -> Option<f32> {
        let names = &*CLOCK_NAMES;
        if input == names.unique_id {
            return Some(match self {
                Self::IndexShift => number,
                Self::ScaledIndexShift | Self::ScaledIndexScreen | Self::PeriodicIndexShift => {
                    (number as u32 & 0xFFF) as f32 * 1.37317
                }
            });
        }
        (self == Self::ScaledIndexScreen && (input == names.time || input == names.render_time)).then_some(0.0)
    }

    /// Whether `input` is one of the scenario's interpolators, of which Halo 3
    /// and ODST have four.
    fn interpolates(self, input: FunctionName) -> bool {
        let count = match self {
            Self::IndexShift | Self::ScaledIndexShift | Self::ScaledIndexScreen => 4,
            Self::PeriodicIndexShift => 32,
        };
        CLOCK_NAMES.interpolators.iter().take(count).any(|name| *name == input)
    }
}

/// One of a render method's `animated parameters`.
#[derive(Debug, Clone)]
pub struct Gen3Animation {
    /// The shader constant or the texture it moves.
    pub uniform: String,
    pub writes: Gen3Animated,
    pub function: TagFunction,
    pub input: FunctionName,
    pub range: FunctionName,
    /// Seconds to a cycle, as the tag stores it: about 0 counts as 1.
    pub period: f32,
    /// Which input names run on the clock, by game and shader.
    pub clock: Gen3Clock,
    /// Halo 4 and Halo 2 Anniversary: the function as their own rules run it
    /// ([`Self::frame`]).
    pub material: Option<Arc<MaterialFunction>>,
}

impl PartialEq for Gen3Animation {
    fn eq(&self, other: &Self) -> bool {
        self.uniform == other.uniform
            && self.writes == other.writes
            && self.input == other.input
            && self.range == other.range
            && self.period == other.period
            && self.clock == other.clock
            && self.material == other.material
            && self.function.to_bytes() == other.function.to_bytes()
    }
}

impl Gen3Animation {
    /// `evaluate_function`: the owner's named values, or else time around a
    /// period with a range of 0.
    fn inputs(&self, time: f64, owner: AnimationOwner<'_>, rules: &MaterialRules) -> (f32, f32) {
        let phase = |number: f32| self.clock.phase(self.input, number);
        match owner {
            // `object_get_function_value`: no name at all reads 1, so an
            // input without a range runs on its function's upper curve.
            AnimationOwner::Object { functions, number, interpolators } => match phase(number) {
                None if !self.unnamed() => {
                    let value = |name| if self.clock.interpolates(name) { interpolators.get(name).value } else { functions.get(name).value };
                    (value(self.input), value(self.range))
                }
                phase => (self.clocked(rules.time.of(time), phase), 0.0),
            },
            AnimationOwner::Level { number, interpolators } => match phase(number) {
                None if self.clock.interpolates(self.input) => (interpolators.get(self.input).value, 0.0),
                None if !self.unnamed() && rules.no_object == NoObjectInput::Zero => (0.0, 0.0),
                phase => (self.clocked(rules.time.of(time), phase), 0.0),
            },
        }
    }

    fn unnamed(&self) -> bool {
        self.input.is_none() && self.range.is_none()
    }

    fn clocked(&self, time: f64, phase: Option<f32>) -> f32 {
        match phase {
            // Only its fraction (Sapien `0x140B5903E`): the function's curve
            // runs from 0 to 1.
            Some(phase) if self.holds_its_phase() => phase.fract(),
            phase => cycles(&self.function, time + f64::from(phase.unwrap_or(0.0)), self.period),
        }
    }

    /// Reach's `unique_id` on a function that is not periodic: a place of its
    /// own for each copy, which holds still.
    fn holds_its_phase(&self) -> bool {
        self.clock == Gen3Clock::PeriodicIndexShift
            && self.input == CLOCK_NAMES.unique_id
            && self.function.function_type() != FunctionType::Periodic
    }

    /// The function's value at `time`; a color's is [`Self::apply`]'s.
    pub fn sample(&self, time: f64, owner: AnimationOwner<'_>, rules: &MaterialRules) -> f32 {
        let (input, range) = self.inputs(time, owner, rules);
        self.function.evaluate(input, range)
    }

    /// Writes this into `value`, the constant as it stands.
    pub fn apply(&self, value: &mut [f32; 4], time: f64, owner: AnimationOwner<'_>, rules: &MaterialRules) {
        match self.writes {
            Gen3Animated::Color => {
                let (input, range) = self.inputs(time, owner, rules);
                let color = self.function.evaluate_color(input, range);
                value[..3].copy_from_slice(&[color.red, color.green, color.blue]);
            }
            Gen3Animated::ScaleUniform => value[..2].fill(self.sample(time, owner, rules)),
            Gen3Animated::First => value[0] = self.sample(time, owner, rules),
            Gen3Animated::Second => value[1] = self.sample(time, owner, rules),
            Gen3Animated::Third => value[2] = self.sample(time, owner, rules),
            Gen3Animated::Fourth => value[3] = self.sample(time, owner, rules),
            // Picks an image, no constant.
            Gen3Animated::Frame => {}
        }
    }

    /// `render_method_submit_volatile_per_node`'s choice among `count` images.
    pub fn frame(&self, count: usize, time: f64, owner: AnimationOwner<'_>, rules: &MaterialRules) -> usize {
        // A bitmap with no images has only the first to name.
        if count == 0 {
            return 0;
        }
        if let Some(material) = &self.material {
            let image = bitmap_index(&material.function, &material.inputs, &MaterialContext::new(time, owner, rules), count);
            return usize::try_from(image).unwrap_or(0).min(count - 1);
        }
        let frame = (self.sample(time, owner, rules) % count as f32).floor() as isize;
        frame.clamp(0, count as isize - 1) as usize
    }

    /// Whether the value can differ between two frames for this kind of owner
    /// while the owner's functions hold still: when it runs on the clock. A
    /// level surface under [`NoObjectInput::Clock`] runs every name on it but
    /// an interpolator's.
    pub fn moves(&self, level: bool, rules: &MaterialRules) -> bool {
        if let Some(material) = &self.material {
            return material.inputs.moves(&material.function, !level);
        }
        if self.function.as_constant().is_some() || self.holds_its_phase() {
            return false;
        }
        // The number only shifts the phase; whether the input is a clock does
        // not depend on it.
        if self.unnamed() || self.clock.phase(self.input, 0.0).is_some() {
            return true;
        }
        level && rules.no_object == NoObjectInput::Clock && !self.clock.interpolates(self.input)
    }
}

// ------------------------------------------------ Halo 4 and Halo 2 Anniversary

/// One of a `material`'s functions. Unlike an earlier shader's, its input, its
/// range and its output modifier each run on the clock or an object's function
/// by themselves.
#[derive(Debug, Clone, PartialEq)]
pub struct MaterialFunction {
    pub function: MaterialFunctionParameter,
    pub inputs: FunctionInputs<FunctionName>,
}

impl MaterialFunction {
    pub fn of(function: &MaterialFunctionParameter) -> Self {
        Self { function: function.clone(), inputs: FunctionInputs::of(function, FunctionName::of) }
    }
}

/// A drawn surface as a `material`'s functions read it.
pub(crate) struct MaterialContext<'a> {
    owner: AnimationOwner<'a>,
    /// As the game's materials count it.
    time: f64,
}

impl<'a> MaterialContext<'a> {
    pub(crate) fn new(time: f64, owner: AnimationOwner<'a>, rules: &MaterialRules) -> Self {
        Self { owner, time: rules.time.of(time) }
    }
}

impl FunctionContext for MaterialContext<'_> {
    type Name = FunctionName;

    fn object_function(&self, name: FunctionName) -> Option<f32> {
        match self.owner {
            AnimationOwner::Object { functions, .. } => Some(functions.get(name).value),
            AnimationOwner::Level { .. } => None,
        }
    }

    fn interpolator(&self, name: FunctionName) -> f32 {
        match self.owner {
            AnimationOwner::Object { interpolators, .. } | AnimationOwner::Level { interpolators, .. } => interpolators.get(name).value,
        }
    }

    fn time(&self) -> f64 {
        self.time
    }

    fn object_index(&self) -> u32 {
        match self.owner {
            AnimationOwner::Object { number, .. } | AnimationOwner::Level { number, .. } => number as u32,
        }
    }
}

// ------------------------------------------------ Halo CE and Halo 2

/// Whether a pass draws while the object's outputs hold, for a game's
/// pass that shows only at some values: Halo CE's numeric digits.
pub trait PassVisibility: std::fmt::Debug + Send + Sync {
    fn shows(&self, outputs: &[f32; 4]) -> bool;
    /// The game's own value, for its reader to look back into.
    fn as_any(&self) -> &dyn std::any::Any;
}

/// What a game's own shader animates on a pass past the template's
/// animations, evaluated at draw: Halo CE's rows and constants.
pub trait PassAnimation: std::fmt::Debug + Send + Sync {
    /// Whether it looks different from one moment to the next.
    fn moves(&self) -> bool;
    /// Whether it moves by itself while `outputs` hold.
    fn moves_with(&self, outputs: &[f32; 4]) -> bool;
    /// Which of the object's outputs it reads.
    fn outputs_read(&self) -> [bool; 4];
    /// Whether anything here follows an object output.
    fn reads_outputs(&self) -> bool;
    /// The texture rows, reworked for `time` and `outputs`.
    fn apply_rows(&self, rows: &mut [[f32; 4]; DX9_TEXTURE_ROWS], time: f64, outputs: &[f32; 4]);
    /// The value constant `register` holds, if it animates it.
    fn constant(
        &self,
        register: u32,
        value: &mut [f32; 4],
        time: f64,
        change_colors: &[[f32; 3]; 4],
        outputs: &[f32; 4],
    );
    /// The constant that holds the way back along the view.
    fn eye_register(&self) -> Option<u32>;
}

/// What one of a shader parameter's `animation properties` drives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dx9AnimationKind {
    ScaleUniform,
    ScaleX,
    ScaleY,
    ScaleZ,
    TranslationX,
    TranslationY,
    TranslationZ,
    Rotation,
    Value,
    Color,
}

/// A parameter function the game reads by time, as in
/// `shader_setup_evaluate_overlay_animation` (Halo 2 `0xA7D2C0`).
#[derive(Debug, Clone)]
pub struct Dx9Animation {
    pub kind: Dx9AnimationKind,
    /// Seconds to a cycle, as the tag stores it: about 0 counts as 1.
    pub period: f32,
    /// `input name`: the object function this reads instead of time.
    pub held_input: Option<FunctionName>,
    /// `range name`: the object function the range reads; 1 without a name.
    pub range_input: Option<FunctionName>,
    pub function: Arc<TagFunction>,
    /// [`Self::moves`], worked out the first time it is asked: it depends
    /// only on the fields above, which nothing changes once the pass is
    /// built, and the paint asks it of every pass every frame.
    pub moves: OnceLock<bool>,
}

impl PartialEq for Dx9Animation {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind
            && self.period == other.period
            && self.held_input == other.held_input
            && self.range_input == other.range_input
            && self.function.to_bytes() == other.function.to_bytes()
    }
}

impl Dx9Animation {
    /// The named function's value, or with no name the time over the period,
    /// wrapped unless the function is periodic. A name reads 0 where no object
    /// stands behind the draw: the game has nothing to ask there.
    pub fn input(&self, time: f64, owner: AnimationOwner<'_>) -> f32 {
        match (self.held_input, owner) {
            (Some(name), AnimationOwner::Object { functions, .. }) => functions.get(name).value,
            (Some(_), AnimationOwner::Level { .. }) => 0.0,
            (None, AnimationOwner::Object { .. } | AnimationOwner::Level { .. }) => {
                cycles(&self.function, time, self.period)
            }
        }
    }

    /// The range: with no object 0, named or not.
    pub fn range(&self, owner: AnimationOwner<'_>) -> f32 {
        match owner {
            AnimationOwner::Object { functions, .. } => {
                functions.get(self.range_input.unwrap_or(FunctionName::NONE)).value
            }
            AnimationOwner::Level { .. } => 0.0,
        }
    }

    /// This animation run as `kind`: the same function gives a number or a
    /// color by what the pass reads (Halo 2 Sapien 0xA7CC41).
    pub fn run_as(&self, kind: Dx9AnimationKind) -> Self {
        let moves = if kind == self.kind { self.moves.clone() } else { OnceLock::new() };
        Self { kind, moves, ..self.clone() }
    }

    pub fn scalar(&self, time: f64, owner: AnimationOwner<'_>) -> f32 {
        self.function.evaluate(self.input(time, owner), self.range(owner))
    }

    pub fn vector(&self, time: f64, owner: AnimationOwner<'_>) -> [f32; 4] {
        self.value(self.input(time, owner), self.range(owner))
    }

    fn value(&self, input: f32, range: f32) -> [f32; 4] {
        if self.kind == Dx9AnimationKind::Color {
            let color = self.function.evaluate_color(input, range);
            [color.red, color.green, color.blue, 1.0]
        } else {
            [self.function.evaluate(input, range); 4]
        }
    }

    /// Whether this shows: a transform always can, but a value or color may
    /// wander by less than a step of the frame. Sampled once, then kept.
    pub fn moves(&self) -> bool {
        *self.moves.get_or_init(|| self.sample_moves())
    }

    /// [`Self::moves`], sampled: sixteen moments of a period, on the two
    /// curves that a range of 0 (a level's surface) and of 1 (an object's)
    /// read.
    fn sample_moves(&self) -> bool {
        if self.held_input.is_some() || self.function.as_constant().is_some() {
            return false;
        }
        if self.is_transform() {
            return true;
        }
        const SAMPLES: u32 = 16;
        const VISIBLE: f32 = 2.0 / 255.0;
        let at = |sample: u32, range: f32| {
            let seconds = cycle(self.period) * f64::from(sample) / f64::from(SAMPLES);
            self.value(cycles(&self.function, seconds, self.period), range)
        };
        [0.0, 1.0].into_iter().any(|range| {
            let first = at(0, range);
            (1..SAMPLES).any(|sample| {
                at(sample, range).iter().zip(first).any(|(value, first)| (value - first).abs() >= VISIBLE)
            })
        })
    }

    pub fn is_transform(&self) -> bool {
        !matches!(self.kind, Dx9AnimationKind::Value | Dx9AnimationKind::Color)
    }
}

/// The first value or color of a parameter's animations: a draw reads the
/// first of the parameter's overlays alone (Halo 2 Sapien 0xA80C06).
pub fn animated_vector(animations: &[Dx9Animation], time: f64, owner: AnimationOwner<'_>) -> Option<[f32; 4]> {
    animations
        .iter()
        .find(|animation| !animation.is_transform())
        .map(|first| first.vector(time, owner))
}

/// The bytes of a `mapping_function`, as the engine's H2 function.
pub fn animation_function(property: &TagStruct<'_>) -> Option<TagFunction> {
    tag_function_at(property, "function")
}

/// How a pass holds a texture transform in one register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dx9RowForm {
    Row1,
    Row2,
    /// The last of a 3D map's three: `xyzw row3 (3D affine xform)`.
    Row3,
    SimpleXform,
    ScaleXy,
    ScaleZw,
}

/// A texture transform to rebuild each frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Dx9AnimatedRow {
    pub register: usize,
    pub form: Dx9RowForm,
    pub scale: [f32; 3],
    pub animations: Vec<Dx9Animation>,
}

impl Dx9AnimatedRow {
    /// `sub_6D8B60`, which turns about the middle of the map. Scale reaches
    /// the turn and not the translation, which `sub_9185D0` writes straight
    /// into its register each frame.
    pub fn apply(&self, rows: &mut [[f32; 4]; DX9_TEXTURE_ROWS], time: f64, owner: AnimationOwner<'_>) {
        let [mut scale_x, mut scale_y, mut scale_z] = self.scale;
        let (mut move_x, mut move_y, mut move_z, mut angle) = (0.0, 0.0, 0.0, 0.0);
        for animation in &self.animations {
            let value = animation.scalar(time, owner);
            match animation.kind {
                Dx9AnimationKind::ScaleUniform => {
                    (scale_x, scale_y, scale_z) = (value, value, value)
                }
                Dx9AnimationKind::ScaleX => scale_x = value,
                Dx9AnimationKind::ScaleY => scale_y = value,
                Dx9AnimationKind::ScaleZ => scale_z = value,
                Dx9AnimationKind::TranslationX => move_x = value,
                Dx9AnimationKind::TranslationY => move_y = value,
                Dx9AnimationKind::TranslationZ => move_z = value,
                Dx9AnimationKind::Rotation => angle = value,
                Dx9AnimationKind::Value | Dx9AnimationKind::Color => {}
            }
        }
        let (sin, cos): (f32, f32) = f32::sin_cos(angle);
        let offset_x = (sin + 1.0 - cos) * 0.5 * scale_x + move_x;
        let offset_y = (1.0 - cos - sin) * 0.5 * scale_y + move_y;
        let Some(row) = rows.get_mut(self.register) else {
            return;
        };
        match self.form {
            Dx9RowForm::Row1 => *row = [cos * scale_x, -sin * scale_x, 0.0, offset_x],
            Dx9RowForm::Row2 => *row = [sin * scale_y, cos * scale_y, 0.0, offset_y],
            Dx9RowForm::Row3 => *row = [0.0, 0.0, scale_z, move_z],
            Dx9RowForm::SimpleXform => *row = [cos * scale_x, cos * scale_y, offset_x, offset_y],
            Dx9RowForm::ScaleXy => (row[0], row[1]) = (cos * scale_x, cos * scale_y),
            Dx9RowForm::ScaleZw => (row[2], row[3]) = (cos * scale_x, cos * scale_y),
        }
    }
}

/// Animations of a tint, with the components they write.
pub type Dx9AnimatedTint = ([bool; 4], Vec<Dx9Animation>);

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::tag_function::{FunctionEncoding, H2Function};

    const LEVEL: AnimationOwner<'static> = AnimationOwner::Level { number: 0.0, interpolators: FunctionsAt::EMPTY };

    /// A function whose output is its input.
    fn identity() -> TagFunction {
        let mut bytes = H2Function::new(FunctionType::Identity).to_bytes();
        // Its output runs from 0 (at 4) to 1 (at 8).
        bytes[8..12].copy_from_slice(&1.0f32.to_le_bytes());
        TagFunction::parse_encoded(FunctionEncoding::H2, &bytes).unwrap()
    }

    fn gen3(input: &str, clock: Gen3Clock) -> Gen3Animation {
        Gen3Animation {
            uniform: String::new(),
            writes: Gen3Animated::First,
            function: identity(),
            input: FunctionName::of(input),
            range: FunctionName::NONE,
            period: 0.0,
            clock,
            material: None,
        }
    }

    fn dx9(input: Option<&str>) -> Dx9Animation {
        Dx9Animation {
            kind: Dx9AnimationKind::Value,
            period: 0.0,
            held_input: input.map(FunctionName::of),
            range_input: None,
            function: Arc::new(identity()),
            moves: OnceLock::new(),
        }
    }

    fn near(left: f32, right: f32) -> bool {
        (left - right).abs() < 1e-4
    }

    /// A bitmap with no images names the first rather than clamping into an
    /// empty range, which panics.
    #[test]
    fn a_frame_among_no_images_is_the_first() {
        let animation = Gen3Animation { writes: Gen3Animated::Frame, ..gen3("", Gen3Clock::IndexShift) };
        assert_eq!(animation.frame(0, 0.5, LEVEL, &MaterialRules::HALO3), 0);
        assert_eq!(animation.frame(1, 0.5, LEVEL, &MaterialRules::HALO3), 0);
    }

    /// Halo 3's level parts have no object: whatever the input names, the
    /// function runs on the clock, and `moves` says so. The controls: an
    /// object's own value, a name it lacks, and an interpolator, which holds.
    #[test]
    fn a_name_runs_on_the_clock_where_no_object_is() {
        let rules = &MaterialRules::HALO3;
        let named = gen3("illum_intensity", Gen3Clock::IndexShift);
        assert!(near(named.sample(2.25, LEVEL, rules), 0.25), "a period of 0 is a second");
        assert!(named.moves(true, rules) && !named.moves(false, rules));

        let list = [(FunctionName::of("illum_intensity"), 0.75)];
        let object = AnimationOwner::Object { functions: FunctionsAt::fixed(&list), number: 3.0, interpolators: FunctionsAt::EMPTY };
        assert_eq!(named.sample(2.25, object, rules), 0.75);
        assert_eq!(gen3("other", Gen3Clock::IndexShift).sample(2.25, object, rules), 0.0);

        let interpolators = [(FunctionName::of("scenario_interpolator1"), 0.5)];
        let level = AnimationOwner::Level { number: 0.0, interpolators: FunctionsAt::fixed(&interpolators) };
        let interpolated = gen3("scenario_interpolator1", Gen3Clock::IndexShift);
        assert_eq!(interpolated.sample(2.25, level, rules), 0.5);
        assert!(!interpolated.moves(true, rules));
    }

    #[test]
    fn an_object_material_reads_its_scenario_interpolators_from_the_level() {
        let name = FunctionName::of("scenario_interpolator1");
        let outputs = [(name, 0.75)];
        let settings = [(name, 0.25)];
        let owner = AnimationOwner::Object {
            functions: FunctionsAt::fixed(&outputs),
            number: 3.0,
            interpolators: FunctionsAt::fixed(&settings),
        };
        let context = MaterialContext::new(1.0, owner, &MaterialRules::HALO4);
        assert_eq!(context.object_function(name), Some(0.75));
        assert_eq!(context.interpolator(name), 0.25);
        let reach = gen3("scenario_interpolator1", Gen3Clock::PeriodicIndexShift);
        assert_eq!(reach.sample(1.0, owner, &MaterialRules::REACH), 0.25);
    }

    /// What `unique_id` does in each game: Halo 3 adds the number, ODST its
    /// low 12 bits scaled, Reach holds a function that is not periodic at it.
    #[test]
    fn unique_id_is_each_games_own_shift() {
        let at = |clock, number, rules: &MaterialRules| {
            gen3("unique_id", clock).sample(0.5, AnimationOwner::Level { number, interpolators: FunctionsAt::EMPTY }, rules)
        };
        assert!(near(at(Gen3Clock::IndexShift, 0.25, &MaterialRules::HALO3), 0.75));
        let shift = 7.0 * 1.37317f32;
        assert!(near(at(Gen3Clock::ScaledIndexShift, 4103.0, &MaterialRules::ODST), (0.5 + shift).fract()));
        assert!(near(at(Gen3Clock::PeriodicIndexShift, 0.0, &MaterialRules::REACH), 0.0));
        assert!(near(at(Gen3Clock::PeriodicIndexShift, 7.0, &MaterialRules::REACH), shift.fract()), "a copy stays on the curve");
        assert!(!gen3("unique_id", Gen3Clock::PeriodicIndexShift).moves(true, &MaterialRules::REACH));
        assert!(gen3("unique_id", Gen3Clock::ScaledIndexShift).moves(true, &MaterialRules::ODST));
        // `time` is a clock to ODST's screen shaders alone.
        let screen = gen3("time", Gen3Clock::ScaledIndexScreen);
        assert!(screen.moves(false, &MaterialRules::ODST));
        assert!(!gen3("time", Gen3Clock::ScaledIndexShift).moves(false, &MaterialRules::ODST));
    }

    /// `evaluate_function` in Halo 3, ODST and Reach: a parameter that names
    /// neither an input nor a range runs on the clock with a range of 0, on an
    /// object as on a level part. The control: a named input on the object
    /// reads the object's value.
    #[test]
    fn nothing_named_runs_on_time() {
        let list = [(FunctionName::of("power"), 0.75)];
        let object = AnimationOwner::Object { functions: FunctionsAt::fixed(&list), number: 0.0, interpolators: FunctionsAt::EMPTY };
        for (clock, rules) in [
            (Gen3Clock::IndexShift, &MaterialRules::HALO3),
            (Gen3Clock::ScaledIndexShift, &MaterialRules::ODST),
            (Gen3Clock::PeriodicIndexShift, &MaterialRules::REACH),
        ] {
            let unnamed = gen3("", clock);
            for owner in [object, LEVEL] {
                let (input, range) = unnamed.inputs(2.25, owner, rules);
                assert!(near(input, 0.25) && range == 0.0, "{clock:?}: {input} {range}");
            }
            assert_eq!(gen3("power", clock).sample(2.25, object, rules), 0.75, "{clock:?}: control");
        }
    }

    /// Halo 3 Sapien `0x1407F3C00` and `0x1407F4F00`.
    #[test]
    fn level_parts_run_out_of_step() {
        assert_eq!(level_phase(LevelOwner::Cluster { bsp: 2, cluster: 3, part: 1 }), 16.0 * 50.0 + 255.0);
        assert_eq!(level_phase(LevelOwner::Instance(41)), 41.0);
        assert_eq!(level_phase(LevelOwner::Sky), 0.0);
    }

    /// Halo 2 `0xA7D2C0`: a level surface reads 0 for a named input and for
    /// every range, and a period of 0 is a second, so the energy field's
    /// scroll comes around. The controls: an object's own value and its range
    /// of 1.
    #[test]
    fn halo_2_reads_nothing_where_no_object_is() {
        let list = [(FunctionName::of("shield"), 0.75)];
        let object = AnimationOwner::Object { functions: FunctionsAt::fixed(&list), number: 0.0, interpolators: FunctionsAt::EMPTY };
        let named = dx9(Some("shield"));
        assert_eq!((named.input(3.0, LEVEL), named.range(LEVEL)), (0.0, 0.0));
        assert_eq!((named.input(3.0, object), named.range(object)), (0.75, 1.0));
        assert!(!named.moves());

        let scroll = dx9(None);
        assert!(near(scroll.input(5.25, LEVEL), 0.25));
        assert!(near(scroll.scalar(100_000.5, LEVEL), 0.5), "still exact after a day");
        assert!(scroll.moves());
    }
}
