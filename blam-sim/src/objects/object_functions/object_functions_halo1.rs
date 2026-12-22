//! Halo CE's object functions: the `A out` to `D out` a shader's animation,
//! fade and meter sources read.
//!
//! `object_compute_function_values` works them out from four inputs, each a
//! number the object's type exports. It runs once a tick, and once as the
//! object is made (`0x4A9480`, from `0x4A7459` and `0x4A31B3`); between ticks
//! a function that runs with time is worked out for the moment itself. The
//! time is the level's in seconds, which never wraps (`0x5053B0`), and 57 ticks
//! more for each index of the object, so like objects run out of step.
//!
//! An `additive` function adds to what it put out the tick before and wraps at
//! 1. What came of it is a sum over the ticks, not a value of the present
//! input: raised for a moment, it stays where it got to.
//!
//! What tool precomputes comes from no code in reach: `rate`, the bounds'
//! default and the step size are as Xbox maps have them baked, against their
//! fields.

use std::sync::LazyLock;

use blam_tags::{TagFile, TagStruct};

use crate::game::game_rules::HALO1_TICK_RATE;
use crate::math::function_definitions_halo1::transition_evaluate;
use crate::math::periodic_functions_halo1::periodic_evaluate;
use crate::objects::object_functions::names::{FunctionName, FunctionValue};
use crate::objects::object_functions::read::FunctionInputs;
use crate::tag_files::tag_options_halo1::{CeOption, PeriodicFunction, TransitionFunction, ce_options};

pub const INPUTS: [&str; 4] = ["A in", "B in", "C in", "D in"];
pub const OUTPUTS: [&str; 4] = ["A out", "B out", "C out", "D out"];

/// How far above its lower bound a function has to be to be on.
const ACTIVATING_ABOVE: f32 = 0.0001;

/// How far the clock of an object runs ahead for each index, seconds.
const SECONDS_PER_OBJECT: f64 = 57.0 / HALO1_TICK_RATE as f64;

ce_options! {
    /// `scale function by` and its like, as the `scale period by` list
    /// names them: nothing, four inputs, then four outputs.
    enum SourceOption {
        None = "none",
        AIn = "A in",
        BIn = "B in",
        CIn = "C in",
        DIn = "D in",
        AOut = "A out",
        BOut = "B out",
        COut = "C out",
        DOut = "D out",
    }
}

/// What a function reads to scale or add to its value: nothing, one of
/// the object's inputs, or one of its outputs, each 0 to 3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ReadsFrom {
    #[default]
    Nothing,
    Input(usize),
    Output(usize),
}

impl ReadsFrom {
    fn read(block: &TagStruct<'_>, field: &str) -> Self {
        Self::of(SourceOption::read(*block, field).unwrap_or_default())
    }

    fn of(option: SourceOption) -> Self {
        match option.number() {
            0 => Self::Nothing,
            number @ 1..=4 => Self::Input(number - 1),
            number => Self::Output(number - 5),
        }
    }
}

ce_options! {
    /// A function's `bounds mode`.
    enum BoundsMode {
        Clip = "clip",
        ClipAndNormalize = "clip and normalize",
        ScaleToFit = "scale to fit",
    }
}

/// Everything a type of object can export, in the order its groups list them:
/// object, unit, biped, vehicle, weapon, projectile, device. An item exports
/// nothing of its own.
const EXPORTS: [&str; 90] = [
    "body vitality",
    "shield vitality",
    "recent body damage",
    "recent shield damage",
    "random constant",
    "umbrella shield vitality",
    "shield stun",
    "recent umbrella shield vitality",
    "umbrella shield stun",
    "region #00 damage",
    "region #01 damage",
    "region #02 damage",
    "region #03 damage",
    "region #04 damage",
    "region #05 damage",
    "region #06 damage",
    "region #07 damage",
    "alive",
    "compass",
    "driver seat power",
    "gunner seat power",
    "aiming change",
    "mouth aperture",
    "integrated light power",
    "can blink",
    "shield sapping",
    "flying velocity",
    "speed absolute",
    "speed forward",
    "speed backward",
    "slide absolute",
    "slide left",
    "slide right",
    "speed slide maximum",
    "turn absolute",
    "turn left",
    "turn right",
    "crouch",
    "jump",
    "walk",
    "velocity air",
    "velocity water",
    "velocity ground",
    "velocity forward",
    "velocity left",
    "velocity up",
    "left tread position",
    "right tread position",
    "left tread velocity",
    "right tread velocity",
    "front left tire position",
    "front right tire position",
    "back left tire position",
    "back right tire position",
    "front left tire velocity",
    "front right tire velocity",
    "back left tire velocity",
    "back right tire velocity",
    "wingtip contrail",
    "hover",
    "thrust",
    "engine hack",
    "wingtip contrail new",
    "heat",
    "primary ammunition",
    "secondary ammunition",
    "primary rate of fire",
    "secondary rate of fire",
    "ready",
    "primary ejection port",
    "secondary ejection port",
    "overheated",
    "primary charged",
    "secondary charged",
    "illumination",
    "age",
    "integrated light",
    "primary firing",
    "secondary firing",
    "primary firing on",
    "secondary firing on",
    "range remaining",
    "time remaining",
    "tracer",
    "power",
    "change in power",
    "position",
    "change in position",
    "locked",
    "delay",
];

static EXPORT_NAMES: LazyLock<[FunctionName; EXPORTS.len()]> = LazyLock::new(|| EXPORTS.map(FunctionName::of));

/// What the object's type puts into one of `A in` to `D in`: a place in the
/// list of everything a type can export. `None` for an input left at `none`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CeFunctionSource(pub Option<u8>);

impl CeFunctionSource {
    fn of(option: &str) -> Self {
        Self(EXPORTS.iter().position(|export| *export == option).and_then(|at| u8::try_from(at).ok()))
    }

    /// The export's name, by which [`FunctionInputs`] has a number for it.
    pub fn name(self) -> Option<FunctionName> {
        EXPORT_NAMES.get(usize::from(self.0?)).copied()
    }
}

/// An input's value on an object at rest, as the `*_export_function_values`
/// give it: vitality and `alive` full, damage and motion nothing; a device as
/// a scenario places one by default (`device_add_scenario_information`:
/// powered, at position 0); a weapon `ready` with its magazines full; `compass`
/// facing north. `random constant` is drawn once per object, so
/// [`FunctionInputs::at_rest`] has one for each; without it a middle.
fn resting_input(name: &str, weapon: Option<&TagStruct<'_>>) -> f32 {
    let magazine = |index: usize| {
        let magazines = weapon.map(|weapon| weapon.elements("magazines")).unwrap_or_default();
        f32::from(u8::from(magazines.get(index).is_some_and(|magazine| magazine.int("rounds loaded maximum") != 0)))
    };
    match name {
        "body vitality" | "shield vitality" | "alive" | "can blink" | "ready" | "power" => 1.0,
        "random constant" | "compass" => 0.5,
        "primary ammunition" => magazine(0),
        "secondary ammunition" => magazine(1),
        _ => 0.0,
    }
}

#[derive(Debug, Clone)]
pub struct CeObjectFunction {
    invert: bool,
    /// Adds to its last value each tick, wrapping at 1.
    additive: bool,
    /// One over the period, which a 0 leaves at 1.
    rate: f32,
    scale_period_by: ReadsFrom,
    function: PeriodicFunction,
    scale_function_by: ReadsFrom,
    wobble_function: PeriodicFunction,
    wobble_rate: f32,
    wobble_magnitude: f32,
    square_threshold: f32,
    steps: i32,
    sawtooth: i32,
    add: ReadsFrom,
    scale_result_by: ReadsFrom,
    map_to: TransitionFunction,
    bounds_mode: BoundsMode,
    bounds: [f32; 2],
    scale_by: f32,
    /// `always active`: it stays on at its lower bound.
    always_active: bool,
    /// `turn off with`: the function whose being off turns this one off.
    turn_off_with: Option<usize>,
}

fn inverse(value: f32) -> f32 {
    if value > 0.0 { 1.0 / value } else { 0.0 }
}

/// The object's inputs, and its outputs as they stand.
#[derive(Clone, Copy)]
struct Values<'a> {
    inputs: &'a [f32; 4],
    outputs: &'a [FunctionValue; 4],
}

impl Values<'_> {
    /// What `source` reads, or none for no source.
    fn get(&self, source: ReadsFrom) -> Option<f32> {
        match source {
            ReadsFrom::Nothing => None,
            ReadsFrom::Input(index) => Some(self.inputs[index]),
            ReadsFrom::Output(index) => Some(self.outputs[index].value),
        }
    }
}

impl CeObjectFunction {
    fn read(block: &TagStruct<'_>) -> Self {
        let source = |field: &str| ReadsFrom::read(block, field);
        let bounds = block.bounds("bounds");
        let flagged = |option: &str| block.has_flag("flags", option);
        Self {
            invert: flagged("invert"),
            additive: flagged("additive"),
            always_active: flagged("always active"),
            turn_off_with: block.index("turn off with").filter(|index| *index < OUTPUTS.len()),
            rate: Some(block.real("period")).filter(|period| *period > 0.0).map_or(1.0, |period| 1.0 / period),
            scale_period_by: source("scale period by"),
            function: PeriodicFunction::read(*block, "function").unwrap_or_default(),
            scale_function_by: source("scale function by"),
            wobble_function: PeriodicFunction::read(*block, "wobble function").unwrap_or_default(),
            // Tool's postprocess (`sub_4A09A0`) leaves it be, and the game
            // multiplies the time by it.
            wobble_rate: block.real("wobble period"),
            wobble_magnitude: block.real("wobble magnitude"),
            square_threshold: block.real("square wave threshold"),
            steps: block.int("step count") as i32,
            sawtooth: block.int("sawtooth count") as i32,
            add: source("add"),
            scale_result_by: source("scale result by"),
            map_to: TransitionFunction::read(*block, "map to").unwrap_or_default(),
            bounds_mode: BoundsMode::read(*block, "bounds mode").unwrap_or_default(),
            // Tool's postprocess: bounds that meet become nothing to one.
            bounds: if bounds[0] == bounds[1] { [0.0, 1.0] } else { bounds },
            scale_by: block.real("scale by"),
        }
    }

    /// `object_compute_function_values` for one function `time` seconds in:
    /// its value, and whether it is on, which it stops being at its lower bound
    /// unless `always active`. Of an additive one, what this tick adds.
    fn evaluate(&self, values: Values<'_>, time: f64) -> FunctionValue {
        let [lower, upper] = self.bounds;
        let mut rate = f64::from(self.rate);
        if let Some(scale) = values.get(self.scale_period_by).filter(|scale| *scale > 0.0) {
            rate /= f64::from(scale);
        }
        let mut value = periodic_evaluate(self.function, rate * time);
        if let Some(scale) = values.get(self.scale_function_by) {
            value *= scale;
        }
        if self.invert {
            value = 1.0 - value;
        }
        if self.wobble_magnitude != 0.0 {
            let wobble = periodic_evaluate(self.wobble_function, f64::from(self.wobble_rate) * time);
            value += (wobble - 0.5) * self.wobble_magnitude * 2.0;
        }
        if self.square_threshold != 0.0 {
            value = if value <= self.square_threshold { 0.0 } else { 1.0 };
        }
        if self.steps > 1 {
            value = (self.steps as f32 * value).floor() * inverse((self.steps - 1) as f32);
        }
        // Tool bakes one over one less than the count, nothing for one or less;
        // the game wraps by it where it is something.
        if self.sawtooth > 1 {
            value %= 1.0 / (self.sawtooth - 1) as f32;
        }
        if let Some(add) = values.get(self.add) {
            value = (value + add).min(1.0);
        }
        if let Some(scale) = values.get(self.scale_result_by) {
            value *= scale;
        }
        let mut value = transition_evaluate(self.map_to, value);
        if self.scale_by > 0.0 {
            value *= self.scale_by;
        }
        if self.bounds_mode == BoundsMode::ScaleToFit {
            let value = (upper - lower) * value + lower;
            return FunctionValue { value, on: value > lower + ACTIVATING_ABOVE || self.always_active };
        }
        let on = value > lower + ACTIVATING_ABOVE;
        value = if on { value.min(upper) } else { lower.min(upper) };
        if self.bounds_mode == BoundsMode::ClipAndNormalize {
            value = (value - lower) * inverse(upper - lower);
        }
        FunctionValue { value, on: on || self.always_active }
    }

    /// The values it reads.
    fn sources(&self) -> [ReadsFrom; 4] {
        [self.scale_period_by, self.scale_function_by, self.add, self.scale_result_by]
    }
}

/// The four functions of one definition.
#[derive(Debug, Clone)]
pub struct CeObjectFunctions {
    pub inputs: [CeFunctionSource; 4],
    pub functions: [Option<CeObjectFunction>; 4],
    /// What each input reads at rest.
    resting: [f32; 4],
    imports: Vec<FunctionName>,
    made: Vec<FunctionName>,
}

impl CeObjectFunctions {
    /// Reads the object's chain of parent structs from the object up: a type's
    /// inputs replace those of the groups beneath it.
    pub(super) fn read(object: &TagStruct<'_>) -> Option<Self> {
        let chain = chain_from(*object)?;
        let mut inputs = [CeFunctionSource(None); 4];
        let mut resting = [0.0; 4];
        let weapon = chain.iter().find(|level| level.field("magazines").is_some());
        for level in chain.iter().rev() {
            for (index, field) in INPUTS.into_iter().enumerate() {
                // By the name as stored: the editors read the `#` of `region
                // #00 damage` as the start of its help.
                let option = level.field(field).and_then(|field| field.enum_option()).unwrap_or("none");
                if option != "none" {
                    inputs[index] = CeFunctionSource::of(option);
                    resting[index] = resting_input(option, weapon);
                }
            }
        }
        let block = chain.last()?.elements("functions");
        let functions = std::array::from_fn(|index| block.get(index).map(CeObjectFunction::read));
        Some(Self::new(inputs, resting, functions))
    }

    fn new(inputs: [CeFunctionSource; 4], resting: [f32; 4], functions: [Option<CeObjectFunction>; 4]) -> Self {
        let mut found = Self { inputs, functions, resting, imports: Vec::new(), made: Vec::new() };
        let has = std::array::from_fn(|slot| found.functions[slot].is_some());
        found.made = (0..4).filter(|slot| has[*slot]).map(|slot| FunctionName::HALO1_OUTPUTS[slot]).collect();
        let read = found.reaching(has).0;
        for name in (0..4).filter(|slot| read[*slot]).filter_map(|slot| found.inputs[slot].name()) {
            if !found.imports.contains(&name) {
                found.imports.push(name);
            }
        }
        found
    }

    /// The type's exports that change one of the functions.
    pub(super) fn imports(&self) -> &[FunctionName] {
        &self.imports
    }

    /// The outputs it has a function for.
    pub(super) fn made(&self) -> &[FunctionName] {
        &self.made
    }

    /// `A in` to `D in` with `inputs` set.
    pub(super) fn input_values(&self, inputs: &FunctionInputs) -> [f32; 4] {
        std::array::from_fn(|slot| self.inputs[slot].name().and_then(|name| inputs.get(name)).unwrap_or(self.resting[slot]))
    }

    /// The clock of the object with this index, `time` seconds into the level.
    pub(super) fn clock(object: u32, time: f64) -> f64 {
        time + SECONDS_PER_OBJECT * f64::from(object)
    }

    /// The four outputs `time` seconds in on the object's clock. `sums` is
    /// what the additive ones have come to. One that a `turn off with` names
    /// and that is off turns the other off; a later one is read as it stood the
    /// tick before, which working them out twice gives. A function the object
    /// lacks is 0 and off.
    pub(super) fn outputs(&self, inputs: &[f32; 4], time: f64, sums: &[f32; 4]) -> [FunctionValue; 4] {
        let mut outputs = [FunctionValue::OFF; 4];
        for _ in 0..2 {
            for (slot, function) in self.functions.iter().enumerate() {
                let Some(function) = function else { continue };
                let mut output = self.evaluate(function, inputs, &outputs, time);
                if function.additive {
                    output.value = sums[slot];
                }
                outputs[slot] = output;
            }
        }
        outputs
    }

    fn evaluate(&self, function: &CeObjectFunction, inputs: &[f32; 4], outputs: &[FunctionValue; 4], time: f64) -> FunctionValue {
        let output = function.evaluate(Values { inputs, outputs }, time);
        let held_off = function.turn_off_with.is_some_and(|other| !outputs[other].on);
        FunctionValue { on: output.on && !held_off, ..output }
    }

    /// One update of the game: `outputs` from the tick before to this one,
    /// whose additive values add up.
    pub(super) fn tick(&self, inputs: &[f32; 4], time: f64, outputs: &mut [FunctionValue; 4]) {
        for (slot, function) in self.functions.iter().enumerate() {
            let Some(function) = function else { continue };
            let mut output = self.evaluate(function, inputs, outputs, time);
            if function.additive {
                output.value = (outputs[slot].value + output.value) % 1.0;
            }
            outputs[slot] = output;
        }
    }

    /// Whether any function adds up.
    pub(super) fn adds_up(&self) -> bool {
        self.functions.iter().flatten().any(|function| function.additive)
    }

    /// What each additive function adds a tick, where that never changes while
    /// `inputs` stay; none where one of them reads something that moves.
    pub(super) fn steps(&self, inputs: &[f32; 4]) -> Option<[f32; 4]> {
        let mut steps = [0.0; 4];
        let outputs = self.outputs(inputs, 0.0, &[0.0; 4]);
        for (slot, function) in self.functions.iter().enumerate() {
            let Some(function) = function.as_ref().filter(|function| function.additive) else { continue };
            if self.runs(function, inputs) || self.reads_moving(function, inputs, 0) {
                return None;
            }
            steps[slot] = function.evaluate(Values { inputs, outputs: &outputs }, 0.0).value;
        }
        Some(steps)
    }

    /// Whether anything among the outputs `read` moves with time while
    /// `inputs` stay.
    pub(super) fn moves(&self, read: &[FunctionName], inputs: &FunctionInputs) -> bool {
        let inputs = self.input_values(inputs);
        read.iter().filter_map(|name| name.halo1_output()).any(|slot| self.slot_moves(slot, &inputs, 0))
    }

    fn slot_moves(&self, slot: usize, inputs: &[f32; 4], depth: usize) -> bool {
        let Some(function) = &self.functions[slot] else { return false };
        // Deeper than there are outputs, they read each other in a ring.
        if depth > OUTPUTS.len() {
            return false;
        }
        if self.runs(function, inputs) || self.reads_moving(function, inputs, depth) {
            return true;
        }
        function.additive && {
            let outputs = self.outputs(inputs, 0.0, &[0.0; 4]);
            function.evaluate(Values { inputs, outputs: &outputs }, 0.0).value != 0.0
        }
    }

    /// Whether `function` changes with time by itself. One scaled by an input
    /// at 0 stands still.
    fn runs(&self, function: &CeObjectFunction, inputs: &[f32; 4]) -> bool {
        let nothing = |source: ReadsFrom| matches!(source, ReadsFrom::Input(index) if inputs[index] == 0.0);
        let turns = !function.function.is_constant() && !nothing(function.scale_function_by);
        let wobbles = !function.wobble_function.is_constant() && function.wobble_magnitude != 0.0 && function.wobble_rate != 0.0;
        (turns || wobbles) && !nothing(function.scale_result_by)
    }

    fn reads_moving(&self, function: &CeObjectFunction, inputs: &[f32; 4], depth: usize) -> bool {
        let read = function.sources().into_iter().filter_map(|source| match source {
            ReadsFrom::Output(slot) => Some(slot),
            ReadsFrom::Nothing | ReadsFrom::Input(_) => None,
        });
        read.chain(function.turn_off_with).any(|slot| self.slot_moves(slot, inputs, depth + 1))
    }

    /// Which inputs, and which outputs, can change the outputs marked in
    /// `read`, following one function's reads of another's output.
    fn reaching(&self, mut read: [bool; 4]) -> ([bool; 4], [bool; 4]) {
        let mut inputs = [false; 4];
        loop {
            let before = read;
            for (slot, function) in self.functions.iter().enumerate() {
                let Some(function) = function.as_ref().filter(|_| before[slot]) else { continue };
                // The gate changes activity even when the output's magnitude
                // is unchanged (e.g. a powered vehicle at zero speed).
                if let Some(gate) = function.turn_off_with {
                    read[gate] = true;
                }
                for source in function.sources() {
                    match source {
                        ReadsFrom::Input(input) => inputs[input] = true,
                        ReadsFrom::Output(output) => read[output] = true,
                        ReadsFrom::Nothing => {}
                    }
                }
            }
            if read == before {
                return (inputs, read);
            }
        }
    }
}

/// What a held trigger gives `weapon_effect_new` for its firing effect: its
/// rate, which climbs to 1 while held, and its error, none on a cool weapon.
/// Reloading, readying, damage and the rest give 0 and 0.
pub const CE_EVENT_SCALES: [f32; 2] = [1.0, 0.0];

/// An object's chain of parent structs, ending at `object`.
pub fn struct_chain(object: &TagFile) -> Option<Vec<TagStruct<'_>>> {
    chain_from(object.root())
}

fn chain_from(root: TagStruct<'_>) -> Option<Vec<TagStruct<'_>>> {
    let mut chain = vec![root];
    loop {
        let last = *chain.last()?;
        if last.field("functions").is_some() {
            return Some(chain);
        }
        chain.push(last.fields_all().find_map(|field| field.as_struct())?);
    }
}

/// The shader `render_object_list` lays over the object: group and path.
pub fn read_ce_modifier_shader(object: &TagFile) -> Option<(u32, String)> {
    let shader = struct_chain(object)?.last()?.reference("modifier shader")?;
    Some((shader.group, shader.name.to_owned()))
}

/// The bitmap image the object makes every shader draw, 0 for each its own.
pub fn read_ce_forced_permutation(object: &TagFile) -> usize {
    struct_chain(object)
        .and_then(|chain| usize::try_from(chain.last()?.int("forced shader permutation index")).ok())
        .unwrap_or(0)
}

/// For tests: `function` with a `period` of 1, reading none of the
/// object's values and clipped to 0 to 1.
#[cfg(test)]
pub(super) fn test_function(function: PeriodicFunction) -> CeObjectFunction {
    CeObjectFunction {
        invert: false,
        additive: false,
        rate: 1.0,
        scale_period_by: ReadsFrom::Nothing,
        function,
        scale_function_by: ReadsFrom::Nothing,
        wobble_function: PeriodicFunction::One,
        wobble_rate: 0.0,
        wobble_magnitude: 0.0,
        square_threshold: 0.0,
        steps: 0,
        sawtooth: 0,
        add: ReadsFrom::Nothing,
        scale_result_by: ReadsFrom::Nothing,
        map_to: TransitionFunction::Linear,
        bounds_mode: BoundsMode::Clip,
        bounds: [0.0, 1.0],
        scale_by: 0.0,
        always_active: false,
        turn_off_with: None,
    }
}

#[cfg(test)]
#[path = "object_functions_halo1_tests.rs"]
mod tests;
