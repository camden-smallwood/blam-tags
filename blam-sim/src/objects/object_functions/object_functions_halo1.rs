//! Halo CE's object functions: the `A out` to `D out` a shader's animation,
//! fade and meter sources read, for an object at rest in a preview.
//!
//! `object_compute_function_values`, from inputs as the `*_export_function_values`
//! leave them on an undamaged object nothing is using. What it precomputes
//! comes from no code in reach: `rate`, the bounds' default and the step size
//! are as Xbox maps have them baked, against their fields.

use blam_tags::{TagFieldData, TagFile, TagStruct};

use blam_tags::math::color_math::{RgbInterpolation, rgb_colors_interpolate_halo1};
use crate::tag_files::tag_fields::has_flag;
use crate::game::game_rules::HALO1_TICK_RATE;
use crate::objects::object_functions::ChangeColors;
use crate::objects::object_functions::ChangePermutation;
use crate::tag_files::tag_options_halo1::CeOption;
use crate::tag_files::tag_options_halo1::PeriodicFunction;
use crate::tag_files::tag_options_halo1::TransitionFunction;
use crate::tag_files::tag_options_halo1::ce_options;
use crate::math::periodic_functions_halo1::periodic_evaluate;
use crate::math::function_definitions_halo1::transition_evaluate;

pub const INPUTS: [&str; 4] = ["A in", "B in", "C in", "D in"];
pub const ACTIVATING_ABOVE: f32 = 0.0001;

ce_options! {
    /// `scale function by` and its like, as the `scale period by` list
    /// names them: nothing, four inputs, then four outputs.
    pub enum SourceOption {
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
pub enum Source {
    #[default]
    None,
    In(usize),
    Out(usize),
}

impl Source {
    pub fn read(block: TagStruct<'_>, field: &str) -> Self {
        Self::of(SourceOption::read(block, field).unwrap_or_default())
    }

    pub fn of(option: SourceOption) -> Self {
        match option.number() {
            0 => Self::None,
            number @ 1..=4 => Self::In(number - 1),
            number => Self::Out(number - 5),
        }
    }
}

ce_options! {
    /// A function's `bounds mode`.
    pub enum BoundsMode {
        Clip = "clip",
        ClipAndNormalize = "clip and normalize",
        ScaleToFit = "scale to fit",
    }
}

/// The values a function's sources read: the object's inputs, and its
/// outputs as worked out so far.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SourceValues {
    pub inputs: [f32; 4],
    pub outputs: [f32; 4],
}

impl SourceValues {
    /// What `source` reads, or none for no source.
    pub fn get(&self, source: Source) -> Option<f32> {
        match source {
            Source::None => None,
            Source::In(index) => Some(self.inputs[index]),
            Source::Out(index) => Some(self.outputs[index]),
        }
    }
}
pub const OUTPUTS: [&str; 4] = ["A out", "B out", "C out", "D out"];

/// An input's value on an object at rest, as the `*_export_function_values`
/// give it: vitality and `alive` full, damage and motion nothing; a device as
/// a scenario places one by default (`device_add_scenario_information`:
/// powered, at position 0); a weapon `ready` with its magazines full; `compass`
/// facing north. `random constant` is drawn once per object from the game's
/// seed, which a preview has none of, so a middle.
pub fn resting_input(name: &str, weapon: Option<TagStruct<'_>>) -> f32 {
    let magazine = |index: usize| {
        let magazines = weapon?.field("magazines")?.as_block()?;
        let rounds = magazines
            .element(index)?
            .read_int_any("rounds loaded maximum")?;
        Some(if rounds != 0 { 1.0 } else { 0.0 })
    };
    match name {
        "body vitality" | "shield vitality" | "alive" | "can blink" | "ready" | "power" => 1.0,
        "random constant" | "compass" => 0.5,
        "primary ammunition" => magazine(0).unwrap_or(0.0),
        "secondary ammunition" => magazine(1).unwrap_or(0.0),
        _ => 0.0,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CeFunction {
    pub invert: bool,
    /// Adds to its last value each tick, wrapping at 1.
    pub additive: bool,
    /// One over the period, which a 0 leaves at 1.
    pub rate: f32,
    pub scale_period_by: Source,
    pub function: PeriodicFunction,
    pub scale_function_by: Source,
    pub wobble_function: PeriodicFunction,
    pub wobble_rate: f32,
    pub wobble_magnitude: f32,
    pub square_threshold: f32,
    pub steps: i32,
    pub sawtooth: i32,
    pub add: Source,
    pub scale_result_by: Source,
    pub map_to: TransitionFunction,
    pub bounds_mode: BoundsMode,
    pub bounds: [f32; 2],
    pub scale_by: f32,
    pub usage: String,
    /// `always active`: it stays on at its lower bound.
    pub always_active: bool,
    /// `turn off with`: the function whose being off turns this one off.
    pub turn_off_with: Option<usize>,
}

pub fn inverse(value: f32) -> f32 {
    if value > 0.0 { 1.0 / value } else { 0.0 }
}

/// `object_compute_function_values`' clock for the object `owner` (0 the
/// opened one, 1 the weapon it holds): the game's time plus 57 ticks per
/// object index, so like objects run out of step. The game uses the object's
/// datum index; the owner stands in for it.
pub fn object_time(time: f32, owner: u8) -> f32 {
    time + 57.0 * f32::from(owner) / HALO1_TICK_RATE
}

impl CeFunction {
    pub fn read(block: TagStruct<'_>) -> Self {
        let source = |field: &str| Source::read(block, field);
        let bounds = match block.field("bounds").and_then(|field| field.value()) {
            Some(TagFieldData::FractionBounds(bounds)) => [bounds.lower, bounds.upper],
            _ => [0.0; 2],
        };
        let flagged = |option: &str| has_flag(block, "flags", option);
        let real = |field: &str| block.read_real(field).unwrap_or(0.0);
        Self {
            invert: flagged("invert"),
            additive: flagged("additive"),
            always_active: flagged("always active"),
            turn_off_with: usize::try_from(block.read_int_any("turn off with").unwrap_or(-1)).ok(),
            rate: Some(real("period"))
                .filter(|period| *period > 0.0)
                .map_or(1.0, |period| 1.0 / period),
            scale_period_by: source("scale period by"),
            function: PeriodicFunction::read(block, "function").unwrap_or_default(),
            scale_function_by: source("scale function by"),
            wobble_function: PeriodicFunction::read(block, "wobble function").unwrap_or_default(),
            // Tool's postprocess (`sub_4A09A0`) leaves it be, and the game
            // multiplies the time by it.
            wobble_rate: real("wobble period"),
            wobble_magnitude: real("wobble magnitude"),
            square_threshold: real("square wave threshold"),
            steps: block.read_int_any("step count").unwrap_or(0) as i32,
            sawtooth: block.read_int_any("sawtooth count").unwrap_or(0) as i32,
            add: source("add"),
            scale_result_by: source("scale result by"),
            map_to: TransitionFunction::read(block, "map to").unwrap_or_default(),
            bounds_mode: BoundsMode::read(block, "bounds mode").unwrap_or_default(),
            // Tool's postprocess: bounds that meet become nothing to one.
            bounds: if bounds[0] == bounds[1] {
                [0.0, 1.0]
            } else {
                bounds
            },
            scale_by: real("scale by"),
            usage: block.read_string("usage").unwrap_or_default(),
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn evaluate(&self, values: &SourceValues, time: f32) -> f32 {
        self.evaluate_active(values, time).0
    }

    /// `object_compute_function_values` for one function: its value, and
    /// whether it is on, which it stops being at its lower bound unless
    /// `always active`.
    pub fn evaluate_active(&self, values: &SourceValues, time: f32) -> (f32, bool) {
        let [lower, upper] = self.bounds;
        let mut rate = self.rate;
        if let Some(scale) = values.get(self.scale_period_by).filter(|scale| *scale > 0.0) {
            rate /= scale;
        }
        let mut value = periodic_evaluate(self.function, rate * time);
        if let Some(scale) = values.get(self.scale_function_by) {
            value *= scale;
        }
        if self.invert {
            value = 1.0 - value;
        }
        if self.wobble_magnitude != 0.0 {
            let wobble = periodic_evaluate(self.wobble_function, self.wobble_rate * time);
            value += (wobble - 0.5) * self.wobble_magnitude * 2.0;
        }
        if self.square_threshold != 0.0 {
            value = if value <= self.square_threshold {
                0.0
            } else {
                1.0
            };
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
        let mut active = true;
        if self.bounds_mode == BoundsMode::ScaleToFit {
            let value = (upper - lower) * value + lower;
            if value <= lower + ACTIVATING_ABOVE {
                active = self.always_active;
            }
            return (value, active);
        }
        if value <= lower + ACTIVATING_ABOVE {
            value = lower;
            active = self.always_active;
        }
        value = value.min(upper);
        if self.bounds_mode == BoundsMode::ClipAndNormalize {
            value = (value - lower) * inverse(upper - lower);
        }
        (value, active)
    }

    /// `evaluate`, and for an additive function what its ticks have added up
    /// to, taking the value as steady across them.
    pub fn output(&self, values: &SourceValues, time: f32) -> (f32, bool) {
        let (value, active) = self.evaluate_active(values, time);
        (
            if self.additive {
                (value * time * HALO1_TICK_RATE).rem_euclid(1.0)
            } else {
                value
            },
            active,
        )
    }

    /// The values it reads.
    pub fn sources(&self) -> [Source; 4] {
        [
            self.scale_period_by,
            self.scale_function_by,
            self.add,
            self.scale_result_by,
        ]
    }

    pub fn moves(&self) -> bool {
        self.additive || !self.function.is_constant() || self.wobble_magnitude != 0.0
    }
}

/// For tests: `function` with a `period` of 1, reading none of the
/// object's values and clipped to 0 to 1.
#[cfg(any(test, feature = "test-support"))]
pub fn ce_test_function(function: PeriodicFunction) -> CeFunction {
    CeFunction {
        invert: false,
        additive: false,
        rate: 1.0,
        scale_period_by: Source::None,
        function,
        scale_function_by: Source::None,
        wobble_function: PeriodicFunction::One,
        wobble_rate: 0.0,
        wobble_magnitude: 0.0,
        square_threshold: 0.0,
        steps: 0,
        sawtooth: 0,
        add: Source::None,
        scale_result_by: Source::None,
        map_to: TransitionFunction::Linear,
        bounds_mode: BoundsMode::Clip,
        bounds: [0.0, 1.0],
        scale_by: 0.0,
        usage: String::new(),
        always_active: false,
        turn_off_with: None,
    }
}

/// What an opened object's functions need.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CeObjectFunctions {
    pub inputs: [f32; 4],
    /// What each input reads, for those the object uses.
    pub input_names: [Option<String>; 4],
    pub functions: Vec<CeFunction>,
}

impl CeObjectFunctions {
    /// The object's `A out` to `D out`, its inputs at `inputs`.
    pub fn outputs(&self, inputs: &[f32; 4], time: f32) -> [f32; 4] {
        self.outputs_active(inputs, time).0
    }

    /// The outputs, and which are on: the bit `object_get_function_value`
    /// answers with. One a `turn off with` names that is off turns it off;
    /// a later one is read as it stood the tick before, which a still preview
    /// gets by working them out twice. A function the object lacks is off.
    pub fn outputs_active(&self, inputs: &[f32; 4], time: f32) -> ([f32; 4], [bool; 4]) {
        let mut values = SourceValues {
            inputs: *inputs,
            outputs: [0.0; 4],
        };
        let mut active = [false; 4];
        for _ in 0..2 {
            for (index, function) in self.functions.iter().take(4).enumerate() {
                let (value, mut on) = function.output(&values, time);
                if let Some(other) = function.turn_off_with
                    && !active.get(other).copied().unwrap_or(false)
                {
                    on = false;
                }
                values.outputs[index] = value;
                active[index] = on;
            }
        }
        (values.outputs, active)
    }

    pub fn move_at_rest(&self) -> bool {
        self.functions.iter().take(4).any(CeFunction::moves)
    }

    /// Which inputs can change the outputs marked in `read`, following one
    /// function's reads of another's output.
    pub fn inputs_reaching(&self, mut read: [bool; 4]) -> [bool; 4] {
        let mut inputs = [false; 4];
        loop {
            let before = read;
            for (index, function) in self.functions.iter().take(4).enumerate() {
                if !read[index] {
                    continue;
                }
                // The gate changes activity even when the output's magnitude
                // is unchanged (e.g. a powered vehicle at zero speed).
                if let Some(gate) = function.turn_off_with.and_then(|i| read.get_mut(i)) {
                    *gate = true;
                }
                for source in function.sources() {
                    match source {
                        Source::In(input) => inputs[input] = true,
                        Source::Out(output) => read[output] = true,
                        Source::None => {}
                    }
                }
            }
            if read == before {
                return inputs;
            }
        }
    }

    /// The inputs to draw with: what the panel set, or rest.
    pub fn inputs_for(&self, set: &CeFunctionInputs, key: CeObjectKey) -> [f32; 4] {
        set.get(&key).copied().unwrap_or(self.inputs)
    }

    /// Which output a function whose `usage` is `name` makes.
    #[cfg(any(test, feature = "test-support"))]
    pub fn output_named(&self, name: &str) -> Option<usize> {
        self.functions
            .iter()
            .take(OUTPUTS.len())
            .position(|function| function.usage == name)
    }

    /// `inputs`, each raised to what `fired` gives its name: what the
    /// panel's shots export, over what is set by hand or at rest.
    pub fn with_fired(
        &self,
        mut inputs: [f32; 4],
        fired: impl Fn(&str) -> Option<f32>,
    ) -> [f32; 4] {
        for (value, name) in inputs.iter_mut().zip(&self.input_names) {
            if let Some(shot) = name.as_deref().and_then(&fired) {
                *value = value.max(shot);
            }
        }
        inputs
    }
}

/// A Halo CE feature that reads object outputs (`A out`..`D out`), so its
/// object's panel knows which inputs do something.
pub trait ReadsOutputs {
    /// Whose outputs: 0 the opened object, 1 the weapon it holds.
    fn object(&self) -> u8;
    /// The output slots it reads, 0 to 3.
    fn outputs_read(&self) -> Vec<usize>;
}

/// Sets `read[slot]` for each output `items` of `object` read.
pub fn mark_outputs_read<T: ReadsOutputs>(
    items: &[T],
    object: u8,
    read: &mut [bool; 4],
) {
    for item in items.iter().filter(|item| item.object() == object) {
        for slot in item.outputs_read() {
            if let Some(read) = read.get_mut(slot) {
                *read = true;
            }
        }
    }
}

/// A model, and which of its objects.
pub type CeObjectKey = (u64, u8);
/// Inputs set by hand, each for the object it was set on.
pub type CeFunctionInputs = std::collections::HashMap<CeObjectKey, [f32; 4]>;

/// Plays of the event effects, by model and index among its effects.
pub type CeEventCounts = std::collections::HashMap<(u64, usize), u32>;

/// What a held trigger gives `weapon_effect_new` for its firing effect: its
/// rate, which climbs to 1 while held, and its error, none on a cool weapon.
/// Reloading, readying, damage and the rest give 0 and 0.
pub const CE_EVENT_SCALES: [f32; 2] = [1.0, 0.0];

/// An object's chain of parent structs, ending at `object`.
pub fn struct_chain(object: &TagFile) -> Option<Vec<TagStruct<'_>>> {
    let mut chain = vec![object.root()];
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
    let (group, path) = struct_chain(object)?
        .last()?
        .read_tag_ref_with_group("modifier shader")?;
    (!path.is_empty()).then_some((group, path))
}

/// The bitmap image the object makes every shader draw, 0 for each its own.
pub fn read_ce_forced_permutation(object: &TagFile) -> usize {
    struct_chain(object)
        .and_then(|chain| {
            chain
                .last()?
                .read_int_any("forced shader permutation index")
        })
        .unwrap_or(0)
        .max(0) as usize
}

/// An object's functions, reading its chain of parent structs from the object
/// up: a type's inputs replace those of the groups beneath it.
pub fn read_ce_object_functions(object: &TagFile) -> Option<CeObjectFunctions> {
    let chain = struct_chain(object)?;
    let mut inputs = [0.0; 4];
    let mut input_names: [Option<String>; 4] = Default::default();
    let weapon = chain
        .iter()
        .copied()
        .find(|level| level.field("magazines").is_some());
    for level in chain.iter().rev() {
        for (index, name) in INPUTS.into_iter().enumerate() {
            let Some(option) = level.read_enum_name(name).filter(|option| option != "none") else {
                continue;
            };
            inputs[index] = resting_input(&option, weapon);
            input_names[index] = Some(option);
        }
    }
    let block = chain.last()?.field("functions")?.as_block()?;
    let functions = block.iter().map(CeFunction::read);
    Some(CeObjectFunctions {
        inputs,
        input_names,
        functions: functions.collect(),
    })
}

/// The change colour `object_placement_data_new` (tag_test `sub_805740`)
/// gives a placement: white (`0xA4781C`), unless its caller sets one.
pub const PLACEMENT_CHANGE_COLOR: [f32; 3] = [1.0; 3];

/// `object_choose_random_change_colors` for an object at the world's origin,
/// where its hash of the position leaves only the channel. White with no
/// permutation, as an unplaced object has.
pub fn ce_change_color(
    permutations: &[ChangePermutation],
    channel: usize,
) -> [f32; 3] {
    let pick = (channel as f32 * 431.12894).rem_euclid(1.0);
    let u = (channel as f32 * 0.71211).rem_euclid(1.0);
    // Tool bakes the weights to a running share of the whole, shared out
    // evenly where a block has none.
    let unweighted = permutations.iter().all(|entry| entry.weight <= 0.0);
    let weight = |entry: &ChangePermutation| if unweighted { 1.0 } else { entry.weight };
    let total: f32 = permutations.iter().map(weight).sum();
    let mut running = 0.0;
    for entry in permutations {
        running += weight(entry) / total;
        if pick <= running {
            // `sub_800830` (tag_test `0x8009CA`, from `object_new_with_
            // datum_role_control`) interpolates into the object's change
            // colour, which the placement's has just filled: white
            // (`object_placement_data_new` `sub_805740`), as an unplaced
            // object's. A hue of exactly 1 writes nothing and leaves it
            // (`ida_q2_ce_hsv.md`).
            let hsv = RgbInterpolation { hsv: true, long_way: false };
            let mut color = PLACEMENT_CHANGE_COLOR;
            rgb_colors_interpolate_halo1(hsv, entry.lower, entry.upper, u, &mut color);
            return color.map(|value| value.clamp(0.0, 1.0));
        }
    }
    [1.0; 3]
}

pub fn ce_change_colors(colors: &ChangeColors) -> [[f32; 3]; 4] {
    std::array::from_fn(|channel| ce_change_color(&colors[channel], channel))
}

/// A level object's functions at rest (`object_compute_function_values`,
/// over [`CeObjectFunctions`]): its inputs as the type's
/// `*_export_function_values` leave them (a device's power and position as
/// the scenario places it), and its clock offset (57 ticks per object, as
/// the game offsets each datum).
#[derive(Debug, Clone)]
pub struct CeObjectFunctionState {
    pub functions: CeObjectFunctions,
    pub inputs: [f32; 4],
    pub clock_offset: f32,
}

impl CeObjectFunctionState {
    /// `A out`…`D out` at scene time `time`.
    pub fn outputs(&self, time: f32) -> [f32; 4] {
        self.outputs_active(time).0
    }

    /// The outputs and the activity bits checked by sound attachments.
    pub fn outputs_active(&self, time: f32) -> ([f32; 4], [bool; 4]) {
        self.functions.outputs_active(&self.inputs, time + self.clock_offset)
    }
}
