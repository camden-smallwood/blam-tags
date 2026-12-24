//! `object_get_function_value` from Halo 2 on, for one moment.
//!
//! The order, one for every game and every use of a name (Halo 2 `0x9CCDB0`
//! and `0x9CC790`, Reach `0x141080AB0`, Halo 4 `0x14120ED30`):
//!
//! 1. a script's value;
//! 2. `""` and `one`: 1 and on; `zero`: 0 and off;
//! 3. what the object's type exports: the object's own first, then down the
//!    type's parts; the first that knows the name wins, before any function;
//! 4. the tag's functions of that name: in Halo 2 all run and the **last**
//!    stands, in the later games the first answers. Halo 4 asks its switches
//!    only when no function has the name, and every switch of the name runs, so
//!    the last stands (the 360's 0x82a92870);
//! 5. the parent, for a model variant's child alone;
//! 6. an unknown name is 0 and off. So are `scenario_interpolator1` to `32`,
//!    which only a script drives.

use blam_tags::game::GameId;
use blam_tags::tag_function::FunctionType;

use crate::objects::object_functions::names::{FunctionName, FunctionValue};
use crate::objects::object_functions::read::{FunctionInputs, FunctionSwitch, NamedObjectFunctions, ObjectFunction};

/// How far a function can read through others before it has to be a loop.
const DEEPEST_CHAIN: usize = 8;

/// What an object's functions are worked out from at one moment.
#[derive(Clone, Copy)]
pub(super) struct Moment<'a> {
    pub inputs: &'a FunctionInputs,
    /// What the object's gear or its equipment counts, or the holder of a
    /// weapon answers, in place of the inputs.
    pub counted: &'a dyn Fn(FunctionName) -> Option<FunctionValue>,
    /// Functions that run after their target at a constant speed, with where
    /// they are.
    pub traveling: &'a [(FunctionName, f32)],
    /// Seconds the periodic functions have run.
    pub time: f64,
    /// Seconds more for one with `random time offset`.
    pub offset: f32,
    /// Who answers a name nothing on this object does. A function's import,
    /// range, `scale by` and `turn off with` go through the same get, so those
    /// ask on, too (Halo 3 Sapien `0x14094B980`, ODST `0x1409E6DD0`, Reach
    /// `0x14107FAD0`, Halo 4 `0x14120DE40`, H2A `0x1411CA350`; of Halo 2's,
    /// tag_test `0x86ECD0`, its `scale by` alone).
    pub parent: Option<&'a dyn Fn(FunctionName) -> FunctionValue>,
}

impl NamedObjectFunctions {
    /// Halo 2 takes the last function of a name and reads an import and a
    /// `turn off with` from the exports alone (`0x9CC790`).
    fn is_halo2(&self) -> bool {
        self.exports.as_ref().is_some_and(|exports| exports.game == GameId::Halo2)
    }

    /// Whether the object's type exports `name`, so its exporter answers
    /// before any function of the same name.
    pub(super) fn type_exports(&self, name: FunctionName) -> bool {
        self.exports.as_ref().is_some_and(|exports| exports.claims(name))
    }

    /// Whether the object itself knows `name`; a model variant's child asks
    /// its parent for any other.
    pub(super) fn answers(&self, name: FunctionName) -> bool {
        name.constant().is_some() || self.names.made.contains(&name) || self.type_exports(name)
    }

    /// What the type exports for `name`, else what somebody set for it: a
    /// name that another type or definition would export is dropped, as the
    /// game leaves it unanswered.
    fn exported(&self, name: FunctionName, moment: &Moment<'_>) -> FunctionValue {
        if let Some(counted) = (moment.counted)(name) {
            return counted;
        }
        let exported = || match &self.exports {
            Some(exports) => {
                let set = || moment.inputs.get(name).filter(|_| !exports.forbids(name));
                exports.value(name, moment.inputs).or_else(set)
            }
            None => moment.inputs.get(name),
        };
        let value = exported().unwrap_or(0.0);
        FunctionValue { value, on: value > 0.0 || (name == FunctionName::ENGINE_POWER && moment.inputs.engine_on) }
    }

    pub(super) fn value(&self, name: FunctionName, moment: &Moment<'_>) -> FunctionValue {
        self.value_through(name, moment, 0)
    }

    fn value_through(&self, name: FunctionName, moment: &Moment<'_>, depth: usize) -> FunctionValue {
        #[cfg(any(test, feature = "test-support"))]
        crate::game::game_counters::bump(&crate::game::game_counters::FUNCTION_VALUE_EVALS);
        let made = self.names.made.contains(&name);
        if let Some(value) = moment.inputs.get(name).filter(|_| made) {
            return FunctionValue { value, on: true };
        }
        if let Some(constant) = name.constant() {
            return constant;
        }
        if depth > DEEPEST_CHAIN {
            return FunctionValue::OFF;
        }
        if !made {
            return match moment.parent {
                Some(parent) if !self.type_exports(name) => parent(name),
                _ => self.exported(name, moment),
            };
        }
        if let Some((_, value)) = moment.traveling.iter().find(|(held, _)| *held == name) {
            return FunctionValue::exported(*value);
        }
        match self.function_named(name) {
            Some(function) => function.evaluate(self, moment, depth),
            None => self.switch_named(name).map_or(FunctionValue::OFF, |switch| switch.evaluate(self, moment, depth)),
        }
    }

    /// The function that answers `name`.
    pub(super) fn function_named(&self, name: FunctionName) -> Option<&ObjectFunction> {
        let named = |function: &&ObjectFunction| function.export == name;
        if self.is_halo2() { self.functions.iter().rev().find(named) } else { self.functions.iter().find(named) }
    }

    fn switch_named(&self, name: FunctionName) -> Option<&FunctionSwitch> {
        self.switches.iter().rev().find(|switch| switch.export == name)
    }

    /// Every name a function or switch here exports.
    fn exports_named(&self) -> impl Iterator<Item = FunctionName> {
        let functions = self.functions.iter().map(|function| function.export);
        functions.chain(self.switches.iter().map(|switch| switch.export))
    }

    /// What `name` is made from here: a function's import, scale, `turn off
    /// with` and range, or a switch's switch function and cases.
    fn sources_of(&self, name: FunctionName) -> impl Iterator<Item = FunctionName> {
        let functions = self
            .functions
            .iter()
            .filter(move |function| function.export == name)
            .flat_map(|function| [function.import, function.scale_by, function.turn_off_with, function.range]);
        let switches = self
            .switches
            .iter()
            .filter(move |switch| switch.export == name)
            .flat_map(|switch| std::iter::once(switch.switch).chain(switch.cases.iter().map(|(_, function)| *function)));
        functions.chain(switches).filter(|source| !source.is_none())
    }

    /// Every name a function or switch here makes, each once, but those the
    /// type exports.
    pub(super) fn find_made(&self) -> Vec<FunctionName> {
        let mut made = Vec::new();
        for export in self.exports_named() {
            if export.constant().is_none() && !made.contains(&export) && !self.type_exports(export) {
                made.push(export);
            }
        }
        made
    }

    /// What the functions read that none of `made` is.
    pub(super) fn find_imports(&self, made: &[FunctionName]) -> Vec<FunctionName> {
        let mut imports = Vec::new();
        for source in self.exports_named().flat_map(|export| self.sources_of(export)) {
            if !made.contains(&source) && !imports.contains(&source) {
                imports.push(source);
            }
        }
        imports
    }

    /// Whether `name` moves with time while `inputs` stay. `outside` says
    /// whether something past the clock moves a name: what the object counts,
    /// or a parent it asks.
    pub(super) fn moves(&self, name: FunctionName, inputs: &FunctionInputs, outside: &dyn Fn(FunctionName) -> bool) -> bool {
        self.moves_through(name, inputs, outside, 0)
    }

    fn moves_through(&self, name: FunctionName, inputs: &FunctionInputs, outside: &dyn Fn(FunctionName) -> bool, depth: usize) -> bool {
        if name.constant().is_some() || depth > DEEPEST_CHAIN {
            return false;
        }
        let made = self.names.made.contains(&name);
        // A script's value holds.
        if made && inputs.get(name).is_some() {
            return false;
        }
        if outside(name) {
            return true;
        }
        if !made {
            return false;
        }
        let through = |source: FunctionName| self.moves_through(source, inputs, outside, depth + 1);
        if let Some(function) = self.function_named(name) {
            let import_moves = if self.is_halo2() { outside(function.import) } else { through(function.import) };
            // Times an input that stays at 0 it stays at 0.
            let runs = function.is_periodic() && (import_moves || self.import_at_rest(function, inputs) != 0.0);
            return import_moves || runs || [function.scale_by, function.turn_off_with, function.range].into_iter().any(through);
        }
        self.switch_named(name)
            .is_some_and(|switch| through(switch.switch) || switch.cases.iter().any(|(_, function)| through(*function)))
    }

    /// What `function` reads as its import while nothing runs.
    fn import_at_rest(&self, function: &ObjectFunction, inputs: &FunctionInputs) -> f32 {
        let moment = Moment { inputs, counted: &|_| None, traveling: &[], time: 0.0, offset: 0.0, parent: None };
        function.input(self, &moment, 0).value
    }

    /// Whether `name` can turn on or off while `inputs` stay. A periodic
    /// function without a `min value` runs up and down, but is on or off with
    /// what it reads.
    pub(super) fn switches(&self, name: FunctionName, inputs: &FunctionInputs, outside: &dyn Fn(FunctionName) -> bool) -> bool {
        self.switches_through(name, inputs, outside, 0)
    }

    fn switches_through(&self, name: FunctionName, inputs: &FunctionInputs, outside: &dyn Fn(FunctionName) -> bool, depth: usize) -> bool {
        if depth > DEEPEST_CHAIN || !self.moves(name, inputs, outside) {
            return false;
        }
        let function = self.function_named(name).filter(|_| self.names.made.contains(&name));
        let Some(function) = function.filter(|function| function.is_periodic() && function.min_value <= 0.0 && !outside(name)) else {
            return true;
        };
        let import = if self.is_halo2() { outside(function.import) } else { self.switches_through(function.import, inputs, outside, depth + 1) };
        let gated = if function.flags.turn_off_with_uses_magnitude {
            self.moves(function.turn_off_with, inputs, outside)
        } else {
            self.switches_through(function.turn_off_with, inputs, outside, depth + 1)
        };
        import || gated || self.switches_through(function.scale_by, inputs, outside, depth + 1)
    }
}

impl ObjectFunction {
    pub(super) fn is_periodic(&self) -> bool {
        self.function.function_type() == FunctionType::Periodic
    }

    /// What it reads as its import. Halo 2 reads what the type exports; the
    /// Halo 3 family asks for the name in full (`objects/objects.cpp:8693`), so
    /// an empty import reads 1 and another function's export feeds it.
    fn input(&self, owner: &NamedObjectFunctions, moment: &Moment<'_>, depth: usize) -> FunctionValue {
        if owner.is_halo2() {
            self.import.constant().filter(|_| !self.import.is_none()).unwrap_or_else(|| owner.exported(self.import, moment))
        } else {
            owner.value_through(self.import, moment, depth + 1)
        }
    }

    /// Halo 2 `0x9CC790`, and the later games' (`sub_180346118`, Reach's
    /// 0x82b4b908 of the 360).
    fn evaluate(&self, owner: &NamedObjectFunctions, moment: &Moment<'_>, depth: usize) -> FunctionValue {
        // A script's value for the import is the function's, unmapped.
        if let Some(value) = moment.inputs.get(self.import).filter(|_| owner.names.made.contains(&self.import)) {
            return FunctionValue { value, on: true };
        }
        let read = |name: FunctionName| owner.value_through(name, moment, depth + 1);
        let FunctionValue { value: input, on: mut active } = self.input(owner, moment, depth);
        // No name reads full, which is what an object with no such field gets.
        let range = read(self.range).value;
        let mapping_passes = self.flags.mapping_does_not_control_active;
        let mut value;
        if self.is_periodic() {
            // The offset is added to the seconds, not to the share of the
            // period. The curves take an `f32`, as the games' do.
            let offset = if self.flags.random_time_offset { f64::from(moment.offset) } else { 0.0 };
            value = self.function.evaluate((moment.time + offset) as f32, range) * input;
        } else if !active && mapping_passes {
            value = input;
        } else {
            value = self.function.evaluate(if self.flags.invert { 1.0 - input } else { input }, range);
            if !mapping_passes {
                active = value > 0.0;
            }
        }
        if !self.scale_by.is_none() {
            let scale = read(self.scale_by);
            value *= scale.value;
            active = active && scale.on;
        }
        if active && self.min_value > 0.0 {
            active = value > self.min_value;
        }
        if self.flags.always_active {
            active = true;
        }
        if active && !self.turn_off_with.is_none() {
            active = if owner.is_halo2() {
                owner.exported(self.turn_off_with, moment).on
            } else {
                let other = read(self.turn_off_with);
                other.on && (!self.flags.turn_off_with_uses_magnitude || other.value != 0.0)
            };
        }
        if active || self.flags.always_exports_value {
            FunctionValue { value: value.clamp(0.0, 1.0), on: active }
        } else {
            FunctionValue::OFF
        }
    }
}

impl FunctionSwitch {
    /// The first case whose bounds hold the switch's value answers; with none,
    /// the export is 0 and off.
    fn evaluate(&self, owner: &NamedObjectFunctions, moment: &Moment<'_>, depth: usize) -> FunctionValue {
        let switch = owner.value_through(self.switch, moment, depth + 1).value;
        let picked = self.cases.iter().find(|([lower, upper], _)| *lower <= switch && switch <= *upper);
        picked.map_or(FunctionValue::OFF, |(_, function)| owner.value_through(*function, moment, depth + 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::object_functions::halo3::{test_exports, test_function};
    use crate::objects::object_placement::ObjectType;

    fn functions(game: GameId, functions: Vec<ObjectFunction>, switches: Vec<FunctionSwitch>) -> NamedObjectFunctions {
        NamedObjectFunctions::new(functions, switches, Some(test_exports(game, ObjectType::Scenery, 0)))
    }

    fn read(functions: &NamedObjectFunctions, name: &str, inputs: &FunctionInputs, parent: Option<&dyn Fn(FunctionName) -> FunctionValue>) -> FunctionValue {
        let moment = Moment { inputs, counted: &|_| None, traveling: &[], time: 2.0, offset: 0.0, parent };
        functions.value(FunctionName::of(name), &moment)
    }

    /// A name nothing answers is off at 0, so what it starts stays shut (the
    /// lifts of guardian name `phantom_power`, with no one in them); a
    /// function's own export keeps its own bit.
    #[test]
    fn a_name_at_zero_is_off() {
        let functions = functions(GameId::Halo3, vec![test_function("one", "glow", 0.5)], Vec::new());
        let read = |name: &str| read(&functions, name, &FunctionInputs::default(), None);
        assert_eq!([read("phantom_power"), read("one"), read("zero")], [FunctionValue::OFF, FunctionValue::ON, FunctionValue::OFF]);
        assert_eq!((read("glow").value, read("glow").on), (0.5, true));
        assert_eq!(read(""), FunctionValue::ON, "an effect that names no scale");
    }

    /// In Halo 2 the last function of a name stands, later the first.
    #[test]
    fn of_one_name_halo_2_takes_the_last() {
        let twice = || vec![test_function("one", "glow", 0.25), test_function("one", "glow", 0.75)];
        for (game, value) in [(GameId::Halo2, 0.75), (GameId::Halo3, 0.25), (GameId::Halo4, 0.25)] {
            let functions = functions(game, twice(), Vec::new());
            assert_eq!(read(&functions, "glow", &FunctionInputs::default(), None).value, value, "{game:?}");
        }
    }

    /// The type's exporter answers before a function of the same name, and
    /// what the panel sets for a function's own name stands in for it.
    #[test]
    fn the_type_comes_first_and_a_script_before_the_function() {
        let functions = functions(GameId::Halo3, vec![test_function("one", "alive", 0.25), test_function("one", "glow", 0.25)], Vec::new());
        let mut inputs = FunctionInputs::default();
        assert_eq!(read(&functions, "alive", &inputs, None).value, 1.0);
        assert_eq!(functions.names.made, [FunctionName::of("glow")]);
        inputs.set(FunctionName::of("glow"), Some(0.0));
        assert_eq!(read(&functions, "glow", &inputs, None), FunctionValue { value: 0.0, on: true });
        // Another type's export: scenery has no driver.
        inputs.set(FunctionName::of("can_blink"), Some(1.0));
        assert_eq!(read(&functions, "can_blink", &inputs, None), FunctionValue::OFF);
    }

    /// A switch is asked only for a name no function has; the last of a name
    /// stands, and the first case that holds the value answers.
    #[test]
    fn a_switch_answers_what_no_function_does() {
        let switch = |export: &str, cases: &[([f32; 2], &str)]| FunctionSwitch {
            switch: FunctionName::of("dial"),
            export: FunctionName::of(export),
            cases: cases.iter().map(|(bounds, function)| (*bounds, FunctionName::of(function))).collect(),
        };
        let made = vec![test_function("one", "low", 0.25), test_function("one", "high", 0.75), test_function("one", "glow", 0.5)];
        let cases = [([0.0, 0.5], "low"), ([0.5, 1.0], "high")];
        let switches = vec![switch("picked", &[([0.0, 1.0], "zero")]), switch("picked", &cases), switch("glow", &cases)];
        let functions = functions(GameId::Halo4, made, switches);
        let at = |dial: f32, name: &str| {
            let mut inputs = FunctionInputs::default();
            inputs.set(FunctionName::of("dial"), Some(dial));
            read(&functions, name, &inputs, None)
        };
        assert_eq!([0.2, 0.5, 0.6].map(|dial| at(dial, "picked").value), [0.25, 0.25, 0.75]);
        assert_eq!(at(1.5, "picked"), FunctionValue::OFF, "no case holds it");
        assert_eq!(at(0.9, "glow").value, 0.5, "the function's");
        assert_eq!(functions.names.made.len(), 4);
    }

    /// A child's own function reads its import, range, `scale by` and `turn
    /// off with` through the same get, so each asks the parent for a name the
    /// child does not answer. Halo 2 reads its import and `turn off with` from
    /// the type's exports, which never ask one.
    #[test]
    fn what_a_childs_function_reads_asks_its_parent_too() {
        let parent = |name: FunctionName| if name == FunctionName::of("engine") { FunctionValue::exported(0.5) } else { FunctionValue::OFF };
        for (game, imported) in [(GameId::Halo3, true), (GameId::Halo2, false)] {
            let mut made = vec![test_function("engine", "imported", 1.0), test_function("one", "scaled", 1.0), test_function("one", "gated", 1.0)];
            // On as its import is, whatever its curve gives.
            made[0].flags.mapping_does_not_control_active = true;
            made[1].scale_by = FunctionName::of("engine");
            made[2].turn_off_with = FunctionName::of("engine");
            let functions = functions(game, made, Vec::new());
            let value = |name: &str, parent| read(&functions, name, &FunctionInputs::default(), parent);
            assert_eq!(value("imported", Some(&parent)).on, imported, "{game:?}");
            assert_eq!(value("scaled", Some(&parent)), FunctionValue { value: 0.5, on: true }, "{game:?}");
            assert_eq!(value("gated", Some(&parent)).on, imported, "{game:?}");
            for name in ["imported", "scaled", "gated"] {
                assert!(!value(name, None).on, "{game:?}: {name} with no parent");
            }
        }
    }

    #[test]
    fn functions_that_read_each_other_end() {
        let functions = functions(GameId::Halo3, vec![test_function("second", "first", 1.0), test_function("first", "second", 1.0)], Vec::new());
        assert!(read(&functions, "first", &FunctionInputs::default(), None).value.is_finite());
        assert!(!functions.moves(FunctionName::of("first"), &FunctionInputs::default(), &|_| false));
        assert!(functions.find_imports(&functions.names.made).is_empty());
    }

    /// A curve parsed from `function`, as a tag stores it.
    fn curve(function: &blam_tags::tag_function::H2Function) -> std::sync::Arc<blam_tags::TagFunction> {
        let bytes = function.to_bytes();
        std::sync::Arc::new(blam_tags::TagFunction::parse_encoded(blam_tags::tag_function::FunctionEncoding::H2, &bytes).expect("a curve"))
    }

    /// `export` as its import, clamped to 0 to 1.
    fn through(import: &str, export: &str) -> ObjectFunction {
        let mut identity = blam_tags::tag_function::H2Function::new(FunctionType::Identity);
        identity.set_clamp_range(0.0, 1.0).expect("a range");
        ObjectFunction { function: curve(&identity), ..test_function(import, export, 0.0) }
    }

    fn set(pairs: &[(&str, f32)]) -> FunctionInputs {
        let mut inputs = FunctionInputs::default();
        for (name, value) in pairs {
            inputs.set(FunctionName::of(name), Some(*value));
        }
        inputs
    }

    /// The value a function makes follows what it imports through its curve.
    #[test]
    fn an_output_follows_what_it_imports() {
        for game in [GameId::Halo2, GameId::Halo3, GameId::HaloReach, GameId::Halo4] {
            let functions = functions(game, vec![through("dial", "glow")], Vec::new());
            let at = |dial: f32| read(&functions, "glow", &set(&[("dial", dial)]), None);
            assert_eq!(at(0.5), FunctionValue { value: 0.5, on: true }, "{game:?}");
            assert_eq!(at(0.0), FunctionValue::OFF, "{game:?}");
        }
    }

    /// `invert` reads the import as one less it before the curve.
    #[test]
    fn invert_and_scale_by_shape_the_value() {
        let mut inverted = through("dial", "glow");
        inverted.flags.invert = true;
        let functions = functions(GameId::Halo3, vec![inverted], Vec::new());
        assert_eq!(read(&functions, "glow", &set(&[("dial", 0.25)]), None).value, 0.75);
    }

    /// A script's value for an import that a function here makes is the
    /// reading function's value, unmapped: the curve's constant is passed by.
    #[test]
    fn a_script_sets_what_a_function_makes_and_what_it_reads() {
        let made = vec![test_function("one", "source", 0.25), test_function("source", "effects", 0.6)];
        let functions = functions(GameId::Halo3, made, Vec::new());
        assert_eq!(read(&functions, "effects", &FunctionInputs::default(), None).value, 0.6, "control: the curve's own");
        assert_eq!(read(&functions, "effects", &set(&[("source", 0.75)]), None), FunctionValue { value: 0.75, on: true });
    }

    /// A switch reads its switch function and the functions of its cases, and
    /// makes its export: the panel offers what it reads, not what it makes.
    #[test]
    fn a_switch_reads_its_switch_function_and_makes_its_export() {
        use crate::objects::object_functions::read::ObjectFunctions;
        let switch = FunctionSwitch { switch: FunctionName::of("pick"), export: FunctionName::of("color"), cases: vec![([0.0, 1.0], FunctionName::of("red_out"))] };
        let functions = ObjectFunctions::Named(functions(GameId::Halo4, vec![through("red", "red_out")], vec![switch]));
        let imports = functions.imports();
        assert!(imports.contains(&FunctionName::of("pick")) && imports.contains(&FunctionName::of("red")), "{imports:?}");
        assert!(!imports.contains(&FunctionName::of("red_out")), "a case is made here");
        assert!(functions.makes(FunctionName::of("color")));
    }

    /// The Halo 3 family looks a `turn off with` up in full, so a function
    /// made here gates it; `turn off with uses magnitude` turns it off as well
    /// while that reads 0, though on.
    #[test]
    fn halo_3_and_reach_look_turn_off_with_up_in_full_and_can_ask_its_magnitude() {
        for game in [GameId::Halo3, GameId::HaloReach] {
            let tied = ObjectFunction { turn_off_with: FunctionName::of("gate"), ..through("dial", "glow") };
            let mut held = test_function("one", "gate", 0.0);
            held.flags.always_active = true;
            let mut magnitude = tied.clone();
            magnitude.flags.turn_off_with_uses_magnitude = true;
            let inputs = set(&[("dial", 1.0)]);
            let on = functions(game, vec![tied, held.clone()], Vec::new());
            assert_eq!(read(&on, "glow", &inputs, None), FunctionValue { value: 1.0, on: true }, "{game:?}: on is enough");
            let off = functions(game, vec![magnitude, held], Vec::new());
            assert_eq!(read(&off, "glow", &inputs, None), FunctionValue::OFF, "{game:?}: 0 turns it off");
        }
    }

    /// The value of a function's `range` name reaches its curve's range, and
    /// the panel is offered the name as an input.
    #[test]
    fn a_range_name_feeds_the_curves_range() {
        use crate::objects::object_functions::read::ObjectFunctions;
        // A curve whose output is its range: a Halo 2 constant reads its range
        // only when ranged.
        let mut ranged = blam_tags::tag_function::H2Function::new(FunctionType::Constant);
        ranged.set_ranged(true);
        ranged.set_clamp_range(0.0, 1.0).expect("a range");
        let ranged = curve(&ranged);
        let [low, high] = [0.0, 1.0].map(|range| ranged.evaluate(0.5, range).clamp(0.0, 1.0));
        assert_ne!(low, high, "the fixture's range must matter");
        let function = ObjectFunction { range: FunctionName::of("ranger"), function: ranged, ..through("dial", "glow") };
        let functions = functions(GameId::Halo3, vec![function], Vec::new());
        let at = |range: f32| read(&functions, "glow", &set(&[("dial", 0.5), ("ranger", range)]), None).value;
        assert_eq!([at(0.0), at(1.0)], [low, high]);
        assert!(ObjectFunctions::Named(functions).imports().contains(&FunctionName::of("ranger")), "the panel sets it");
    }

    /// In the Halo 3 family a function asks for its import in full: an empty
    /// import reads 1, and one function's export feeds another's import. A
    /// constant mapping turns a function on whatever its import; an identity
    /// of an unpowered seat reads 0 and off.
    #[test]
    fn a_halo_3_function_of_a_constant_reads_the_constant_at_rest() {
        let made = vec![
            test_function("", "glow", 0.4),
            through("glow", "fed"),
            through("", "whole"),
            through("driver_seat_power", "engine"),
            test_function("driver_seat_power", "gated", 0.4),
        ];
        let functions = NamedObjectFunctions::new(made, Vec::new(), Some(test_exports(GameId::Halo3, ObjectType::Vehicle, 1)));
        let read = |name: &str| read(&functions, name, &FunctionInputs::default(), None);
        let close = |found: FunctionValue, want: f32| found.on && (found.value - want).abs() < 1e-6;
        assert!(close(read("glow"), 0.4), "{:?}", read("glow"));
        assert!(close(read("fed"), 0.4), "an export feeds an import");
        assert_eq!(read("whole"), FunctionValue { value: 1.0, on: true }, "an empty import reads 1");
        assert_eq!(read("engine"), FunctionValue::OFF);
        assert!(close(read("gated"), 0.4), "a constant mapping turns it on");
    }
}
