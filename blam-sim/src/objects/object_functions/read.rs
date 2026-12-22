//! Reading an object's functions: their flags, clocks, switches and inputs.

use crate::tag_files::tag_fields::{elements, has_flag, object_block};
use crate::math::function_definitions::tag_function_at;
use crate::math::random_math::{high16_over_65535, lcg_step};
use blam_tags::{TagFile, TagFunction, TagStruct};
use std::collections::HashMap;
use std::sync::Arc;
use crate::units::vehicle_type_human_jeep::JeepExports;

/// What the panel has set, by object geometry and then input name: a lookup
/// by name borrows it rather than building a key, which every slider, every
/// frame, would otherwise do. Beside it, each geometry's live jeep sample.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FunctionInputs(HashMap<u64, HashMap<String, f32>>, HashMap<u64, JeepExports>);

impl FunctionInputs {
    pub fn new() -> Self {
        Self::default()
    }

    /// What is set of `name` for the object of `geometry_id`.
    pub fn get(&self, geometry_id: u64, name: &str) -> Option<f32> {
        self.manual(geometry_id, name).or_else(|| self.jeep(geometry_id)?.value(name))
    }

    pub(super) fn manual(&self, geometry_id: u64, name: &str) -> Option<f32> {
        self.0.get(&geometry_id)?.get(name).copied()
    }

    /// Live root exports sit underneath the panel's manual overrides, one
    /// sample per geometry: while a reload settles, the page before it still
    /// draws from its own. [`Self::carry`] leaves them, since the new load's
    /// engine has to be sampled again.
    pub fn set_jeep(&mut self, geometry_id: u64, sample: Option<JeepExports>) {
        match sample {
            Some(sample) => {
                self.1.insert(geometry_id, sample);
            }
            None => {
                self.1.remove(&geometry_id);
            }
        }
    }

    /// The direct Wwise `fake_audio_speed` row reads the previous value
    /// (tag_test: H4 0x140F2105A, H2AMP 0x140F1FF6C), before the speed update.
    /// Authored curves were already evaluated on the current sample.
    pub fn sound_value(&self, geometry_id: u64, name: &str, value: f32, active: bool) -> f32 {
        if name == JeepExports::AUDIO_SPEED && !self.contains(geometry_id, name)
            && let Some(jeep) = self.jeep(geometry_id).filter(|j| j.audio_speed.is_some())
        {
            return jeep.rtpc_audio_speed;
        }
        if active { value } else { f32::NAN }
    }

    fn jeep(&self, geometry_id: u64) -> Option<JeepExports> {
        self.1.get(&geometry_id).copied()
    }

    pub(super) fn forced_export(&self, geometry_id: u64) -> Option<&'static str> {
        let sample = self.jeep(geometry_id)?;
        (sample.force_active && !self.contains(geometry_id, JeepExports::POWER)).then_some(JeepExports::POWER)
    }

    pub fn get_mut(&mut self, geometry_id: u64, name: &str) -> Option<&mut f32> {
        self.0.get_mut(&geometry_id)?.get_mut(name)
    }

    pub fn contains(&self, geometry_id: u64, name: &str) -> bool {
        self.0.get(&geometry_id).is_some_and(|set| set.contains_key(name))
    }

    pub fn insert(&mut self, geometry_id: u64, name: impl Into<String>, value: f32) {
        self.0.entry(geometry_id).or_default().insert(name.into(), value);
    }

    pub fn remove(&mut self, geometry_id: u64, name: &str) {
        if let Some(names) = self.0.get_mut(&geometry_id) {
            names.remove(name);
            if names.is_empty() {
                self.0.remove(&geometry_id);
            }
        }
    }

    /// Every input set, over every object.
    #[cfg(any(test, feature = "test-support"))]
    #[allow(clippy::len_without_is_empty, reason = "a count the tests read; nothing asks whether it is empty")]
    pub fn len(&self) -> usize {
        self.0.values().map(HashMap::len).sum()
    }

    /// The names set for the object of `geometry_id`.
    pub fn names_of(&self, geometry_id: u64) -> impl Iterator<Item = &str> {
        self.0.get(&geometry_id).into_iter().flat_map(|names| names.keys().map(String::as_str))
    }

    /// Keeps of the object of `geometry_id`'s inputs those `keep` names.
    pub fn retain_of(&mut self, geometry_id: u64, mut keep: impl FnMut(&str) -> bool) {
        if let Some(names) = self.0.get_mut(&geometry_id) {
            names.retain(|name, _| keep(name));
            if names.is_empty() {
                self.0.remove(&geometry_id);
            }
        }
    }

    /// Keeps the inputs of the objects whose geometry `live` holds, and
    /// drops every other object's: a load's geometry id is never drawn
    /// again once its page is gone.
    pub fn retain_objects(&mut self, live: &[u64]) {
        self.0.retain(|geometry_id, _| live.contains(geometry_id));
        self.1.retain(|geometry_id, _| live.contains(geometry_id));
    }

    /// Sets for the object of `to` what is set for `from`, by name, over
    /// what `to` has of the same names.
    pub fn carry(&mut self, from: u64, to: u64) {
        if from == to {
            return;
        }
        if let Some(names) = self.0.get(&from).cloned() {
            self.0.entry(to).or_default().extend(names);
        }
    }
}

impl FromIterator<((u64, String), f32)> for FunctionInputs {
    fn from_iter<I: IntoIterator<Item = ((u64, String), f32)>>(iter: I) -> Self {
        let mut inputs = Self::new();
        for ((geometry_id, name), value) in iter {
            inputs.insert(geometry_id, name, value);
        }
        inputs
    }
}

/// Every name an object answers to this frame.
pub type FunctionValues = HashMap<String, f32>;

/// `object_get_function_value` of the object a model variant's child was
/// created with, for a name the child does not answer: the value and
/// whether it is on.
pub type ParentValue<'a> = &'a dyn Fn(&str) -> (f32, bool);

/// Extra state read by recursive function evaluation. A live type export
/// may remain active at zero; it still passes through the tag's curve.
#[derive(Clone, Copy, Default)]
pub(crate) struct Evaluation<'a> {
    pub cached: Option<&'a FunctionValues>,
    pub forced: Option<&'a str>,
    /// Who answers a name nothing on this object does. The evaluator reads
    /// a function's import, range, `scale by` and `turn off with` through
    /// the same get, so those ask up too (Halo 3 Sapien `0x14094B980`,
    /// ODST `0x1409E6DD0`, Reach `0x14107FAD0`, Halo 4 `0x14120DE40`,
    /// H2A `0x1411CA350`; Halo 2 tag_test `0x86ECD0` its `scale by` alone).
    pub parent: Option<ParentValue<'a>>,
}

// How many function-value maps were copied out of a frame, per thread, under `cfg(test)`
// only. The preview's steps read them by reference now (the audit's WP13a-03), so the answer
// for a frame has to be zero, and this is what a test asserts does not move.
#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static FUNCTION_VALUE_COPIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(any(test, feature = "test-support"))]
pub fn function_value_copies() -> usize {
    FUNCTION_VALUE_COPIES.with(std::cell::Cell::get)
}

/// `Option::cloned`, counted under `cfg(test)` — the shape a step used to take on every
/// frame: once per particle system, per emitter list, per strip field, keys allocated each
/// time. Nothing on a draw path calls it (the GL preview's screen shader overlay, its one
/// production caller, went with GL); the cheap step's test keeps it as the copy it compares
/// a borrow against.
#[cfg(any(test, feature = "test-support"))]
pub fn copied_function_values(values: Option<&FunctionValues>) -> Option<FunctionValues> {
    FUNCTION_VALUE_COPIES.with(|copies| copies.set(copies.get() + 1));
    values.cloned()
}

/// What an object's type exports to its functions, where its game says
/// (only Halo 2's are known).
pub trait TypeExporter:
    std::fmt::Debug + Send + Sync
{
    /// What an idle object of this type gives `name`, if an exporter claims it.
    fn idle(&self, name: &str) -> Option<f32>;
}

/// `object_get_function_value_simple`: no name reads full, and a name the
/// object does not answer, nothing.
pub fn object_value(
    values: Option<&FunctionValues>,
    name: &str,
) -> f32 {
    if name.is_empty() || name == "one" {
        return 1.0;
    }
    values
        .and_then(|values| values.get(name))
        .copied()
        .unwrap_or(0.0)
}

/// A function's `flags`, by option name.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FunctionFlags {
    pub invert: bool,
    /// `mapping does not controls active`: an inactive input passes through
    /// unmapped, and the curve's value does not decide whether it is on.
    pub mapping_does_not_control_active: bool,
    pub always_active: bool,
    /// `random time offset`: a periodic function runs ahead by a fraction of
    /// a second that differs per object.
    pub random_time_offset: bool,
    /// `always exports value`: off, it still exports its value.
    pub always_exports_value: bool,
    /// `turn off with uses magnitude`: the `turn off with` function must also
    /// be above 0.
    pub turn_off_with_uses_magnitude: bool,
}

impl FunctionFlags {
    fn read(entry: TagStruct<'_>) -> Self {
        let set = |wanted: &str| has_flag(entry, "flags", wanted);
        Self {
            invert: set("invert"),
            mapping_does_not_control_active: set("mapping does not controls active"),
            always_active: set("always active"),
            random_time_offset: set("random time offset"),
            always_exports_value: set("always exports value"),
            turn_off_with_uses_magnitude: set("turn off with uses magnitude"),
        }
    }
}

/// The time functions run on, and the seconds a `random time offset` one
/// runs ahead for this object: `object_function_evaluate` hashes the object's
/// handle, `((1664525 * object + 1013904223) >> 16) / 65535`. The preview's
/// owner (0 the opened object) stands in for the handle.
#[derive(Debug, Clone, Copy, Default)]
pub struct Clock {
    pub time: f32,
    pub offset: f32,
}

impl Clock {
    pub fn of(time: f32, owner: u8) -> Self {
        Self {
            time,
            offset: high16_over_65535(lcg_step(u32::from(owner))),
        }
    }

    /// For a level's object `object` (its index standing in for the
    /// handle).
    pub fn of_object(time: f32, object: u32) -> Self {
        Self {
            time,
            offset: high16_over_65535(lcg_step(object)),
        }
    }
}

/// How far `scale by` can chain before it has to be a loop.
pub const DEEPEST_CHAIN: usize = 8;

#[derive(Debug, Clone)]
pub struct ObjectFunction {
    pub flags: FunctionFlags,
    pub import: String,
    pub export: String,
    pub turn_off_with: String,
    /// Reach's `ranged interpolation name`: what feeds the curve's range.
    pub range: String,
    pub min_value: f32,
    pub function: Arc<TagFunction>,
    pub scale_by: String,
}

/// Whose `object_get_function_value` an object answers by. They agree but for
/// which function of a name answers and how `turn off with` is read.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FunctionRules {
    /// Halo 2's `sub_86F2F0` and `sub_86ECD0`: the last function of a name
    /// stands, and `turn off with` reads what the type exports.
    #[default]
    LastOfNameStands,
    /// Halo 3 (`halo3.dll` `sub_1803463B0`, `sub_180346118`) and Reach (the
    /// 360's `object_get_function_value` 0x82b4b2c0 and
    /// `object_function_get_function_value` 0x82b4b908): the first function
    /// of a name answers, and `turn off with` is looked up in full. ODST's
    /// are not read; it sits between two that agree.
    FirstOfNameAnswers,
}

/// One of Halo 4's `function switches`: an export that answers with whichever
/// of its functions the switch function's value falls between the bounds of.
/// The 360's `ObjectFunctionSwitchDefinition::Evaluate` 0x84af0220.
#[derive(Debug, Clone)]
pub struct FunctionSwitch {
    pub switch: String,
    pub export: String,
    /// `selection bounds`, inclusive at both ends, and the function picked.
    pub cases: Vec<([f32; 2], String)>,
}

impl FunctionSwitch {
    /// The first case whose bounds hold the switch's value answers; with
    /// none, the export is 0 and off.
    pub fn evaluate(
        &self,
        owner: &ObjectFunctions,
        inputs: &FunctionValues,
        scripted: &FunctionValues,
        clock: Clock,
        depth: usize,
    ) -> (f32, bool) {
        self.evaluate_cached(owner, inputs, scripted, clock, depth, Evaluation::default())
    }

    pub(crate) fn evaluate_cached(
        &self,
        owner: &ObjectFunctions,
        inputs: &FunctionValues,
        scripted: &FunctionValues,
        clock: Clock,
        depth: usize,
        cached: Evaluation<'_>,
    ) -> (f32, bool) {
        let (switch, _) = owner.value_cached(&self.switch, inputs, scripted, clock, depth + 1, cached);
        let picked = self
            .cases
            .iter()
            .find(|([lower, upper], _)| *lower <= switch && switch <= *upper);
        match picked {
            Some((_, function)) => owner.value_cached(function, inputs, scripted, clock, depth + 1, cached),
            None => (0.0, false),
        }
    }
}

/// An object's `functions` block, and what its type exports to it.
#[derive(Debug, Clone, Default)]
pub struct ObjectFunctions {
    pub functions: Vec<ObjectFunction>,
    /// Halo 4's `function switches`; empty for every earlier game.
    pub switches: Vec<FunctionSwitch>,
    pub rules: FunctionRules,
    /// None for an object whose exporters are not known (Halo 3 and ODST),
    /// which reads [`object_input`] instead.
    pub exports: Option<Arc<dyn TypeExporter>>,
}

impl ObjectFunctions {
    /// Whether it holds nothing: no functions, no switches and no exporter,
    /// as an attached object without Game Shaders is given.
    #[cfg(any(test, feature = "test-support"))]
    pub fn is_empty(&self) -> bool {
        self.functions.is_empty() && self.switches.is_empty() && self.exports.is_none()
    }
}

/// `object`'s functions as the kit's `game` reads them: Halo 3's and ODST's
/// with their exporters at rest ([`crate::objects::object_functions::halo3::Halo3TypeExports::game`], as the level's
/// objects), every other game's with what [`read_object_functions`] knows.
pub fn read_object_functions_for(
    game: Option<blam_tags::game::GameId>,
    object: &TagFile,
    model: Option<&TagFile>,
) -> Option<ObjectFunctions> {
    use blam_tags::game::GameId;
    match game {
        Some(GameId::Halo3 | GameId::Halo3Odst) => {
            super::read_gen3_object_functions(blam_tags::game::GameFamily::Halo3, object, model)
        }
        _ => read_object_functions(object, model),
    }
}

/// An object's functions, or none on a tag with no such block. An empty block
/// still counts: its shaders can read what the object's type exports. `model`
/// is the object's, whose damage info and variants some exports report.
pub fn read_object_functions(
    object: &TagFile,
    model: Option<&TagFile>,
) -> Option<ObjectFunctions> {
    let block = object_block(object, "functions")?;
    let name = |entry: TagStruct<'_>, field: &str| entry.read_string_id(field).unwrap_or_default();
    let functions: Vec<_> = elements(block, "functions")
        .iter()
        .filter_map(|entry| {
            let entry = *entry;
            Some(ObjectFunction {
                flags: FunctionFlags::read(entry),
                import: name(entry, "import name"),
                export: name(entry, "export name"),
                turn_off_with: name(entry, "turn off with"),
                range: name(entry, "ranged interpolation name"),
                min_value: entry.read_real("min value").unwrap_or(0.0),
                function: Arc::new(tag_function_at(&entry, "default function")?),
                scale_by: name(entry, "scale by"),
            })
        })
        .collect();
    let rules = function_rules(blam_tags::game::Game::of(object));
    let switches = object_block(object, "function switches")
        .map(|block| read_function_switches(block, &name))
        .unwrap_or_default();
    Some(ObjectFunctions {
        functions,
        switches,
        rules,
        exports: type_exports(object, model),
    })
}

/// Halo 4's `function switches`. A case that picks its own switch's export is
/// a loop the game turns to `zero` as it loads (the 360's
/// `ObjectFunctionSwitchDefinition::Postprocess` 0x84af07a8).
fn read_function_switches(
    block: TagStruct<'_>,
    name: &impl Fn(TagStruct<'_>, &str) -> String,
) -> Vec<FunctionSwitch> {
    elements(block, "function switches")
        .iter()
        .map(|entry| {
            let export = name(*entry, "export name");
            let cases = elements(*entry, "switched functions")
                .iter()
                .map(|case| {
                    let bounds = match case
                        .field("selection bounds")
                        .and_then(|field| field.value())
                    {
                        Some(blam_tags::TagFieldData::RealBounds(bounds)) => {
                            [bounds.lower, bounds.upper]
                        }
                        _ => [0.0; 2],
                    };
                    let function = name(*case, "function name");
                    (
                        bounds,
                        if function == export {
                            "zero".to_owned()
                        } else {
                            function
                        },
                    )
                })
                .collect();
            FunctionSwitch {
                switch: name(*entry, "switch function name"),
                export,
                cases,
            }
        })
        .collect()
}

/// What a whole, idle object reads for an input: full for what measures its
/// condition, and otherwise the zero the game falls back on when nothing
/// exports the name, which leaves boosts, hits and open doors off. A guess,
/// for what has no object to ask: a Halo 2 object's functions answer from its
/// type's exporters (`functions`), which Halo 3 and ODST's are not yet.
pub fn object_input(name: &str) -> f32 {
    match name {
        "alive" | "body_vitality" | "device_power" | "electrical_power" | "health" | "one"
        | "power" | "shield" | "shield_strength" | "shield_vitality" => 1.0,
        _ => 0.0,
    }
}

/// What `object`'s type exports to its functions, where its game's
/// exporters are known: Halo 2's.
pub fn type_exports(
    object: &TagFile,
    model: Option<&TagFile>,
) -> Option<std::sync::Arc<dyn TypeExporter>> {
    let exports = crate::objects::function_exports_halo2::TypeExports::of(object, model)?;
    Some(std::sync::Arc::new(exports))
}

/// Whose `object_get_function_value` an object of `generation` answers by:
/// Halo 2's, or the Halo 3 family's.
pub fn function_rules(
    generation: blam_tags::game::Game,
) -> FunctionRules {
    match generation {
        blam_tags::game::Game::Halo2 => FunctionRules::LastOfNameStands,
        _ => FunctionRules::FirstOfNameAnswers,
    }
}
