//! What a definition's functions are made of, read once as the definition is,
//! and the numbers one object feeds them.
//!
//! From Halo 2 on an object's `functions` block turns the values its type
//! exports into outputs that have a name. Halo CE has four outputs and no
//! names ([`object_functions_halo1`](super::object_functions_halo1)).

use std::sync::{Arc, LazyLock};

use blam_tags::game::GameId;
use blam_tags::tag_function::FunctionType;
use blam_tags::tag_function::editor::TagFunctionEditor;
use blam_tags::{TagFunction, TagStruct};

use crate::devices::devices::{DeviceChange, DeviceRest};
use crate::game::game_rules::GameRules;
use crate::math::function_definitions::tag_function_at;
use crate::math::random_math::{high16_over_65535, lcg_step};
use crate::objects::object_functions::halo3::TypeExports;
use crate::objects::object_functions::names::FunctionName;
use crate::objects::object_functions::object_functions_halo1::CeObjectFunctions;
use crate::objects::object_placement::{ObjectIndex, ObjectType};
use crate::objects::placed_state::{Life, Opening, PlacedState};
use crate::units::vehicle_type_human_jeep::JeepExports;

/// The functions of one definition, shared by every object made from it.
#[derive(Debug, Clone)]
pub enum ObjectFunctions {
    /// Halo CE's: the outputs `A out` to `D out`.
    Ce(Box<CeObjectFunctions>),
    Named(NamedObjectFunctions),
}

impl ObjectFunctions {
    /// Of `object`, the **root** struct of an object's tag: its name says
    /// which type's exports the functions read. `model` is the root of its
    /// `.model`, whose damage info and variants some exports report. None for
    /// a tag without a `functions` block; an empty block counts, since its
    /// shaders can read what the type exports.
    pub fn read(object: &TagStruct<'_>, model: Option<&TagStruct<'_>>, game: GameId) -> Option<Self> {
        match game {
            GameId::HaloCe => CeObjectFunctions::read(object).map(|functions| Self::Ce(Box::new(functions))),
            GameId::Halo2
            | GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::Halo2Amp
            | GameId::CampaignEvolved
            | GameId::Halo5
            | GameId::HaloCeSpeartest => NamedObjectFunctions::read(object, model, game).map(Self::Named),
        }
    }

    /// Whether a function here makes `name` for what reads it: one of that
    /// name, and none of the type's exporters claiming it first.
    pub fn makes(&self, name: FunctionName) -> bool {
        self.made().contains(&name)
    }

    /// Names it reads from outside (panel sliders): what a function reads, and
    /// what scales, ranges or turns it off, unless another function here makes
    /// that.
    pub fn imports(&self) -> &[FunctionName] {
        match self {
            Self::Ce(functions) => functions.imports(),
            Self::Named(functions) => &functions.names.imports,
        }
    }

    /// Names a function or a switch here makes, each once.
    pub fn made(&self) -> &[FunctionName] {
        match self {
            Self::Ce(functions) => functions.made(),
            Self::Named(functions) => &functions.names.made,
        }
    }

    /// Whether anything a reader of `read` sees moves with time while nothing
    /// else changes.
    pub fn moves(&self, read: &[FunctionName], inputs: &FunctionInputs) -> bool {
        match self {
            Self::Ce(functions) => functions.moves(read, inputs),
            Self::Named(functions) => read.iter().any(|name| functions.moves(*name, inputs, &|_| false)),
        }
    }
}

/// An object's `functions` block, and what its type exports to it. Built by
/// [`ObjectFunctions::read`] alone.
#[derive(Debug, Clone)]
pub struct NamedObjectFunctions {
    pub functions: Vec<ObjectFunction>,
    /// Halo 4's `function switches`; empty for every earlier game.
    pub switches: Vec<FunctionSwitch>,
    pub exports: Option<TypeExports>,
    pub(super) names: NameLists,
}

/// [`ObjectFunctions::imports`] and [`ObjectFunctions::made`], found once.
#[derive(Debug, Clone, Default)]
pub(super) struct NameLists {
    imports: Vec<FunctionName>,
    pub(super) made: Vec<FunctionName>,
}

#[derive(Debug, Clone)]
pub struct ObjectFunction {
    pub flags: FunctionFlags,
    pub import: FunctionName,
    pub export: FunctionName,
    pub turn_off_with: FunctionName,
    /// Reach's `ranged interpolation name`: what feeds the curve's range.
    pub range: FunctionName,
    pub min_value: f32,
    pub function: Arc<TagFunction>,
    pub scale_by: FunctionName,
}

/// A function's `flags`, by option name.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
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

/// One of Halo 4's `function switches`: an export that answers with whichever
/// of its functions the switch function's value falls between the bounds of.
/// The 360's `ObjectFunctionSwitchDefinition::Evaluate` 0x84af0220.
#[derive(Debug, Clone)]
pub struct FunctionSwitch {
    pub switch: FunctionName,
    pub export: FunctionName,
    /// `selection bounds`, inclusive at both ends, and the function picked.
    pub cases: Vec<([f32; 2], FunctionName)>,
}

impl FunctionFlags {
    fn read(entry: &TagStruct<'_>, game: GameId) -> Self {
        let set = |wanted: &str| entry.has_flag("flags", wanted);
        // Halo 2's list ends at `random time offset`.
        let later = game != GameId::Halo2;
        Self {
            invert: set("invert"),
            mapping_does_not_control_active: set("mapping does not controls active"),
            always_active: set("always active"),
            random_time_offset: set("random time offset"),
            always_exports_value: later && set("always exports value"),
            turn_off_with_uses_magnitude: later && set("turn off with uses magnitude"),
        }
    }
}

impl NamedObjectFunctions {
    fn read(object: &TagStruct<'_>, model: Option<&TagStruct<'_>>, game: GameId) -> Option<Self> {
        let holder = object.holder_of("functions")?;
        let functions = holder
            .elements("functions")
            .iter()
            .filter_map(|entry| {
                let name = |field: &str| FunctionName::of(entry.string_id(field));
                Some(ObjectFunction {
                    flags: FunctionFlags::read(entry, game),
                    import: name("import name"),
                    export: name("export name"),
                    turn_off_with: name("turn off with"),
                    range: name("ranged interpolation name"),
                    min_value: entry.real("min value"),
                    function: Arc::new(widened(tag_function_at(entry, "default function")?)),
                    scale_by: name("scale by"),
                })
            })
            .collect();
        let switches = object.holder_of("function switches").map(|holder| read_function_switches(&holder)).unwrap_or_default();
        Some(Self::new(functions, switches, Some(TypeExports::read(object, model, game))))
    }

    pub(super) fn new(functions: Vec<ObjectFunction>, switches: Vec<FunctionSwitch>, exports: Option<TypeExports>) -> Self {
        let mut found = Self { functions, switches, exports, names: NameLists::default() };
        let made = found.find_made();
        found.names.imports = found.find_imports(&made);
        found.names.made = made;
        found
    }
}

/// What the games make of a `default function` as they load the tag: an
/// `identity` one with a range of 0 to 0 gets a maximum of 1 (Sapien, Halo 2
/// `0xA2F000`, Halo 3 `0x1409AB040`, ODST `0x140A4B250`, Reach `0x1410DE9B0`,
/// Halo 4 `0x1412A6980`, Halo 2 Anniversary `0x1412A73A0`).
fn widened(function: TagFunction) -> TagFunction {
    let mut editor = TagFunctionEditor::from_function(function);
    if editor.function_type() == FunctionType::Identity && editor.clamp_range() == Some((0.0, 0.0)) {
        // Refused for a color function alone, which has no range to read.
        let _ = editor.set_clamp_range(0.0, 1.0);
    }
    editor.into_function()
}

/// Halo 4's `function switches`. A case that picks its own switch's export is
/// a loop the game turns to `zero` as it loads (the 360's
/// `ObjectFunctionSwitchDefinition::Postprocess` 0x84af07a8).
fn read_function_switches(holder: &TagStruct<'_>) -> Vec<FunctionSwitch> {
    let read = |entry: &TagStruct<'_>| {
        let export = FunctionName::of(entry.string_id("export name"));
        let case = |case: &TagStruct<'_>| {
            let function = FunctionName::of(case.string_id("function name"));
            (case.bounds("selection bounds"), if function == export { FunctionName::ZERO } else { function })
        };
        FunctionSwitch {
            switch: FunctionName::of(entry.string_id("switch function name")),
            export,
            cases: entry.elements("switched functions").iter().map(case).collect(),
        }
    };
    holder.elements("function switches").iter().map(read).collect()
}

/// `((1664525 * handle + 1013904223) >> 16) / 65535`: an object's
/// `random_constant`, and the seconds a function with `random time offset`
/// runs ahead (Halo 2 exporter `0x9C7E20` and evaluator `0x9CC790`, ODST
/// `0x1409E27E0`, the later games alike). It takes the whole handle: the
/// counter in it sets two neighbors 0.4 apart, the index alone 0.0004.
pub(super) fn object_share(object: ObjectIndex) -> f32 {
    high16_over_65535(lcg_step(object.handle()))
}

/// Numbers an object's type exports and the panel overrides, by name.
///
/// A number set for a name that one of the object's functions makes is a
/// script's (`object_set_function_variable`): it stands in for the function,
/// unmapped and on.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FunctionInputs {
    /// Sorted by name.
    values: Vec<(FunctionName, f32)>,
    /// `engine_power` is on even at 0: a jeep with a driver, standing still.
    pub(super) engine_on: bool,
    /// `fake_audio_speed` before the last tick, which the sound reads.
    pub(super) audio_speed_before: Option<f32>,
}

impl FunctionInputs {
    /// What one object gives its functions as it is made, in every game:
    ///
    /// - `random_constant`: `((1664525 * handle + 1013904223) >> 16) / 65535`;
    /// - `variant`: `(index + 1) / count` of its model `variant`;
    /// - of a device its `position` and `power` and, past Halo CE, `locked`
    ///   ([`DeviceRest::locked`]) and `loop` (`position` up to 0.9);
    /// - of one placed dead `alive`, `body_vitality`, `shield_vitality` and
    ///   `can_blink`, all 0 (Halo CE `0x549BB0`, `0x4A7726`, `0x5477C0`; Halo 3
    ///   `units/units.cpp:1020` for the blink);
    /// - of a vehicle `unit_open` and `unit_closed`, by
    ///   [`VehicleRestRule`](crate::objects::object_rules::VehicleRestRule) and
    ///   what its placement says. It stands open in Halo 2, Halo 3 and ODST and
    ///   closed in Reach, Halo 4 and Halo 2 Anniversary. Halo CE has no such
    ///   functions.
    pub fn at_rest(
        object: ObjectIndex,
        kind: ObjectType,
        placed: PlacedState,
        variant: Option<(usize, usize)>,
        device: Option<DeviceRest>,
        game: GameId,
    ) -> Self {
        let mut inputs = Self::default();
        inputs.set(FunctionName::RANDOM_CONSTANT, Some(object_share(object)));
        if let Some((index, count)) = variant.filter(|(_, count)| *count > 0) {
            inputs.set(FunctionName::VARIANT, Some((index + 1).min(count) as f32 / count as f32));
        }
        if let Some(device) = device {
            inputs.set_device(&device, game);
            if game != GameId::HaloCe {
                inputs.set_device_change(&device, DeviceChange::default(), game);
            }
        }
        if placed.life == Life::PlacedDead {
            for name in [FunctionName::ALIVE, FunctionName::BODY_VITALITY, FunctionName::SHIELD_VITALITY, FunctionName::CAN_BLINK] {
                inputs.set(name, Some(0.0));
            }
        }
        if kind == ObjectType::Vehicle && game != GameId::HaloCe {
            let open = match placed.opening {
                Opening::AsDefined => GameRules::of(Some(game)).objects.vehicles.open_by_default,
                Opening::Opened => true,
                Opening::Closed => false,
            };
            inputs.set(FunctionName::UNIT_OPEN, Some(f32::from(u8::from(open))));
            inputs.set(FunctionName::UNIT_CLOSED, Some(f32::from(u8::from(!open))));
        }
        inputs
    }

    /// What a device standing at `device` exports.
    pub(crate) fn set_device(&mut self, device: &DeviceRest, game: GameId) {
        self.set(FunctionName::POSITION, Some(device.position.clamp(0.0, 1.0)));
        self.set(FunctionName::POWER, Some(device.power.clamp(0.0, 1.0)));
        if game != GameId::HaloCe {
            self.set(FunctionName::LOCKED, Some(f32::from(u8::from(device.locked()))));
            self.set(FunctionName::LOOP, Some(loop_at(device.position)));
        }
    }

    /// What a device on its way exports beside [`Self::set_device`], from
    /// Halo 2 on. `position_with_direction` is Halo 2 Anniversary's alone
    /// (Sapien `0x1412BA6D0`, string id 584): half the position, counted from
    /// 1 down while the device closes.
    pub(crate) fn set_device_change(&mut self, device: &DeviceRest, change: DeviceChange, game: GameId) {
        self.set(FunctionName::CHANGE_IN_POSITION, Some(change.position));
        self.set(FunctionName::CHANGE_IN_POWER, Some(change.power));
        self.set(FunctionName::DELAY, Some(change.delay));
        if game == GameId::Halo2Amp {
            let half = device.position.clamp(0.0, 1.0) * 0.5;
            self.set(FunctionName::POSITION_WITH_DIRECTION, Some(if change.closes { 1.0 - half } else { half }));
        }
    }

    /// A dispenser's `cooldown`, and its `ready` once that is over (Halo 4
    /// Sapien `0x141344250`, H2A `0x1413260B0`).
    pub(crate) fn set_cooldown(&mut self, cooldown: f32) {
        self.set(FunctionName::COOLDOWN, Some(cooldown));
        self.set(FunctionName::READY, Some(f32::from(u8::from(cooldown >= 1.0))));
    }

    /// What a jeep's engine exports for `sample`, or with none what it left
    /// taken back. Whatever the panel sets goes over it, so set that after.
    pub(crate) fn set_jeep(&mut self, sample: Option<&JeepExports>) {
        for (export, name) in JEEP_EXPORTS.iter() {
            self.set(*name, sample.and_then(|sample| sample.value(export)));
        }
        self.engine_on = sample.is_some_and(|sample| sample.force_active);
        self.audio_speed_before = sample.filter(|sample| sample.audio_speed.is_some()).map(|sample| sample.rtpc_audio_speed);
    }

    /// `compass` of an object at `transform` in a scenario whose `local north`
    /// is `local_north` radians: how far its heading is past north, over a full
    /// turn, and 1 straight north. An object that points up or down has none
    /// (Halo 3 Sapien `0x140947560`, `objects/objects.cpp:5588`).
    pub fn set_compass(&mut self, transform: &[f32; 12], local_north: f32) {
        let [forward, left, up] = [transform[0], transform[1], transform[2]];
        let length = (forward * forward + left * left + up * up).sqrt();
        if length <= 0.0 || (up / length).abs() >= 0.995 {
            self.set(FunctionName::COMPASS, Some(0.0));
            return;
        }
        let share = (left.atan2(forward) - local_north).rem_euclid(std::f32::consts::TAU) / std::f32::consts::TAU;
        self.set(FunctionName::COMPASS, Some(if share <= 0.0 { 1.0 } else { share }));
    }

    /// The functions that read the PC's clock and calendar.
    pub fn set_wall_clock(&mut self, now: &WallClock) {
        self.set(FunctionName::TIME_HOURS, Some(f32::from(now.hour.clamp(1, 24) % 12) / 12.0));
        self.set(FunctionName::TIME_MINUTES, Some(f32::from(now.minute.min(59)) / 60.0));
        self.set(FunctionName::TIME_SECONDS, Some(f32::from(now.second.min(59)) / 60.0));
        self.set(FunctionName::HOLIDAY, Some(now.holiday()));
    }

    pub fn get(&self, name: FunctionName) -> Option<f32> {
        self.values.iter().find(|(held, _)| *held == name).map(|(_, value)| *value)
    }

    pub fn set(&mut self, name: FunctionName, value: Option<f32>) {
        // A number of its own replaces the engine's whole export.
        if name == FunctionName::ENGINE_POWER {
            self.engine_on = false;
        } else if name == FunctionName::FAKE_AUDIO_SPEED {
            self.audio_speed_before = None;
        }
        let held = self.values.iter().position(|(held, _)| *held == name);
        match (held, value) {
            (Some(at), Some(value)) => self.values[at].1 = value,
            (Some(at), None) => {
                self.values.remove(at);
            }
            (None, Some(value)) => {
                let at = self.values.partition_point(|(held, _)| held.as_str() < name.as_str());
                self.values.insert(at, (name, value));
            }
            (None, None) => {}
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (FunctionName, f32)> {
        self.values.iter().copied()
    }
}

/// Everything a [`JeepExports`] has a value for.
static JEEP_EXPORTS: LazyLock<[(&str, FunctionName); 9]> = LazyLock::new(|| {
    [
        JeepExports::CONTROL,
        JeepExports::SEAT,
        JeepExports::RPM,
        JeepExports::POWER,
        JeepExports::SPEED,
        JeepExports::CRUISING,
        JeepExports::AUDIO_SPEED,
        JeepExports::ABS_THROTTLE,
        JeepExports::IN_REVERSE,
    ]
    .map(|export| (export, FunctionName::of(export)))
});

/// A device's `loop`: 1 until its position is nearly at the end.
pub(super) fn loop_at(position: f32) -> f32 {
    f32::from(u8::from(position <= 0.9))
}

/// The PC's local time, for [`FunctionInputs::set_wall_clock`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WallClock {
    /// 1 to 12.
    pub month: u8,
    /// 1 to 31.
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
}

impl WallClock {
    /// `compute_holiday` (Halo 3 Sapien `0x140427A40`; `objects/objects.cpp:5451`
    /// with `game/game.cpp:3188`): an eighth for each of eight days. The ninth
    /// that the game knows, December 12, has no value.
    fn holiday(self) -> f32 {
        match (self.month, self.day) {
            (1, 1) => 0.125,
            (4, 22) => 0.25,
            (5, 5) => 0.375,
            (7, 4) => 0.5,
            (7, 7) => 0.625,
            (10, 31) => 0.75,
            (11, 11) => 0.875,
            (12, 25) => 1.0,
            _ => 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::devices::devices::MachineLock;

    const LATER: [GameId; 6] =
        [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];

    fn placed(life: Life, opening: Opening) -> PlacedState {
        PlacedState { life, opening }
    }

    fn rest(kind: ObjectType, placed: PlacedState, game: GameId) -> FunctionInputs {
        FunctionInputs::at_rest(ObjectIndex(3), kind, placed, Some((1, 4)), None, game)
    }

    #[test]
    fn an_identity_with_no_range_runs_up_to_one() {
        use blam_tags::tag_function::H2Function;
        let ranged = |kind, max| {
            let mut function = H2Function::new(kind);
            function.set_clamp_range(0.0, max).expect("a scalar function");
            TagFunctionEditor::from_function(widened(TagFunction::H2(function))).clamp_range()
        };
        assert_eq!(ranged(FunctionType::Identity, 0.0), Some((0.0, 1.0)));
        assert_eq!(ranged(FunctionType::Identity, 0.5), Some((0.0, 0.5)));
        assert_eq!(ranged(FunctionType::Constant, 0.0), Some((0.0, 0.0)));
    }

    #[test]
    fn inputs_are_sorted_by_name_whatever_order_they_come_in() {
        let mut inputs = FunctionInputs::default();
        for (name, value) in [("zeta", 1.0), ("alpha", 2.0), ("mu", 3.0), ("alpha", 4.0)] {
            inputs.set(FunctionName::of(name), Some(value));
        }
        inputs.set(FunctionName::of("mu"), None);
        let listed: Vec<_> = inputs.iter().map(|(name, value)| (name.as_str(), value)).collect();
        assert_eq!(listed, [("alpha", 4.0), ("zeta", 1.0)]);
        assert_eq!(inputs.get(FunctionName::of("mu")), None);
    }

    #[test]
    fn objects_differ_by_their_index_and_variant() {
        let alive = PlacedState::default();
        let at = |object| FunctionInputs::at_rest(ObjectIndex(object), ObjectType::Scenery, alive, Some((1, 4)), None, GameId::Halo2);
        assert_eq!(at(3).get(FunctionName::VARIANT), Some(0.5));
        let random = |object| at(object).get(FunctionName::RANDOM_CONSTANT).expect("its random constant");
        assert_eq!(ObjectIndex(0).handle(), 0xE26F_0000);
        assert_eq!(ObjectIndex(3).handle(), 0xE272_0003);
        assert_eq!(ObjectIndex(0x1D91).handle(), 0x8000_1D91, "the counter goes round");
        assert_eq!(random(3), (0xE272_0003u32.wrapping_mul(1_664_525).wrapping_add(1_013_904_223) >> 16) as f32 / 65_535.0);
        for index in 0..100 {
            let apart = (random(index + 1) - random(index)).abs();
            assert!((0.39..0.61).contains(&apart), "neighbors {index} are {apart} apart");
        }
    }

    #[test]
    fn a_vehicle_stands_open_up_to_odst_and_closed_from_reach_on() {
        for game in LATER {
            let early = matches!(game, GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst);
            for (opening, open) in [(Opening::AsDefined, early), (Opening::Opened, true), (Opening::Closed, false)] {
                let inputs = rest(ObjectType::Vehicle, placed(Life::Alive, opening), game);
                let shown = [FunctionName::UNIT_OPEN, FunctionName::UNIT_CLOSED].map(|name| inputs.get(name));
                assert_eq!(shown, if open { [Some(1.0), Some(0.0)] } else { [Some(0.0), Some(1.0)] }, "{game:?} {opening:?}");
            }
            assert_eq!(rest(ObjectType::Biped, placed(Life::Alive, Opening::Closed), game).get(FunctionName::UNIT_OPEN), None);
        }
    }

    #[test]
    fn a_corpse_neither_lives_nor_blinks() {
        for game in LATER.into_iter().chain([GameId::HaloCe]) {
            for (life, expected) in [(Life::PlacedDead, Some(0.0)), (Life::Alive, None)] {
                let inputs = rest(ObjectType::Biped, placed(life, Opening::AsDefined), game);
                for name in ["alive", "body vitality", "shield vitality", "can blink"] {
                    assert_eq!(inputs.get(FunctionName::of(name)), expected, "{game:?} {name}");
                }
            }
        }
    }

    #[test]
    fn a_device_is_locked_without_power() {
        let device = DeviceRest { position: 0.95, power: 0.0, reversed: false, machine: Some(MachineLock::ByPower) };
        let inputs =
            FunctionInputs::at_rest(ObjectIndex(0), ObjectType::Machine, PlacedState::default(), None, Some(device), GameId::Halo3);
        let read = ["position", "power", "locked", "loop"].map(|name| inputs.get(FunctionName::of(name)));
        assert_eq!(read, [Some(0.95), Some(0.0), Some(1.0), Some(0.0)]);
        let lit = DeviceRest { position: 0.0, power: 1.0, machine: Some(MachineLock::Always), ..device };
        let mut inputs = FunctionInputs::default();
        inputs.set_device(&lit, GameId::Halo4);
        assert_eq!(inputs.get(FunctionName::LOCKED), Some(1.0), "a door that does not operate by itself");
    }

    /// Halo 2 Anniversary's `position_with_direction` goes 0 to 0.5 as a
    /// device opens and 0.5 to 1 as it closes.
    #[test]
    fn a_devices_position_tells_its_direction() {
        let at = |position: f32, closes: bool, game: GameId| {
            let mut inputs = FunctionInputs::default();
            let device = DeviceRest { position, power: 1.0, reversed: false, machine: None };
            inputs.set_device_change(&device, DeviceChange { closes, ..DeviceChange::default() }, game);
            inputs.get(FunctionName::POSITION_WITH_DIRECTION)
        };
        let ends = |game| [at(0.0, false, game), at(1.0, false, game), at(1.0, true, game), at(0.0, true, game)];
        assert_eq!(ends(GameId::Halo2Amp), [0.0, 0.5, 0.5, 1.0].map(Some));
        assert_eq!(ends(GameId::Halo4), [None; 4]);
    }

    #[test]
    fn a_compass_counts_the_turn_past_north() {
        let facing = |heading: f32, north: f32| {
            let mut transform = [0.0; 12];
            [transform[0], transform[1]] = [heading.cos(), heading.sin()];
            let mut inputs = FunctionInputs::default();
            inputs.set_compass(&transform, north);
            inputs.get(FunctionName::COMPASS).unwrap_or(-1.0)
        };
        assert_eq!(facing(0.0, 0.0), 1.0, "north itself");
        assert!((facing(std::f32::consts::FRAC_PI_2, 0.0) - 0.25).abs() < 1e-5);
        assert!((facing(0.0, std::f32::consts::FRAC_PI_2) - 0.75).abs() < 1e-5);
        let mut inputs = FunctionInputs::default();
        inputs.set_compass(&[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.0);
        assert_eq!(inputs.get(FunctionName::COMPASS), Some(0.0), "pointing up");
    }

    #[test]
    fn the_calendar_has_eight_days_with_a_value() {
        let on = |month, day| {
            let mut inputs = FunctionInputs::default();
            inputs.set_wall_clock(&WallClock { month, day, hour: 18, minute: 30, second: 0 });
            ["holiday", "time_hours", "time_minutes"].map(|name| inputs.get(FunctionName::of(name)).unwrap_or(-1.0))
        };
        assert_eq!(on(12, 25), [1.0, 0.5, 0.5]);
        assert_eq!([on(7, 7)[0], on(12, 12)[0], on(3, 3)[0]], [0.625, 0.0, 0.0]);
    }

    #[test]
    fn the_panel_replaces_what_a_jeep_exports() {
        let sample = JeepExports {
            controlled: true,
            seat_power: 1.0,
            rpm: 0.5,
            engine_power: 0.0,
            force_active: true,
            audio_speed: Some(0.4),
            rtpc_audio_speed: 0.3,
            speed_absolute: 0.0,
            signed_throttle: None,
            cruising: 0.0,
        };
        let mut inputs = FunctionInputs::default();
        inputs.set_jeep(Some(&sample));
        assert_eq!((inputs.engine_on, inputs.audio_speed_before), (true, Some(0.3)));
        assert_eq!(inputs.get(FunctionName::of("engine_rpm")), Some(0.5));
        assert_eq!(inputs.get(FunctionName::of("abs_throttle")), None);
        let mut set = inputs.clone();
        set.set(FunctionName::ENGINE_POWER, Some(0.0));
        set.set(FunctionName::FAKE_AUDIO_SPEED, Some(0.9));
        assert_eq!((set.engine_on, set.audio_speed_before), (false, None));
        inputs.set_jeep(None);
        assert_eq!(inputs, FunctionInputs::default());
    }
}
