//! The names of object functions, and what one reads.
//!
//! The games look a function up by its string id, a number. So does this
//! crate: a name is interned once, as a tag is read, and from then on compared
//! as a number.
//!
//! `object_get_function_value` gives a value and whether the function is on.
//! What a reader makes of one that is off differs: an effect's scale and a
//! light read 0, a sound no value at all.

use std::collections::HashMap;
use std::fmt;
use std::sync::{LazyLock, PoisonError, RwLock};

use crate::objects::object_functions::state::ObjectFunctionState;

/// A function name, interned for the process. Two spellings that make one
/// string id are one name: the games turn `A` to `Z` into small letters and
/// `' '` and `'-'` into `'_'` (Halo 2 `0x45D8E0`, Halo 3 `0x1403E4670`). Halo
/// CE, which has no string ids, writes its names with spaces (`body
/// vitality`); folded, they are the later games'.
///
/// The number depends on which names were asked for first, so nothing may be
/// ordered or hashed into an output by it: sort by [`Self::as_str`].
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct FunctionName(u32);

/// Names the crate itself asks for, as constants, in the order they are
/// interned in after `""`.
macro_rules! built_in_names {
    ($($constant:ident = $name:literal),* $(,)?) => {
        #[allow(non_camel_case_types, clippy::upper_case_acronyms, reason = "one variant for each constant, by its name")]
        enum BuiltIn { Empty, $($constant),* }

        impl FunctionName {
            /// `""`: always 1 and on.
            pub const NONE: Self = Self(BuiltIn::Empty as u32);
            $(pub(crate) const $constant: Self = Self(BuiltIn::$constant as u32);)*
        }

        const BUILT_IN: &[&str] = &["", $($name),*];
    };
}

built_in_names! {
    ONE = "one",
    ZERO = "zero",
    // Halo CE's outputs, in their order.
    A_OUT = "a_out",
    B_OUT = "b_out",
    C_OUT = "c_out",
    D_OUT = "d_out",
    ALIVE = "alive",
    BODY_VITALITY = "body_vitality",
    SHIELD_VITALITY = "shield_vitality",
    ACTIVE_SHIELD_VITALITY = "active_shield_vitality",
    SHIELD_DEPLETED = "shield_depleted",
    CURRENT_SHIELD_DAMAGE = "current_shield_damage",
    RANDOM_CONSTANT = "random_constant",
    VARIANT = "variant",
    COMPASS = "compass",
    POSITION = "position",
    POWER = "power",
    LOCKED = "locked",
    LOOP = "loop",
    CHANGE_IN_POSITION = "change_in_position",
    CHANGE_IN_POWER = "change_in_power",
    DELAY = "delay",
    POSITION_WITH_DIRECTION = "position_with_direction",
    COOLDOWN = "cooldown",
    READY = "ready",
    CAN_BLINK = "can_blink",
    UNIT_OPEN = "unit_open",
    UNIT_CLOSED = "unit_closed",
    AGE = "age",
    DEATH = "death",
    IS_ON = "on",
    ENERGY = "energy",
    ENERGY_BURNED = "energy_burned",
    ENGINE_POWER = "engine_power",
    FAKE_AUDIO_SPEED = "fake_audio_speed",
    TIME_HOURS = "time_hours",
    TIME_MINUTES = "time_minutes",
    TIME_SECONDS = "time_seconds",
    HOLIDAY = "holiday",
}

struct Interner {
    numbers: HashMap<&'static str, u32>,
    names: Vec<&'static str>,
}

static INTERNER: LazyLock<RwLock<Interner>> = LazyLock::new(|| {
    let numbers = (0u32..).zip(BUILT_IN).map(|(number, name)| (*name, number)).collect();
    RwLock::new(Interner { numbers, names: BUILT_IN.to_vec() })
});

impl FunctionName {
    pub fn of(name: &str) -> Self {
        if name.is_empty() {
            return Self::NONE;
        }
        let folded: String = name
            .chars()
            .map(|letter| match letter {
                ' ' | '-' => '_',
                letter => letter.to_ascii_lowercase(),
            })
            .collect();
        if let Some(number) = INTERNER.read().unwrap_or_else(PoisonError::into_inner).numbers.get(folded.as_str()) {
            return Self(*number);
        }
        let mut interner = INTERNER.write().unwrap_or_else(PoisonError::into_inner);
        // Another thread may have been here between the two locks.
        if let Some(number) = interner.numbers.get(folded.as_str()) {
            return Self(*number);
        }
        // Kept for the life of the process: as many as the tags have names.
        let kept: &'static str = Box::leak(folded.into_boxed_str());
        let number = interner.names.len() as u32;
        interner.names.push(kept);
        interner.numbers.insert(kept, number);
        Self(number)
    }

    /// The name, folded.
    pub fn as_str(self) -> &'static str {
        let interner = INTERNER.read().unwrap_or_else(PoisonError::into_inner);
        interner.names.get(self.0 as usize).copied().unwrap_or("")
    }

    pub fn is_none(self) -> bool {
        self == Self::NONE
    }

    /// Its number, to sort a lookup table by.
    pub(super) fn number(self) -> u32 {
        self.0
    }

    /// Which of Halo CE's outputs (`A out` to `D out`) it names, 0 to 3.
    pub(crate) fn halo1_output(self) -> Option<usize> {
        (Self::A_OUT.0..=Self::D_OUT.0).contains(&self.0).then(|| (self.0 - Self::A_OUT.0) as usize)
    }

    /// Halo CE's outputs, `A out` to `D out`.
    pub(crate) const HALO1_OUTPUTS: [Self; 4] = [Self::A_OUT, Self::B_OUT, Self::C_OUT, Self::D_OUT];

    /// What every object answers alike: `""` and `one` 1 and on, `zero` 0
    /// and off.
    pub(crate) fn constant(self) -> Option<FunctionValue> {
        match self {
            Self::NONE | Self::ONE => Some(FunctionValue::ON),
            Self::ZERO => Some(FunctionValue::OFF),
            _ => None,
        }
    }
}

impl Default for FunctionName {
    fn default() -> Self {
        Self::NONE
    }
}

impl fmt::Debug for FunctionName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), formatter)
    }
}

impl fmt::Display for FunctionName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What `object_get_function_value` gives: the value, and whether the function
/// is on. One can be on at 0 and, with `always exports value`, off above it.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FunctionValue {
    pub value: f32,
    pub on: bool,
}

impl FunctionValue {
    pub const ON: Self = Self { value: 1.0, on: true };
    pub const OFF: Self = Self { value: 0.0, on: false };

    /// An export: on above 0.
    pub(crate) fn exported(value: f32) -> Self {
        Self { value, on: value > 0.0 }
    }

    /// The value, 0 while it is off: what an effect's scale and a light read
    /// (`object_get_function_value_simple`, Reach Sapien 0x141080E70). A sound
    /// reads no value instead ([`ObjectFunctionState::sound_value`]).
    pub fn or_zero(self) -> f32 {
        if self.on { self.value } else { 0.0 }
    }
}

/// The functions of one object at one moment, for whatever reads them by name:
/// materials, particles, lights, the HUD.
#[derive(Clone, Copy)]
pub struct FunctionsAt<'a>(Values<'a>);

#[derive(Clone, Copy)]
enum Values<'a> {
    /// These and no others.
    Fixed(&'a [(FunctionName, f32)]),
    /// An object's: the ones somebody watches as its row holds them, any
    /// other worked out when asked.
    Row { watched: &'a [(FunctionName, FunctionValue)], functions: &'a ObjectFunctionState, time: f64 },
}

impl<'a> FunctionsAt<'a> {
    /// No object: every name 0 and off, `NONE` 1 and on. What a level's own
    /// surfaces read: Sapien asks no object for them, so a material there that
    /// names a function holds still at 0.
    pub const EMPTY: FunctionsAt<'static> = FunctionsAt(Values::Fixed(&[]));

    /// `values` and no others, each on above 0.
    pub fn fixed(values: &'a [(FunctionName, f32)]) -> Self {
        Self(Values::Fixed(values))
    }

    /// `functions` at `time`, of which `watched` is already worked out.
    pub(crate) fn of_row(watched: &'a [(FunctionName, FunctionValue)], functions: &'a ObjectFunctionState, time: f64) -> Self {
        Self(Values::Row { watched, functions, time })
    }

    pub fn get(self, name: FunctionName) -> FunctionValue {
        if let Some(constant) = name.constant() {
            return constant;
        }
        match self.0 {
            Values::Fixed(values) => values
                .iter()
                .find(|(held, _)| *held == name)
                .map_or(FunctionValue::OFF, |(_, value)| FunctionValue::exported(*value)),
            Values::Row { watched, functions, time } => watched
                .iter()
                .find(|(held, _)| *held == name)
                .map_or_else(|| functions.value_at(name, time), |(_, value)| *value),
        }
    }
}

impl fmt::Debug for FunctionsAt<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Values::Fixed(values) => formatter.debug_tuple("FunctionsAt").field(&values).finish(),
            Values::Row { watched, time, .. } => {
                formatter.debug_struct("FunctionsAt").field("watched", &watched).field("time", &time).finish()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spellings_of_one_string_id_are_one_name() {
        assert_eq!(FunctionName::of("Shield-Vitality"), FunctionName::SHIELD_VITALITY);
        assert_eq!(FunctionName::of("body vitality"), FunctionName::BODY_VITALITY);
        assert_eq!(FunctionName::of("Some New Name").as_str(), "some_new_name");
        assert_ne!(FunctionName::of("some_name"), FunctionName::of("some_other"));
        assert!(FunctionName::of("").is_none() && !FunctionName::ONE.is_none());
        assert_eq!(format!("{} {:?}", FunctionName::ALIVE, FunctionName::NONE), "alive \"\"");
    }

    #[test]
    fn the_built_in_names_stand_at_their_constants() {
        for (number, name) in (0u32..).zip(BUILT_IN) {
            assert_eq!(FunctionName::of(name), FunctionName(number), "{name}");
        }
        for (slot, name) in ["A out", "B out", "C out", "D out"].into_iter().enumerate() {
            assert_eq!(FunctionName::of(name).halo1_output(), Some(slot));
            assert_eq!(FunctionName::HALO1_OUTPUTS[slot], FunctionName::of(name));
        }
        assert_eq!(FunctionName::ALIVE.halo1_output(), None);
    }

    #[test]
    fn a_fixed_list_answers_its_own_names_alone() {
        let glow = FunctionName::of("glow");
        let dark = FunctionName::of("dark");
        let list = [(glow, 0.5), (dark, 0.0)];
        let values = FunctionsAt::fixed(&list);
        assert_eq!(values.get(glow), FunctionValue { value: 0.5, on: true });
        assert_eq!(values.get(dark), FunctionValue::OFF);
        assert_eq!(values.get(FunctionName::of("other")), FunctionValue::OFF);
        for nothing in [FunctionsAt::EMPTY, values] {
            assert_eq!(nothing.get(FunctionName::NONE), FunctionValue::ON);
            assert_eq!(nothing.get(FunctionName::ZERO), FunctionValue::OFF);
        }
        assert_eq!(FunctionsAt::EMPTY.get(glow), FunctionValue::OFF);
    }

    #[test]
    fn a_function_that_is_off_scales_by_nothing() {
        assert_eq!(FunctionValue { value: 0.7, on: false }.or_zero(), 0.0);
        assert_eq!(FunctionValue { value: 0.7, on: true }.or_zero(), 0.7);
    }
}
