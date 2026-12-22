//! Object functions: what shaders, attachments, effects and sounds read of an
//! object by name.
//!
//! An object's `functions` block turns the values its type exports into
//! outputs. [`ObjectFunctions`] is that block of one definition,
//! [`FunctionInputs`] the numbers one object feeds it, and
//! [`ObjectFunctionState`] both together, to be asked at any time. The games
//! differ in the order in which they look for a name ([`evaluate`]), in what
//! their types export ([`halo3`]) and, before Halo 2, in having no names at
//! all ([`object_functions_halo1`]).

pub mod evaluate;
pub mod halo3;
pub mod names;
pub mod object_functions_halo1;
pub mod read;
pub mod shield;
pub mod state;

pub use halo3::{DamageExports, TypeExports};
#[cfg(any(test, feature = "test-support"))]
pub use halo3::{blink_test_function, halo3_test_functions};
pub use names::{FunctionName, FunctionValue, FunctionsAt};
pub use object_functions_halo1::{CeFunctionSource, CeObjectFunction, CeObjectFunctions};
pub use read::{
    FunctionFlags, FunctionInputs, FunctionSwitch, NamedObjectFunctions, ObjectFunction, ObjectFunctions, WallClock,
};
pub use shield::{ObjectShieldRules, ShieldEvent, ShieldModel, ShieldPlay, ShieldRules, ShieldState};
pub use state::{FunctionDriver, ObjectFunctionState, OnSpan, TurningGear};
