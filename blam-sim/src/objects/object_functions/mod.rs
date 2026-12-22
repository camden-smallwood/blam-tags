//! Object functions from Halo 2 on: what shaders, attachments and effects
//! read by name. Halo 2 and the gen3 games differ only in [`FunctionRules`].
//!
//! An object's `functions` block turns the values its type exports into named
//! outputs. In a preview nothing runs, so the panel sets those inputs, and
//! each starts where an idle object leaves it.

pub mod read;
pub use read::*;
pub mod change_colors;
pub use change_colors::*;
pub mod shield;
pub use shield::*;
pub mod evaluate;
pub mod halo3;
pub mod live;
pub mod rest;
pub mod object_functions_halo1;
pub use halo3::{DeviceRestValues, halo3_rest_inputs, read_gen3_object_functions};
pub use rest::{DEEPEST_REST_PARENT, ObjectRestDefinition, RestStep, read_object_rest_definition, rest_step, rest_value, rest_variant};
#[cfg(any(test, feature = "test-support"))]
pub use halo3::{blink_test_function, halo3_test_functions};

#[cfg(test)]
mod object_functions_halo1_tests;
