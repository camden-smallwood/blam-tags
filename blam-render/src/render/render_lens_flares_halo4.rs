//! The transition table and reflection feedback shared by later flares.

use std::sync::LazyLock;

use blam_sim::effects::lens_flares::{FlareMath, LensFlareDefinition};
use blam_tags::math::periodic_functions::transition_function_evaluate;

pub(crate) const TRANSITION_WIDTH: usize = 1024;
pub(crate) const TRANSITION_ROWS: u8 = 7;

/// The table uses the authored curve values at its knots; the counter
/// interpolates the same row with the game's index and fractional part.
pub(crate) static TRANSITIONS: LazyLock<Vec<f32>> = LazyLock::new(|| {
    (1..=TRANSITION_ROWS).flat_map(|function| {
        (0..TRANSITION_WIDTH).map(move |sample| transition_function_evaluate(function, sample as f32 / (TRANSITION_WIDTH - 1) as f32))
    }).collect()
});

/// Reflection `index` consumes the opacity of the preceding reflection, or
/// applies the curve once to the original count if feedback is disabled.
pub(super) fn transition_steps(lens: &LensFlareDefinition, index: usize) -> u32 {
    if lens.rules.math != FlareMath::Later || lens.falloff == 0 {
        0
    } else if lens.flags.no_opacity_feedback {
        1
    } else {
        (index as u32 + 1) * lens.rules.transitions
    }
}
