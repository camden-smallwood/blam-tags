//! Halo CE's periodic functions: the tables the game builds once and evaluates by name.

use crate::math::random_math_halo1::CeRandom;
use crate::tag_files::tag_options_halo1::CeOption;
use crate::tag_files::tag_options_halo1::PeriodicFunction;
use std::sync::LazyLock;

/// `periodic_functions_initialize`'s seed: every table comes out the same.
pub const PERIODIC_SEED: u32 = 0x20F3_F660;

pub const PERIODIC_SAMPLES: usize = 1024;

/// Cycles each table holds, of which `periodic_function_evaluate` steps
/// `PERIODIC_RATE` samples a period: the game's periods run long by this.
pub const PERIODIC_CYCLES: f32 = 28.0;

pub const PERIODIC_RATE: f64 = 25.6;

pub const PERIODIC_SLIDES: [PeriodicFunction; 2] =
    [PeriodicFunction::Slide, PeriodicFunction::SlideVariablePeriod];

/// `periodic_function_build_variable_period_x_table`.
pub fn variable_period_table(random: &mut CeRandom) -> Vec<f32> {
    let mut table = Vec::with_capacity(PERIODIC_SAMPLES);
    let mut total = 0.0;
    for index in 0..PERIODIC_SAMPLES {
        table.push(total);
        let index = index as f32;
        let first = random.next();
        let wave_a = (index * 0.025_157_286).cos() + 1.0;
        let scale_a = random.next();
        let wave_b = (index * 0.031_293_21).cos() + 1.0;
        let scale_b = random.next();
        let wave_c = (index * 0.044_792_242).cos() + 1.0;
        let scale_c = random.next();
        total += (first + 1.0) * 0.25 + wave_a * scale_a + scale_c * wave_c + wave_b * scale_b;
    }
    table.iter().map(|value| value / total).collect()
}

/// `periodic_function_build_table`.
pub fn periodic_table(function: PeriodicFunction, random: &mut CeRandom) -> Vec<u8> {
    use std::f32::consts::{PI, TAU};
    let x_table = variable_period_table(random);
    let wave = |x: f32| {
        let x = x.fract();
        if x < 0.5 {
            x * 2.0
        } else {
            1.0 - (x - 0.5) * 2.0
        }
    };
    let values: Vec<f32> = x_table
        .iter()
        .enumerate()
        .map(|(index, varied)| {
            let steady = index as f32 * (PERIODIC_CYCLES / PERIODIC_SAMPLES as f32);
            let varied = varied * PERIODIC_CYCLES;
            match function {
                PeriodicFunction::One => 1.0,
                PeriodicFunction::Zero => 0.0,
                PeriodicFunction::Cosine => (steady * TAU).cos(),
                PeriodicFunction::CosineVariablePeriod => (varied * TAU).cos(),
                PeriodicFunction::DiagonalWave => wave(steady),
                PeriodicFunction::DiagonalWaveVariablePeriod => wave(varied),
                PeriodicFunction::Slide => steady.fract(),
                PeriodicFunction::SlideVariablePeriod => varied.fract(),
                PeriodicFunction::Noise => random.next(),
                // Jitter takes wander's path through the game's table builder.
                PeriodicFunction::Jitter | PeriodicFunction::Wander => {
                    ((steady * 43.9823).cos() * (steady * PI / 2.0).sin()
                        + (steady * 25.132_742).cos() * (steady * 0.897_597_9).cos())
                        * 0.5
                        + (steady * PI).sin() * (steady * TAU).cos()
                }
                PeriodicFunction::Spark => varied.fract() * varied.fract(),
            }
        })
        .collect();
    let lowest = values.iter().copied().fold(f32::MAX, f32::min);
    let highest = values.iter().copied().fold(f32::MIN, f32::max);
    let range = if PERIODIC_SLIDES.contains(&function) {
        0.0
    } else {
        highest - lowest
    };
    values
        .iter()
        .map(|value| {
            let value = if range != 0.0 {
                (value - lowest) / range
            } else {
                *value
            };
            (value * 255.0).clamp(0.0, 255.0) as u8
        })
        .collect()
}

pub static PERIODIC_TABLES: LazyLock<Vec<Vec<u8>>> = LazyLock::new(|| {
    let mut random = CeRandom::seeded(PERIODIC_SEED);
    PeriodicFunction::NAMED
        .iter()
        .map(|(function, _)| periodic_table(*function, &mut random))
        .collect()
});

/// `periodic_function_evaluate` (0x5BDF40) at `time`, counted in the function's
/// own periods: `time × 25.6`, `& 0x3FF`, so it comes around after 40 of them.
///
/// Worked out in `f64`: the game hands it `(ticks + the part of the tick gone
/// by) / 30` as a double that never wraps (0x5053B0), over the period, with the
/// phase added. Give it that quotient made in `f64` from the world clock, for in
/// `f32` a level that has run for hours would move in steps.
pub fn periodic_evaluate(function: PeriodicFunction, time: impl Into<f64>) -> f32 {
    if function == PeriodicFunction::One {
        return 1.0;
    }
    let table = &PERIODIC_TABLES[function.number()];
    let position = time.into() * PERIODIC_RATE;
    // A period of 0 stands at the first entry.
    let position = if position.is_finite() { position } else { 0.0 };
    let whole = position.floor();
    let blend = (position - whole) as f32;
    let index = whole as i64 as usize & (PERIODIC_SAMPLES - 1);
    let low = f32::from(table[index]) / 255.0;
    let mut high = f32::from(table[(index + 1) & (PERIODIC_SAMPLES - 1)]) / 255.0;
    if !PERIODIC_SLIDES.contains(&function) {
        return low + (high - low) * blend;
    }
    if low > 0.75 && high < 0.25 {
        high += 1.0;
    }
    let value = low + (high - low) * blend;
    if value > 1.0 { value - 1.0 } else { value }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Late in a level a wave still moves between two frames, as it does at the
    /// start, and it comes around after 40 periods.
    #[test]
    fn a_wave_moves_as_finely_late_as_early() {
        for function in [PeriodicFunction::Cosine, PeriodicFunction::Slide, PeriodicFunction::Wander] {
            for step in 0..400 {
                let early = f64::from(step) / 97.0;
                let late = early + 40.0 * 25_000.0;
                let (a, b) = (periodic_evaluate(function, early), periodic_evaluate(function, late));
                assert!((a - b).abs() < 1e-4, "{early}: {a} and {b}");
            }
        }
        assert_eq!(periodic_evaluate(PeriodicFunction::One, 3.0), 1.0);
        assert!(periodic_evaluate(PeriodicFunction::Cosine, f32::INFINITY).is_finite());
    }

    /// `one` and `zero` hold, a cosine starts at its peak and a slide at
    /// nothing, and every table stays inside 0 to 1, a slide's wrap too.
    #[test]
    fn periodic_functions_keep_their_shape_and_range() {
        assert_eq!(periodic_evaluate(PeriodicFunction::One, 0.3), 1.0);
        assert_eq!(periodic_evaluate(PeriodicFunction::Zero, 0.3), 0.0);
        assert!(periodic_evaluate(PeriodicFunction::Cosine, 0.0) > 0.99);
        assert!(periodic_evaluate(PeriodicFunction::Slide, 0.0) < 0.01);
        for (function, _) in &PeriodicFunction::NAMED[2..] {
            for step in 0..4096 {
                let value = periodic_evaluate(*function, f64::from(step) * 0.037);
                assert!((0.0..=1.0).contains(&value), "{function:?} gave {value}");
            }
        }
    }
}
