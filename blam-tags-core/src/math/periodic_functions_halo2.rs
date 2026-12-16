//! Halo 2's periodic and transition functions (MCC tool,
//! `function_definitions.cpp`): Halo 3's byte tables
//! ([`super::periodic_functions`]), read with Halo 2's own index arithmetic,
//! which truncates where Halo 3's rounds (ida_q_halo3_odst.md).

use super::periodic_functions::{lut, LUT_LEN, PERIODIC_BASE, PERIODIC_ROWS, PERIODIC_SLIDE, PERIODIC_SLIDE_VARIABLE_PERIOD, TRANSITION_ROWS};
use super::real_math::saturate;

/// MCC `transition_function_evaluate` (0x80CC70). The table rows match the
/// H3+ ones byte for byte; the index arithmetic differs (it truncates).
pub fn transition_function_evaluate(index: u8, value: f32) -> f32 {
    let x = saturate(value);
    if index == 0 {
        return x;
    }
    let base = (index.min(TRANSITION_ROWS as u8) as usize - 1) * LUT_LEN;
    let scaled = x * 1023.0;
    let frac = scaled % 1.0;
    let i = ((scaled as f64 - 0.1) as f32) as i32 as usize;
    let mut v = lut(base, i);
    if i != LUT_LEN - 1 {
        v = v * (1.0 - frac) + lut(base, i + 1) * frac;
    }
    saturate(v)
}

/// MCC `periodic_function_evaluate` (0x80CAE0).
pub fn periodic_function_evaluate(index: u8, value: f32) -> f32 {
    if index == 0 {
        return 1.0;
    }
    let base = PERIODIC_BASE + (index.min(PERIODIC_ROWS as u8) as usize - 1) * LUT_LEN;
    let scaled = (value * 36.571_43) % 1024.0;
    let frac = scaled % 1.0;
    let i = ((scaled - frac) as i32 & 0x3FF) as usize;
    let a = lut(base, i);
    let mut b = lut(base, (i + 1) & 0x3FF);
    if !matches!(index, PERIODIC_SLIDE | PERIODIC_SLIDE_VARIABLE_PERIOD) {
        return (1.0 - frac) * a + b * frac;
    }
    if a > 0.75 && b < 0.25 {
        b += 1.0;
    }
    let v = (1.0 - frac) * a + b * frac;
    if v > 1.0 { v - 1.0 } else { v }
}
