//! Tool's `sky_atm_parameters` postprocess (Ares `sky_atm/atmosphere.cpp`,
//! `sky_atm_definitions.h`): the defaults and clamps tool applies to a `skya`
//! tag, and the four β vectors it bakes into every atmosphere setting.
//!
//! Loose kit tags hold zero β vectors in every setting (158 of 158 in the
//! Halo 3 kit); the game reads them as baked and has no code to compute
//! them (the precompute is absent from `halo3.dll`). So a level drawn from
//! loose tags has to run this first.
//!
//! Ported from Halo 3 MCC `tool.exe`:
//! - `c_sky_atm_parameters_postprocess` `0x140A86270`
//! - `c_atmosphere_setting::validate_parameters` `0x140A864D0`
//! - `c_atmosphere_fog_interface::precompute_scattering_coefficients`
//!   `0x140AE6BD0`
//!
//! ODST's tool (`halo3odst_mcc_tool.exe` `0x140AEFDE0`, validate
//! `0x140AF0040`, precompute reached from it) is the same function: every
//! constant, clamp and offset matches.

use blam_tags::math::RealVector3d;
use blam_tags_definitions::sky_atm::sky_atm_definitions::{AtmosphereSettingBlock, OldSoloFogParameters};

use super::atmosphere_tables::{K_N2_1_AMPLITUDES, K_SPECTRUM};
use super::sky_math::SpectralCurve;

/// A `sky_atm_parameters` tag, decoded (the generated name follows the
/// group's oldest struct).
pub type SkyAtmParameters = OldSoloFogParameters;

/// One `atmosphere settings` element.
pub type AtmosphereSetting = AtmosphereSettingBlock;

/// Tool's clamp: below `lo` (or NaN) becomes `lo`, above `hi` becomes `hi`.
fn clamp_tool(v: &mut f32, lo: f32, hi: f32) {
    if *v >= lo {
        if *v > hi {
            *v = hi;
        }
    } else {
        *v = lo;
    }
}

/// A value tool fills when it is (nearly) zero: `|v| < 0.001` becomes `fill`.
fn default_if_zero(v: &mut f32, fill: f32) {
    if v.abs() < 0.001 {
        *v = fill;
    }
}

/// `sky_atm_parameters` postprocess as a cache build runs it (`editing`
/// false): defaults, every setting validated and its β vectors baked, then
/// the root clamps. See [`sky_atm_parameters_postprocess_with`].
pub fn sky_atm_parameters_postprocess(skya: &mut SkyAtmParameters) {
    sky_atm_parameters_postprocess_with(skya, false);
}

/// `c_sky_atm_parameters_postprocess(tag, editing)` (tool `0x140A86270`).
///
/// Always: root `Distance falloff power` 2, `Falloff start distance` 5,
/// `Cluster search radius` 25 and `Transparent sort distance` 100 where
/// `|v| < 0.001`; each setting's `Max Fog Thickness` 65535 where `|v| <
/// 0.001` (what an old-layout setting without the field gets). When not
/// editing, also: each setting's `runtime weight` 0, [`validate_parameters`],
/// [`precompute_scattering_coefficients`]; then the root clamps.
pub fn sky_atm_parameters_postprocess_with(skya: &mut SkyAtmParameters, editing: bool) {
    default_if_zero(&mut skya.distance_falloff_power, 2.0);
    // The generated name of `Falloff start distance` (root +0x24).
    default_if_zero(&mut skya.max_fog_distance, 5.0);
    default_if_zero(skya.cluster_search_radius.get_or_insert(0.0), 25.0);
    default_if_zero(&mut skya.transparent_sort_distance, 100.0);
    for setting in &mut skya.atmosphere_settings {
        default_if_zero(setting.max_fog_thickness.get_or_insert(0.0), 65535.0);
        if !editing {
            setting.runtime_weight = 0.0;
            validate_parameters(setting);
            precompute_scattering_coefficients(setting);
        }
    }
    if editing {
        return;
    }
    clamp_tool(&mut skya.texture_repeat_rate, 0.1, 100.0);
    clamp_tool(&mut skya.distance_between_sheets, 0.1, 10000.0);
    clamp_tool(&mut skya.depth_fade_factor, 0.000_01, 10.0);
    clamp_tool(skya.cluster_search_radius.get_or_insert(0.0), 1.0, 50.0);
    clamp_tool(&mut skya.max_fog_distance, 0.1, 10.0);
    clamp_tool(&mut skya.distance_falloff_power, 0.1, 10.0);
    clamp_tool(&mut skya.transparent_sort_distance, 0.1, 65535.0);
}

/// `c_atmosphere_setting::validate_parameters` (tool `0x140A864D0`), in
/// tool's order.
pub fn validate_parameters(s: &mut AtmosphereSetting) {
    clamp_tool(s.pitch_0_to_90.get_or_insert(0.0), 0.0, 90.0);
    clamp_tool(s.heading_0_to_360.get_or_insert(0.0), 0.0, 360.0);
    let color = s.color.get_or_insert_with(Default::default);
    clamp_tool(&mut color.red, 0.0, 1.0);
    clamp_tool(&mut color.green, 0.0, 1.0);
    clamp_tool(&mut color.blue, 0.0, 1.0);
    clamp_tool(s.intensity.get_or_insert(0.0), 0.0, 65536.0);
    clamp_tool(s.sea_level.get_or_insert(0.0), -65536.0, 65536.0);
    clamp_tool(s.rayleign_height_scale.get_or_insert(0.0), 0.01, 65536.0);
    clamp_tool(s.mie_height_scale.get_or_insert(0.0), 0.01, 65536.0);
    clamp_tool(s.rayleigh_multiplier.get_or_insert(0.0), 0.0, 1000.0);
    clamp_tool(s.mie_multiplier.get_or_insert(0.0), 0.0, 1000.0);
    clamp_tool(s.sun_phase_function.get_or_insert(0.0), 0.0, 0.95);
    clamp_tool(&mut s.distance_bias.0, -65536.0, 65536.0);
    clamp_tool(s.max_fog_thickness.get_or_insert(0.0), 0.1, 65536.0);
    clamp_tool(&mut s.de_saturation, 0.0, 1.0);
    clamp_tool(&mut s.sheet_density, 0.0, 10000.0);
}

/// The β vectors of one setting before multipliers and desaturation: the
/// four spectral curves sampled at R = 650, G = 570, B = 475 nm.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScatteringCurves {
    /// Rayleigh total (`beta_m`).
    pub beta_m: [f32; 3],
    /// Mie total (`beta_p`).
    pub beta_p: [f32; 3],
    /// Rayleigh angular prefix (`beta_m_theta_prefix`).
    pub beta_m_theta_prefix: [f32; 3],
    /// Mie angular prefix (`beta_p_theta_prefix`).
    pub beta_p_theta_prefix: [f32; 3],
}

/// The wavelengths (nm) the red, green and blue channels sample.
pub const CHANNEL_WAVELENGTHS: [f32; 3] = [650.0, 570.0, 475.0];

/// `k_scattering_scale_factor`: the only scale; distances stay world units.
pub const SCATTERING_SCALE_FACTOR: f32 = 1000.0;

/// The setting-independent half of the precompute (tool `0x140AE6BD0`, loop
/// and curve sampling), with tool's folded constants and operation order:
/// per λ = 300, 305, … 800 nm (λ accumulated in `f32`), `λs = λ·1e-9`,
/// `D = λs·N·λs·λs·λs·3` with `N = 2.545e25`;
/// - `b_m = n2_1(λ)·8π³·1.06 / D`
/// - `b_m_ang = n2_1(λ)·2π²·1.06·0.7629 / D`
/// - `b_p = K(λ)·((2π/λs)²·0.434πc)·0.01`
/// - `b_p_ang = ((2π/λs)²·0.217c)·0.01`
///
/// each gathered into a 101-point curve over 300–800 nm and sampled per
/// channel. The `k_25_spectrum` curve tool also builds is never sampled
/// (`V = 4 > 3.9`), so it is left out.
pub fn scattering_curves() -> ScatteringCurves {
    let k_curve = SpectralCurve::new(300.0, 800.0, &K_SPECTRUM);
    let n2_1_curve = SpectralCurve::new(300.0, 800.0, &K_N2_1_AMPLITUDES);
    let mie_size = 0.01f32.powf(1.0);
    let mut b_m = Vec::with_capacity(101);
    let mut b_p = Vec::with_capacity(101);
    let mut b_m_ang = Vec::with_capacity(101);
    let mut b_p_ang = Vec::with_capacity(101);
    let mut lambda = 300.0f32;
    while lambda <= 800.0 {
        let ls = lambda * 1e-9;
        let n2_1 = n2_1_curve.get_value(lambda);
        let denominator = ls * 2.545e25 * ls * ls * ls * 3.0;
        b_m.push(n2_1 * 248.050_23 * 1.06 / denominator);
        let k2 = (6.283_185_5 / ls).powf(2.0);
        let k = k_curve.get_value(lambda);
        b_m_ang.push(n2_1 * 19.739_21 * 1.06 * 0.7629 / denominator);
        b_p.push(k * (k2 * 8.969_495e-17) * mie_size);
        b_p_ang.push(k2 * 1.427_539_5e-17 * mie_size);
        lambda += 5.0;
    }
    let sample = |values: &[f32]| {
        let curve = SpectralCurve::new(300.0, 800.0, values);
        CHANNEL_WAVELENGTHS.map(|l| curve.get_value(l))
    };
    ScatteringCurves { beta_m: sample(&b_m), beta_p: sample(&b_p), beta_m_theta_prefix: sample(&b_m_ang), beta_p_theta_prefix: sample(&b_p_ang) }
}

/// `v·(1 − s) + mean(v)·s`, tool's arithmetic.
fn desaturate(v: &mut [f32; 3], s: f32) {
    let mean = (v[0] + v[1] + v[2]) / 3.0 * s;
    for c in v.iter_mut() {
        *c = (1.0 - s) * *c + mean;
    }
}

fn vector(v: [f32; 3]) -> RealVector3d {
    RealVector3d { i: v[0], j: v[1], k: v[2] }
}

/// `c_atmosphere_fog_interface::precompute_scattering_coefficients` (tool
/// `0x140AE6BD0`): each channel of [`scattering_curves`] × the setting's
/// multiplier (`Rayleigh Multiplier` for the `_m` vectors, `Mie Multiplier`
/// for the `_p` ones) × 1000; then, when `De-saturation > 0`, each vector
/// moves toward its mean by that fraction.
pub fn precompute_scattering_coefficients(s: &mut AtmosphereSetting) {
    let curves = scattering_curves();
    let rayleigh = s.rayleigh_multiplier.unwrap_or(0.0);
    let mie = s.mie_multiplier.unwrap_or(0.0);
    let scale = |v: [f32; 3], m: f32| v.map(|c| c * m * SCATTERING_SCALE_FACTOR);
    let mut beta_p = scale(curves.beta_p, mie);
    let mut beta_p_theta = scale(curves.beta_p_theta_prefix, mie);
    let mut beta_m = scale(curves.beta_m, rayleigh);
    let mut beta_m_theta = scale(curves.beta_m_theta_prefix, rayleigh);
    let desaturation = s.de_saturation;
    if desaturation > 0.0 {
        desaturate(&mut beta_p, desaturation);
        desaturate(&mut beta_m, desaturation);
        desaturate(&mut beta_p_theta, desaturation);
        desaturate(&mut beta_m_theta, desaturation);
    }
    s.beta_m = Some(vector(beta_m));
    s.beta_p = Some(vector(beta_p));
    s.beta_m_theta_prefix = Some(vector(beta_m_theta));
    s.beta_p_theta_prefix = Some(vector(beta_p_theta));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference numbers of a double-precision Python port of the Ares
    /// function (multipliers 1, no desaturation; research 1-h3 D.3.1). An
    /// `f32` port agrees to a few parts in 10⁵.
    #[test]
    fn curves_match_the_reference_port() {
        let c = scattering_curves();
        let reference = [
            (c.beta_m, [0.005_893_21, 0.010_048_5, 0.021_172_1]),
            (c.beta_p, [0.057_372_8, 0.073_978_9, 0.105_115]),
            (c.beta_m_theta_prefix, [0.000_357_774, 0.000_610_042, 0.001_285_35]),
            (c.beta_p_theta_prefix, [0.013_338_9, 0.017_346, 0.024_978_2]),
        ];
        for (got, want) in reference {
            for (g, w) in got.iter().zip(want) {
                let g = g * SCATTERING_SCALE_FACTOR;
                assert!(((g - w) / w).abs() < 2e-4, "{g} vs {w}");
            }
        }
    }

    #[test]
    fn clamp_takes_nan_to_the_low_end() {
        let mut v = f32::NAN;
        clamp_tool(&mut v, 0.1, 10.0);
        assert_eq!(v, 0.1);
        let mut v = 11.0;
        clamp_tool(&mut v, 0.1, 10.0);
        assert_eq!(v, 10.0);
    }
}
