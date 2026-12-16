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

use crate::render::camera_fx_settings::parameter_flag;
use crate::structures::cluster_partitions::structure_clusters_in_sphere;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::visibility::visibility_collection::{Portal, PortalGraph};
use blam_tags::math::RealPoint3d;

/// `log2(e)`, which the constants carry (`k_log2_e`).
pub const LOG2_E: f32 = std::f32::consts::LOG2_E;

/// One `atmosphere settings` element, the fields the constants read.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AtmosphereValues {
    pub enabled: bool,
    pub override_sun: bool,
    pub patchy_fog: bool,
    /// Degrees from straight up.
    pub pitch: f32,
    pub heading: f32,
    pub color: [f32; 3],
    pub intensity: f32,
    pub sea_level: f32,
    pub rayleigh_height: f32,
    pub mie_height: f32,
    pub sun_phase: f32,
    pub distance_bias: f32,
    pub max_fog_thickness: f32,
    pub beta_m: [f32; 3],
    pub beta_p: [f32; 3],
    pub beta_m_theta: [f32; 3],
    pub beta_p_theta: [f32; 3],
    pub sheet_density: f32,
    pub full_intensity_height: f32,
    pub half_intensity_height: f32,
    pub wind_direction: [f32; 3],
}

fn vec3(v: &blam_tags::math::RealVector3d) -> [f32; 3] {
    [v.i, v.j, v.k]
}

impl AtmosphereValues {
    /// From a setting already through the postprocess.
    pub fn from_setting(s: &AtmosphereSetting) -> Self {
        let color = s.color.as_ref().map_or([1.0; 3], |c| [c.red, c.green, c.blue]);
        Self {
            enabled: parameter_flag(&s.flags, "Enable Atmosphere"),
            override_sun: parameter_flag(&s.flags, "Override Real Sun Values"),
            patchy_fog: parameter_flag(&s.flags, "Patchy Fog"),
            pitch: s.pitch_0_to_90.unwrap_or(0.0),
            heading: s.heading_0_to_360.unwrap_or(0.0),
            color,
            intensity: s.intensity.unwrap_or(0.0),
            sea_level: s.sea_level.unwrap_or(0.0),
            rayleigh_height: s.rayleign_height_scale.unwrap_or(0.0),
            mie_height: s.mie_height_scale.unwrap_or(0.0),
            sun_phase: s.sun_phase_function.unwrap_or(0.0),
            distance_bias: s.distance_bias.0,
            max_fog_thickness: s.max_fog_thickness.unwrap_or(0.0),
            beta_m: s.beta_m.as_ref().map_or([0.0; 3], vec3),
            beta_p: s.beta_p.as_ref().map_or([0.0; 3], vec3),
            beta_m_theta: s.beta_m_theta_prefix.as_ref().map_or([0.0; 3], vec3),
            beta_p_theta: s.beta_p_theta_prefix.as_ref().map_or([0.0; 3], vec3),
            sheet_density: s.sheet_density,
            full_intensity_height: s.full_intensity_height,
            half_intensity_height: s.half_intensity_height,
            wind_direction: vec3(&s.wind_direction),
        }
    }
}

/// A level's `sky_atm_parameters`, the root fields the weights read and
/// every setting.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LevelAtmosphere {
    /// `Cluster search radius` (R).
    pub search_radius: f32,
    /// `Falloff start distance` (F; the generated name is `max_fog_distance`).
    pub falloff_start: f32,
    /// `Distance falloff power` (P).
    pub falloff_power: f32,
    pub lock_effects_to_nearest_cluster: bool,
    pub settings: Vec<AtmosphereValues>,
}

impl LevelAtmosphere {
    /// From a tag already through `sky_atm_parameters_postprocess`.
    pub fn from_tag(skya: &SkyAtmParameters) -> Self {
        Self {
            search_radius: skya.cluster_search_radius.unwrap_or(25.0),
            falloff_start: skya.max_fog_distance,
            falloff_power: skya.distance_falloff_power,
            lock_effects_to_nearest_cluster: skya.flags.as_ref().is_some_and(|f| parameter_flag(f, "Lock Effects To Nearest Cluster")),
            settings: skya.atmosphere_settings.iter().map(AtmosphereValues::from_setting).collect(),
        }
    }

    /// `get_atmosphere_setting`: a cluster's setting from its palette
    /// entry's `Atmosphere Setting Index` (`None` = the cluster's index is
    /// NONE, which takes `settings[0]`); past the block, none.
    #[cfg(any(test, feature = "test-support"))]
    pub fn setting_for(&self, palette_setting: Option<usize>) -> Option<usize> {
        let index = palette_setting.unwrap_or(0);
        (index < self.settings.len()).then_some(index)
    }
}

/// `compute_single_cluster_weight(d, F, P, R)`.
pub fn single_cluster_weight(distance: f32, falloff_start: f32, power: f32, radius: f32) -> f32 {
    if radius <= falloff_start {
        return 1.0;
    }
    ((radius - distance) / (radius - falloff_start)).clamp(0.0, 1.0).powf(power)
}

/// The per-setting weights of `compute_cluster_weights`' blended path for
/// clusters found around the camera, each `(its setting, its distance)`: a
/// cluster without a setting still counts toward the total.
pub fn cluster_weights(atmosphere: &LevelAtmosphere, clusters: &[(Option<usize>, f32)]) -> Vec<f32> {
    let mut weights = vec![0.0; atmosphere.settings.len()];
    let w: Vec<f32> = clusters
        .iter()
        .map(|&(_, d)| single_cluster_weight(d, atmosphere.falloff_start, atmosphere.falloff_power, atmosphere.search_radius))
        .collect();
    let total: f32 = w.iter().sum();
    if total <= 0.0 {
        return weights;
    }
    for (&(setting, _), wi) in clusters.iter().zip(&w) {
        if let Some(slot) = setting.and_then(|s| weights.get_mut(s)) {
            *slot += wi / total;
        }
    }
    weights
}

/// The most clusters `compute_cluster_weights` gathers.
pub const MAX_BLENDED_CLUSTERS: usize = 100;

/// `structure_distance_to_portal`: the distance from `p` to the portal's
/// disc (its centroid, plane normal and bounding radius): across the plane
/// inside the radius, else to the disc's rim.
pub fn distance_to_portal(portal: &Portal, p: [f32; 3]) -> f32 {
    let n = [portal.plane.i, portal.plane.j, portal.plane.k];
    let c = [portal.centroid.x, portal.centroid.y, portal.centroid.z];
    let v: [f32; 3] = std::array::from_fn(|i| p[i] - c[i]);
    let along = v[0] * n[0] + v[1] * n[1] + v[2] * n[2];
    let across: [f32; 3] = std::array::from_fn(|i| v[i] - n[i] * along);
    let across_sq = across[0] * across[0] + across[1] * across[1] + across[2] * across[2];
    if across_sq <= portal.radius * portal.radius {
        along.abs()
    } else {
        let rim = across_sq.sqrt() - portal.radius;
        (along * along + rim * rim).sqrt()
    }
}

/// `structure_distance_to_closest_portal`: the least over the cluster's
/// portals (`f32::MAX` with none).
fn distance_to_closest_portal(g: &PortalGraph, cluster: ClusterReference, p: [f32; 3]) -> f32 {
    let Some(bsp) = g.bsp(cluster.bsp) else { return f32::MAX };
    let Some(k) = bsp.clusters.get(usize::from(cluster.cluster)) else { return f32::MAX };
    k.portals.iter().filter_map(|&i| bsp.portals.get(usize::from(i))).map(|portal| distance_to_portal(portal, p)).fold(f32::MAX, f32::min)
}

/// `structure_compute_cluster_distances`: each cluster's distance from `p`
/// (0 for `start`), a seam-connected set taking its least, shared by every
/// member listed after the first.
pub fn cluster_distances(g: &PortalGraph, start: ClusterReference, p: [f32; 3], clusters: &[ClusterReference]) -> Vec<f32> {
    let mut class: std::collections::HashMap<ClusterReference, usize> = std::collections::HashMap::new();
    let mut out = vec![0.0f32; clusters.len()];
    for (index, &cluster) in clusters.iter().enumerate() {
        if let Some(&first) = class.get(&cluster) {
            out[index] = out[first];
            continue;
        }
        // `structure_find_closest_cluster_distance_by_seams`: marks the set
        // from this cluster, each member's own distance, the least kept.
        let mut least = f32::MAX;
        let mut stack = vec![cluster];
        class.insert(cluster, index);
        while let Some(c) = stack.pop() {
            let d = if c == start { 0.0 } else { distance_to_closest_portal(g, c, p) };
            least = least.min(d);
            for next in g.seams.connected_cluster_references(c, false) {
                if let std::collections::hash_map::Entry::Vacant(slot) = class.entry(next) {
                    slot.insert(index);
                    stack.push(next);
                }
            }
        }
        out[index] = least;
    }
    out
}

/// The clusters `compute_cluster_weights` blends from `start` with the eye
/// at `eye`, each with its distance.
pub fn clusters_around(g: &PortalGraph, start: ClusterReference, eye: [f32; 3], search_radius: f32) -> Vec<(ClusterReference, f32)> {
    let centre = RealPoint3d { x: eye[0], y: eye[1], z: eye[2] };
    let clusters = structure_clusters_in_sphere(g, start, centre, (search_radius * 3.0).max(20.0), MAX_BLENDED_CLUSTERS);
    let distances = cluster_distances(g, start, eye, &clusters);
    clusters.into_iter().zip(distances).collect()
}

/// The sun a setting blends in: `(intensity rgb, direction toward the sun)`.
pub fn sun_parameters(setting: &AtmosphereValues, sky_sun: Option<([f32; 3], [f32; 3])>) -> ([f32; 3], [f32; 3]) {
    if setting.override_sun {
        let (theta, phi) = (setting.pitch.to_radians(), setting.heading.to_radians());
        let direction = [theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos()];
        return (override_sun_color(setting.color, setting.intensity), direction);
    }
    sky_sun.unwrap_or(([1.0; 3], [0.0, 0.0, -1.0]))
}

/// `Color` → CIE XYZ → xyY, Y replaced by `Intensity`, back to RGB
/// (`sky_math.inl:22-93`).
pub fn override_sun_color(rgb: [f32; 3], intensity: f32) -> [f32; 3] {
    let [r, g, b] = rgb;
    let x = 0.412_424 * r + 0.357_579 * g + 0.180_464 * b;
    let y = 0.212_656 * r + 0.715_158 * g + 0.072_185_6 * b;
    let z = 0.019_332_4 * r + 0.119_193 * g + 0.950_444 * b;
    let sum = x + y + z;
    let (cx, cy) = if sum != 0.0 { (x / sum, y / sum) } else { (0.0, 0.0) };
    let big_y = intensity;
    let (bx, bz) = if cy != 0.0 { (cx * big_y / cy, (1.0 - cx - cy) * big_y / cy) } else { (0.0, 0.0) };
    let by = if cy != 0.0 { big_y } else { 0.0 };
    [
        3.240_479 * bx - 1.537_15 * by - 0.498_535 * bz,
        -0.969_256 * bx + 1.875_991 * by + 0.041_556 * bz,
        0.055_648 * bx - 0.204_043 * by + 1.057_311 * bz,
    ]
}

/// `s_weighted_atmosphere_parameters` (`atmosphere.h:22-42`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WeightedAtmosphere {
    pub enabled: bool,
    pub sun_intensity: [f32; 3],
    pub sun_direction: [f32; 3],
    pub distance_bias: f32,
    pub max_fog_thickness: f32,
    pub beta_m: [f32; 3],
    pub beta_p: [f32; 3],
    pub beta_m_angular: [f32; 3],
    pub beta_p_angular: [f32; 3],
    pub heyey_greenstein: f32,
    pub reference_datum_plane: f32,
    pub mie_height: f32,
    pub rayleigh_height: f32,
    pub patchy_fog_density: f32,
    pub full_intensity_height: f32,
    pub half_intensity_height: f32,
    pub wind_direction: [f32; 3],
}

/// `accumulate_atmosphere_settings` over `weights` (one per setting); the
/// sun of every setting comes from the camera BSP's sky (`sky_sun`).
pub fn accumulate(atmosphere: &LevelAtmosphere, weights: &[f32], sky_sun: Option<([f32; 3], [f32; 3])>) -> WeightedAtmosphere {
    let mut p = WeightedAtmosphere::default();
    let add3 = |to: &mut [f32; 3], v: [f32; 3], w: f32| to.iter_mut().zip(v).for_each(|(a, b)| *a += w * b);
    for (s, &w) in atmosphere.settings.iter().zip(weights) {
        if !s.enabled {
            continue;
        }
        if w > 0.0 {
            p.enabled = true;
        }
        let (intensity, direction) = sun_parameters(s, sky_sun);
        add3(&mut p.sun_intensity, intensity, w);
        add3(&mut p.sun_direction, direction, w);
        p.distance_bias += w * s.distance_bias;
        p.max_fog_thickness += w * s.max_fog_thickness;
        add3(&mut p.beta_m, s.beta_m, w);
        add3(&mut p.beta_p, s.beta_p, w);
        add3(&mut p.beta_m_angular, s.beta_m_theta, w);
        add3(&mut p.beta_p_angular, s.beta_p_theta, w);
        p.heyey_greenstein += w * s.sun_phase;
        p.reference_datum_plane += w * s.sea_level;
        p.mie_height += w * s.mie_height;
        p.rayleigh_height += w * s.rayleigh_height;
        if s.patchy_fog {
            p.patchy_fog_density += w * s.sheet_density;
            p.full_intensity_height += w * s.full_intensity_height;
            p.half_intensity_height += w * s.half_intensity_height;
            add3(&mut p.wind_direction, s.wind_direction, w);
        }
    }
    p
}

/// The seven constants: `v_atmosphere_constant_0..5` then `_extra`.
pub type AtmosphereConstants = [[f32; 4]; 7];

/// What `disable_atmosphere` leaves: `v_atmosphere_constant_1 = −1`, the
/// rest as they were (zero here).
pub const DISABLED: AtmosphereConstants = {
    let mut c = [[0.0; 4]; 7];
    c[1] = [-1.0; 4];
    c
};

/// `set_constant(parameters, vs = true)`.
pub fn atmosphere_constants(p: &WeightedAtmosphere) -> AtmosphereConstants {
    if !p.enabled {
        return DISABLED;
    }
    let length = p.sun_direction.iter().map(|v| v * v).sum::<f32>().sqrt();
    let sun = if length > 1e-6 { p.sun_direction.map(|v| v / length) } else { [0.0, 0.0, -1.0] };
    let sums: [f32; 3] = std::array::from_fn(|i| p.beta_m[i] + p.beta_p[i]);
    let over = if sums.iter().all(|s| *s > 0.0001) { std::array::from_fn(|i| p.sun_intensity[i] / sums[i]) } else { [0.0; 3] };
    let g = p.heyey_greenstein;
    let v4 = |v: [f32; 3], w: f32| [v[0], v[1], v[2], w];
    [
        v4(sun, p.distance_bias),
        v4(over, p.max_fog_thickness.max(0.1)),
        v4(p.beta_m.map(|b| b * LOG2_E), g + 1.0),
        v4(p.beta_p.map(|b| b * LOG2_E), p.reference_datum_plane),
        v4(p.beta_m_angular, p.mie_height),
        v4(p.beta_p_angular.map(|b| b * (1.0 - g * g)), p.rayleigh_height),
        [2.0 * g; 4],
    ]
}

/// One setting alone at weight 1: a render method's `use custom setting`
/// (`set_atmosphere_constants_by_index`, D.3.4); past the block, disabled.
pub fn custom_constants(atmosphere: &LevelAtmosphere, index: i32, sky_sun: Option<([f32; 3], [f32; 3])>) -> AtmosphereConstants {
    let Some(index) = usize::try_from(index).ok().filter(|i| *i < atmosphere.settings.len()) else {
        return DISABLED;
    };
    let mut weights = vec![0.0; atmosphere.settings.len()];
    weights[index] = 1.0;
    atmosphere_constants(&accumulate(atmosphere, &weights, sky_sun))
}

/// The view's constants with the camera in `cluster_setting`'s cluster
/// (its palette's setting, `None` for NONE).
#[cfg(any(test, feature = "test-support"))]
pub fn view_constants(atmosphere: &LevelAtmosphere, cluster_setting: Option<usize>, sky_sun: Option<([f32; 3], [f32; 3])>) -> AtmosphereConstants {
    let setting = atmosphere.setting_for(cluster_setting);
    let weights = cluster_weights(atmosphere, &[(setting, 0.0)]);
    atmosphere_constants(&accumulate(atmosphere, &weights, sky_sun))
}

/// `compute_scattering(eye, point)` from the constants, as the vertex
/// shaders evaluate it: `(extinction, inscatter)`.
pub fn compute_scattering(c: &AtmosphereConstants, eye: [f32; 3], point: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    if c[1][3] < 0.0 {
        return ([1.0; 3], [0.0; 3]);
    }
    let sun = [c[0][0], c[0][1], c[0][2]];
    let v: [f32; 3] = std::array::from_fn(|i| eye[i] - point[i]);
    let d = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    let cos = -(v[0] * sun[0] + v[1] * sun[1] + v[2] * sun[2]) / d;
    let dist = (d + c[0][3]).max(0.0).min(c[1][3]);
    let sea = c[3][3];
    let (hm, hr) = (c[4][3], c[5][3]);
    let he = (eye[2] - sea).max(0.0);
    let hp = (point[2] - sea).max(0.0);
    let delta = he - hp;
    let (s_m, s_r) = if delta * delta > 0.001 {
        (
            -((-he / hm).exp() - (-hp / hm).exp()) * dist * hm / delta,
            -((-he / hr).exp() - (-hp / hr).exp()) * dist * hr / delta,
        )
    } else {
        ((-he / hm).exp() * dist, (-he / hr).exp() * dist)
    };
    let g_plus_one = c[2][3];
    let g2 = c[6][0];
    let extinction: [f32; 3] = std::array::from_fn(|i| (-(c[2][i] / LOG2_E * s_r + c[3][i] / LOG2_E * s_m)).exp());
    let inscatter = std::array::from_fn(|i| {
        let phase = c[4][i] * (1.0 + cos * cos) + c[5][i] * (g_plus_one - g2 * cos).max(1e-6).powf(-1.5);
        c[1][i] * phase * (1.0 - extinction[i])
    });
    (extinction, inscatter)
}

#[cfg(any(test, feature = "test-support"))]
use std::collections::HashMap;

#[cfg(any(test, feature = "test-support"))]
use crate::objects::object_placement::ObjectType;
#[cfg(any(test, feature = "test-support"))]
use crate::scenario::scenario_constants::BspMask;
#[cfg(any(test, feature = "test-support"))]
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::TagRef;
#[cfg(any(test, feature = "test-support"))]
use crate::tag_files::BackendTags;
use blam_tags::TagStruct;
#[cfg(any(test, feature = "test-support"))]
use blam_tags::math::RealEulerAngles3d;

/// A tag reference field as a [`TagRef`] (the group's name from its tag).
fn tag_ref(s: &TagStruct<'_>, name: &str) -> Option<TagRef> {
    let (group, path) = s.read_tag_ref_with_group(name)?;
    if path.is_empty() {
        return None;
    }
    let group = blam_tags::paths::group_tag_to_extension(group).unwrap_or_default();
    Some(TagRef { group: group.to_owned(), path })
}

// ---------------------------------------------------------------- effect scenery

/// What an attachment of an effect scenery starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg(any(test, feature = "test-support"))]
pub enum AttachmentKind {
    Effect,
    Light,
    LensFlare,
    LoopingSound,
    Other,
}

#[cfg(any(test, feature = "test-support"))]
impl AttachmentKind {
    #[cfg(any(test, feature = "test-support"))]
    fn of(group: &str) -> Self {
        match group {
            "effect" => Self::Effect,
            "light" => Self::Light,
            "lens_flare" => Self::LensFlare,
            "sound_looping" => Self::LoopingSound,
            _ => Self::Other,
        }
    }
}

/// One attachment an effect scenery object starts at load.
#[derive(Debug, Clone, PartialEq)]
#[cfg(any(test, feature = "test-support"))]
pub struct SceneryAttachment {
    /// The object's index in `Level::objects`.
    pub object: u32,
    pub kind: AttachmentKind,
    pub tag: TagRef,
    /// The marker it is attached at (empty: the object's origin).
    pub marker: String,
    /// The object's placement.
    pub position: [f32; 3],
    pub rotation: RealEulerAngles3d,
    pub scale: f32,
}

/// Effect scenery's attachments, and what could not be read.
#[derive(Debug, Clone, Default)]
#[cfg(any(test, feature = "test-support"))]
pub struct EffectScenery {
    pub attachments: Vec<SceneryAttachment>,
    pub warnings: Vec<String>,
}

#[cfg(any(test, feature = "test-support"))]
impl EffectScenery {
    /// How many attachments of `kind`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn count(&self, kind: AttachmentKind) -> usize {
        self.attachments.iter().filter(|a| a.kind == kind).count()
    }
}

/// An object definition's `attachments[]`: kind, tag and marker.
#[cfg(any(test, feature = "test-support"))]
pub fn object_attachments(root: &TagStruct<'_>) -> Vec<(AttachmentKind, TagRef, String)> {
    let Some(block) = root.field("attachments").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    block
        .iter()
        .filter_map(|a| {
            let tag = tag_ref(&a, "type")?;
            let marker = a.read_string_id("marker").unwrap_or_default();
            Some((AttachmentKind::of(&tag.group), tag, marker))
        })
        .collect()
}

/// The attachments every created effect scenery object starts (each
/// definition read once).
#[cfg(any(test, feature = "test-support"))]
pub fn effect_scenery(level: &Level, p: &BackendTags) -> EffectScenery {
    let mut out = EffectScenery::default();
    let mut definitions: HashMap<String, Vec<(AttachmentKind, TagRef, String)>> = HashMap::new();
    for (index, object) in level.objects.iter().enumerate() {
        let Some(placement) = level.scenario.placements.get(object.placement as usize) else { continue };
        if placement.kind != ObjectType::EffectScenery {
            continue;
        }
        let Some(definition) = &placement.definition else { continue };
        let key = definition.path.to_ascii_lowercase();
        if !definitions.contains_key(&key) {
            let attachments = match p.read_tag(&definition.group, &definition.path) {
                // The block is the object struct's (`scenery → object`), not the root's.
                Ok(tag) => crate::geometry::geometry_sampling::object_struct(tag.root(), 0).map(|object| object_attachments(&object)).unwrap_or_default(),
                Err(error) => {
                    out.warnings.push(format!("effect scenery {}: {error:?}", definition.path));
                    Vec::new()
                }
            };
            definitions.insert(key.clone(), attachments);
        }
        for (kind, tag, marker) in &definitions[&key] {
            out.attachments.push(SceneryAttachment {
                object: index as u32,
                kind: *kind,
                tag: tag.clone(),
                marker: marker.clone(),
                position: [placement.position.x, placement.position.y, placement.position.z],
                rotation: placement.rotation,
                scale: placement.scale_or_one(),
            });
        }
    }
    out
}

// ---------------------------------------------------------------- weather

/// Each `atmosphere settings` element's `Weather effect`, by setting index.
pub fn skya_weather_effects(skya: &TagStruct<'_>) -> Vec<Option<TagRef>> {
    skya.field("atmosphere settings")
        .and_then(|f| f.as_block())
        .map(|b| b.iter().map(|s| tag_ref(&s, "Weather effect")).collect())
        .unwrap_or_default()
}

/// One weather effect: started at the camera for an active setting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeatherEffect {
    pub setting: u16,
    pub effect: TagRef,
}

/// The weather `change_pvs` creates: for the active clusters' settings
/// (`active`, each cluster's setting where it has one, E-H's
/// `atmosphere_settings`), one effect per distinct setting that has one, in
/// the order first met.
pub fn weather_effects(effects: &[Option<TagRef>], active: impl IntoIterator<Item = Option<u16>>) -> Vec<WeatherEffect> {
    let mut out: Vec<WeatherEffect> = Vec::new();
    for setting in active.into_iter().flatten() {
        if out.iter().any(|w| w.setting == setting) {
            continue;
        }
        if let Some(Some(effect)) = effects.get(usize::from(setting)) {
            out.push(WeatherEffect { setting, effect: effect.clone() });
        }
    }
    out
}

// ---------------------------------------------------------------- flocks

/// A flock source (`flock_source_block`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg(any(test, feature = "test-support"))]
pub struct FlockSource {
    pub position: [f32; 3],
    /// `starting yaw, pitch`, degrees.
    pub yaw_pitch: [f32; 2],
    pub radius: f32,
    pub weight: f32,
}

/// A scenario `flocks[]` element, by field name.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg(any(test, feature = "test-support"))]
pub struct Flock {
    pub name: String,
    /// The scenario BSP it belongs to.
    pub bsp: Option<u16>,
    pub not_initially_created: bool,
    pub one_creature_per_source: bool,
    pub sources: Vec<FlockSource>,
    /// `creature palette[boid creature]`.
    pub creature: Option<TagRef>,
    pub boid_count: (i16, i16),
    pub scale: (f32, f32),
}

/// The scenario's flocks.
#[cfg(any(test, feature = "test-support"))]
pub fn flocks_read(scenario: &TagStruct<'_>) -> Vec<Flock> {
    let creatures: Vec<Option<TagRef>> = scenario
        .field("creature palette")
        .and_then(|f| f.as_block())
        .map(|b| b.iter().map(|e| tag_ref(&e, "name")).collect())
        .unwrap_or_default();
    let Some(block) = scenario.field("flocks").and_then(|f| f.as_block()) else {
        return Vec::new();
    };
    block
        .iter()
        .map(|f| {
            let flags: Vec<String> = f.read_flag_names("flags").unwrap_or_default().into_iter().map(|(_, n)| n).collect();
            let has = |name: &str| flags.iter().any(|n| n == name);
            let sources = f
                .field("sources")
                .and_then(|s| s.as_block())
                .map(|b| {
                    b.iter()
                        .map(|s| {
                            let p = s.read_vec3("position");
                            let angles = s.read_euler2d("starting yaw, pitch");
                            FlockSource {
                                position: [p.i, p.j, p.k],
                                yaw_pitch: [angles.yaw, angles.pitch],
                                radius: s.read_real("radius").unwrap_or(0.0),
                                weight: s.read_real("weight").unwrap_or(0.0),
                            }
                        })
                        .collect()
                })
                .unwrap_or_default();
            let creature = usize::try_from(f.read_block_index("boid creature")).ok().and_then(|i| creatures.get(i).cloned().flatten());
            let bsp = u16::try_from(f.read_block_index("bsp")).ok();
            let count = f.read_short_bounds("boid count");
            let scale = f.read_real_bounds("scale");
            Flock {
                name: f.read_string_id("flock name").unwrap_or_default(),
                bsp,
                not_initially_created: has("not initially created"),
                one_creature_per_source: has("one creature per source"),
                sources,
                creature,
                boid_count: (count.lower, count.upper),
                scale: (scale.lower, scale.upper),
            }
        })
        .collect()
}

/// A boid to place (as a creature object, B-7's path).
#[derive(Debug, Clone, PartialEq)]
#[cfg(any(test, feature = "test-support"))]
pub struct BoidSpawn {
    /// Its flock's index in the scenario's `flocks`.
    pub flock: usize,
    pub creature: TagRef,
    pub position: [f32; 3],
    /// Radians.
    pub yaw: f32,
    pub pitch: f32,
    pub scale: f32,
}

/// xorshift64*: the flocks' generator.
#[derive(Debug, Clone)]
pub struct FlockRandom(u64);

impl FlockRandom {
    pub fn new(seed: u64) -> Self {
        // SplitMix the seed so neighbouring seeds start apart; never zero.
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Self((z ^ (z >> 31)) | 1)
    }

    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        bits as f32 / (1u64 << 24) as f32
    }

    /// Uniform in `[lo, hi]` (either order).
    pub fn between(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

/// The settled boids of every flock created on `active` BSPs (module doc),
/// seeded by `seed` and the flock's index.
#[cfg(any(test, feature = "test-support"))]
pub fn flock_boids(flocks: &[Flock], active: BspMask, seed: u64) -> Vec<BoidSpawn> {
    let mut out = Vec::new();
    for (index, flock) in flocks.iter().enumerate() {
        let (Some(creature), Some(bsp)) = (&flock.creature, flock.bsp) else { continue };
        let Ok(bsp) = u8::try_from(bsp) else { continue };
        if flock.not_initially_created || !active.contains(bsp) || flock.sources.is_empty() {
            continue;
        }
        let total: f32 = flock.sources.iter().map(|s| s.weight.max(0.0)).sum();
        let count = if flock.one_creature_per_source {
            flock.sources.len()
        } else {
            usize::try_from(flock.boid_count.1.max(flock.boid_count.0)).unwrap_or(0)
        };
        let mut random = FlockRandom::new(seed ^ (index as u64).wrapping_mul(0x0100_0000_01B3));
        for boid in 0..count {
            let source = if flock.one_creature_per_source {
                &flock.sources[boid]
            } else if total > 0.0 {
                let mut pick = random.unit() * total;
                flock.sources.iter().find(|s| {
                    pick -= s.weight.max(0.0);
                    pick < 0.0
                }).unwrap_or(&flock.sources[flock.sources.len() - 1])
            } else {
                &flock.sources[(random.unit() * flock.sources.len() as f32) as usize % flock.sources.len()]
            };
            // A point inside the source's sphere: a direction and a cube-root radius.
            let z = random.between(-1.0, 1.0);
            let angle = random.unit() * std::f32::consts::TAU;
            let r = source.radius.max(0.0) * random.unit().cbrt();
            let planar = (1.0 - z * z).max(0.0).sqrt();
            let position = [
                source.position[0] + r * planar * angle.cos(),
                source.position[1] + r * planar * angle.sin(),
                source.position[2] + r * z,
            ];
            let (lo, hi) = flock.scale;
            let scale = if lo <= 0.0 && hi <= 0.0 { 1.0 } else { random.between(lo, hi.max(lo)) };
            out.push(BoidSpawn {
                flock: index,
                creature: creature.clone(),
                position,
                yaw: source.yaw_pitch[0].to_radians(),
                pitch: source.yaw_pitch[1].to_radians(),
                scale,
            });
        }
    }
    out
}

// ---------------------------------------------------------------------------
// A scenario sky's light: the parts' default lighting and the sun
// (`get_sun_constants_from_sky`, Ares `atmosphere.cpp:353`)

use crate::geometry::geometry_sampling::{Sh9Light, render_model_default_lightprobe, render_model_of};
use crate::geometry::lightprobe_definitions::Sh9Rgb;
use crate::render::lighting_interface::ProbeLighting;

/// What a scenario sky lights the level with.
#[derive(Debug, Clone, Default)]
pub struct SkyLight {
    /// The render model's default lightprobe.
    pub probe: Option<Sh9Rgb>,
    /// `(intensity, direction toward the sun)` from the last `sky lights`
    /// element.
    pub sun: Option<([f32; 3], [f32; 3])>,
}

impl SkyLight {
    /// The parts' default lighting under this sky
    /// (`setup_default_lighting`).
    pub fn default_lighting(&self) -> ProbeLighting {
        match self.probe {
            Some(probe) => ProbeLighting::from_light(&Sh9Light::from_sh(probe)),
            None => ProbeLighting::engine_default(),
        }
    }
}

/// Every scenario sky's light, read through `provider` (the sky scenery,
/// its model, its render model); a sky that will not read lights nothing
/// and leaves a warning.
pub fn sky_lights(level: &Level, provider: &BackendTags, warnings: &mut Vec<String>) -> Vec<SkyLight> {
    level
        .scenario
        .skies
        .iter()
        .map(|sky| {
            let Some(render_model) = sky.sky.as_ref().and_then(|s| render_model_of(provider, s, warnings)) else {
                return SkyLight::default();
            };
            let root = render_model.root();
            let sun = root.field("sky lights").and_then(|f| f.as_block()).and_then(|b| b.element(b.len().checked_sub(1)?)).map(|l| {
                let d = l.read_vec3("direction");
                let i = l.read_vec3("intensity");
                let k = l.read_real("solid angle").unwrap_or(0.0) * 0.2;
                ([i.i * k, i.j * k, i.k * k], [d.i, d.j, d.k])
            });
            SkyLight { probe: render_model_default_lightprobe(&root), sun }
        })
        .collect()
}

/// The sun the atmosphere uses with the camera in `camera_bsp`: the BSP's
/// `default sky`'s (D.3.2), `None` where it has none (the caller's white
/// straight down).
pub fn camera_bsp_sun(level: &Level, skies: &[SkyLight], camera_bsp: Option<u8>) -> Option<([f32; 3], [f32; 3])> {
    let bsp = level.scenario.bsps.get(usize::from(camera_bsp?))?;
    skies.get(usize::from(bsp.default_sky?))?.sun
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

#[cfg(test)]
mod tests_scattering {

    use super::*;

    /// Jungle's `light_haze` override sun, heading 240 and pitch 58
    /// (D.3.2): the direction D.3.3's table prints for jungle[2].
    #[test]
    fn the_override_sun_points_by_pitch_from_up_and_heading() {
        let s = AtmosphereValues { override_sun: true, pitch: 58.0, heading: 240.0, color: [1.0; 3], intensity: 1.0, ..Default::default() };
        let (_, d) = sun_parameters(&s, None);
        for (got, want) in d.iter().zip([-0.42402, -0.73443, 0.52992]) {
            assert!((got - want).abs() < 2e-4, "{d:?}");
        }
        // Without the override: the sky's sun, else white straight down.
        let real = AtmosphereValues { override_sun: false, ..s };
        assert_eq!(sun_parameters(&real, None), ([1.0; 3], [0.0, 0.0, -1.0]));
        assert_eq!(sun_parameters(&real, Some(([2.0; 3], [1.0, 0.0, 0.0]))).1, [1.0, 0.0, 0.0]);
        // White at intensity Y keeps its chromaticity: Y of the result is the intensity.
        let rgb = override_sun_color([1.0; 3], 3.0);
        let y = 0.212_656 * rgb[0] + 0.715_158 * rgb[1] + 0.072_185_6 * rgb[2];
        assert!((y - 3.0).abs() < 1e-3, "{rgb:?}");
    }

    fn guardian_like() -> AtmosphereValues {
        AtmosphereValues {
            enabled: true,
            override_sun: true,
            pitch: 56.0,
            heading: 30.0,
            color: [1.0; 3],
            intensity: 1.0,
            sea_level: -10.0,
            rayleigh_height: 100.0,
            mie_height: 25.0,
            sun_phase: 0.75,
            distance_bias: -20.0,
            max_fog_thickness: 65535.0,
            beta_m: [0.001; 3],
            beta_p: [0.2; 3],
            beta_m_theta: [6e-5; 3],
            beta_p_theta: [0.0464; 3],
            ..Default::default()
        }
    }

    /// The seven constants follow `set_constant`'s table: β × log2(e),
    /// `g + 1`, `(1 − g²) × β_p angular`, `2g` in the extra; guardian's
    /// layout of values (D.3.3: c2.w 1.75, c3.w −10, c4.w 25, c5.w 100,
    /// extra 1.5).
    #[test]
    fn the_constants_follow_set_constant() {
        let level = LevelAtmosphere { search_radius: 25.0, falloff_start: 5.0, falloff_power: 2.0, settings: vec![guardian_like()], ..Default::default() };
        let c = view_constants(&level, None, None);
        assert_eq!(c[0][3], -20.0);
        assert_eq!(c[1][3], 65535.0);
        assert!((c[2][0] - 0.001 * LOG2_E).abs() < 1e-9);
        assert_eq!(c[2][3], 1.75);
        assert_eq!(c[3][3], -10.0);
        assert_eq!(c[4][3], 25.0);
        assert_eq!(c[5][3], 100.0);
        assert!((c[5][0] - 0.0464 * (1.0 - 0.5625)).abs() < 1e-7);
        assert_eq!(c[6], [1.5; 4]);
        // SUN / (β_m + β_p): intensity over 0.201.
        let (sun, _) = sun_parameters(&guardian_like(), None);
        assert!((c[1][0] - sun[0] / 0.201).abs() < 1e-3);
        // A disabled setting, or none in the block, is the disabled set.
        let off = LevelAtmosphere { settings: vec![AtmosphereValues { enabled: false, ..guardian_like() }], ..level };
        assert_eq!(view_constants(&off, None, None), DISABLED);
        assert_eq!(view_constants(&level, Some(3), None), DISABLED, "a palette index past the block is no setting");
        assert_eq!(custom_constants(&level, 0, None), c);
        assert_eq!(custom_constants(&level, -1, None), DISABLED);
    }

    /// The weights: full inside F, falling as a power to 0 at R; a cluster
    /// without a setting dilutes the rest.
    /// A portal in the plane x = 0, centred at the origin, radius 2,
    /// between clusters 0 and 1 of BSP 0; cluster 2 has no portal.
    fn two_rooms() -> PortalGraph {
        use crate::visibility::visibility_collection::{BspPortals, ClusterPortals, PortalFlags};
        use blam_tags::math::RealPlane3d;
        let portal = Portal {
            back: 0,
            front: 1,
            plane: RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: 0.0 },
            vertices: vec![RealPoint3d { x: 0.0, y: -2.0, z: -2.0 }, RealPoint3d { x: 0.0, y: 2.0, z: -2.0 }, RealPoint3d { x: 0.0, y: 2.0, z: 2.0 }, RealPoint3d { x: 0.0, y: -2.0, z: 2.0 }],
            flags: PortalFlags::default(),
            centroid: RealPoint3d::default(),
            radius: 2.0,
        };
        let cluster = |portals: Vec<u16>| ClusterPortals { portals, ..ClusterPortals::default() };
        PortalGraph {
            bsps: vec![BspPortals { index: 0, portals: vec![portal], clusters: vec![cluster(vec![0]), cluster(vec![0]), cluster(Vec::new())], ..BspPortals::default() }],
            ..PortalGraph::default()
        }
    }

    /// `structure_distance_to_portal`: across the plane inside the disc,
    /// to the rim outside it; the camera's cluster is 0 away, a neighbour
    /// its portal's distance, a cluster with no portal unreachable
    /// (`f32::MAX`). Gathered through the portal the sphere reaches, the
    /// blend then weighs the neighbour by its distance.
    #[test]
    fn clusters_around_the_eye_are_measured_to_their_portals() {
        let g = two_rooms();
        let portal = &g.bsps[0].portals[0];
        assert_eq!(distance_to_portal(portal, [-3.0, 1.0, 0.0]), 3.0, "inside the disc: the plane distance");
        assert!((distance_to_portal(portal, [-3.0, 6.0, 0.0]) - 5.0).abs() < 1e-5, "outside: 3 across, 4 past the rim");
        let at = |cluster: u16| ClusterReference { bsp: 0, cluster };
        let eye = [-3.0, 0.0, 0.0];
        let d = cluster_distances(&g, at(0), eye, &[at(0), at(1), at(2)]);
        assert_eq!(d[0], 0.0);
        assert_eq!(d[1], 3.0);
        assert_eq!(d[2], f32::MAX);
        let found = clusters_around(&g, at(0), eye, 25.0);
        let mut clusters: Vec<u16> = found.iter().map(|(c, _)| c.cluster).collect();
        clusters.sort_unstable();
        assert_eq!(clusters, vec![0, 1], "the sphere reaches room 1 through the portal, never room 2");
        // Room 0 takes setting 0, room 1 setting 1, F 0, R 25, P 1.
        let atmosphere = LevelAtmosphere { search_radius: 25.0, falloff_start: 0.0, falloff_power: 1.0, settings: vec![AtmosphereValues::default(); 2], ..Default::default() };
        let weighed: Vec<(Option<usize>, f32)> = found.iter().map(|(c, d)| (Some(usize::from(c.cluster)), *d)).collect();
        let w = cluster_weights(&atmosphere, &weighed);
        assert!((w[0] - 1.0 / (1.0 + 22.0 / 25.0)).abs() < 1e-5 && w[1] > 0.4, "{w:?}");
    }

    #[test]
    fn cluster_weights_fall_off_and_dilute() {
        assert_eq!(single_cluster_weight(3.0, 5.0, 2.0, 25.0), 1.0);
        assert!((single_cluster_weight(15.0, 5.0, 2.0, 25.0) - 0.25).abs() < 1e-6);
        assert_eq!(single_cluster_weight(30.0, 5.0, 2.0, 25.0), 0.0);
        assert_eq!(single_cluster_weight(30.0, 25.0, 2.0, 25.0), 1.0, "R <= F weighs everything fully");
        let level = LevelAtmosphere { search_radius: 25.0, falloff_start: 5.0, falloff_power: 1.0, settings: vec![guardian_like(); 2], ..Default::default() };
        let w = cluster_weights(&level, &[(Some(0), 0.0), (None, 0.0)]);
        assert_eq!(w, vec![0.5, 0.0]);
        let w = cluster_weights(&level, &[(Some(0), 0.0), (Some(1), 15.0), (Some(1), 0.0)]);
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(w[1] > w[0]);
    }

    /// The CPU scattering: no fog at zero distance, more with distance,
    /// none when disabled; the inscatter is brighter looking toward the sun
    /// (Mie forward peak).
    #[test]
    fn scattering_grows_with_distance_and_peaks_toward_the_sun() {
        let level = LevelAtmosphere { search_radius: 25.0, falloff_start: 5.0, falloff_power: 2.0, settings: vec![guardian_like()], ..Default::default() };
        let c = view_constants(&level, None, None);
        let eye = [0.0, 0.0, 5.0];
        // The distance bias (−20) leaves the first 20 units unfogged.
        let (near, _) = compute_scattering(&c, eye, [15.0, 0.0, 5.0]);
        assert_eq!(near, [1.0; 3]);
        let (e0, _) = compute_scattering(&c, eye, [50.0, 0.0, 5.0]);
        let (e1, _) = compute_scattering(&c, eye, [200.0, 0.0, 5.0]);
        assert!(e0[0] > e1[0] && e1[0] > 0.0 && e0[0] < 1.0, "{e0:?} {e1:?}");
        let sun = [c[0][0], c[0][1], c[0][2]];
        let toward = [eye[0] + sun[0] * 100.0, eye[1] + sun[1] * 100.0, eye[2]];
        let away = [eye[0] - sun[0] * 100.0, eye[1] - sun[1] * 100.0, eye[2]];
        let (_, i_toward) = compute_scattering(&c, eye, toward);
        let (_, i_away) = compute_scattering(&c, eye, away);
        assert!(i_toward[0] > i_away[0], "{i_toward:?} {i_away:?}");
        assert_eq!(compute_scattering(&DISABLED, eye, toward), ([1.0; 3], [0.0; 3]));
    }
}

#[cfg(test)]
mod tests_weather {

    use super::*;

    fn tag(path: &str) -> TagRef {
        TagRef { group: "effect".into(), path: path.into() }
    }

    #[test]
    fn weather_is_one_effect_per_active_setting() {
        let effects = vec![Some(tag("rain")), None, Some(tag("snow"))];
        let active = [Some(2), None, Some(0), Some(2), Some(1), Some(0), Some(7)];
        let weather = weather_effects(&effects, active);
        assert_eq!(weather, vec![WeatherEffect { setting: 2, effect: tag("snow") }, WeatherEffect { setting: 0, effect: tag("rain") }]);
        assert!(weather_effects(&effects, [Some(1), None]).is_empty(), "a setting without an effect starts none");
    }

    fn flock(bsp: u16, sources: Vec<FlockSource>) -> Flock {
        Flock {
            name: "gulls".into(),
            bsp: Some(bsp),
            sources,
            creature: Some(TagRef { group: "creature".into(), path: "objects\\creatures\\gull".into() }),
            boid_count: (4, 20),
            scale: (0.8, 1.2),
            ..Flock::default()
        }
    }

    /// Boids: the maximum count, inside their source's radius, scaled inside
    /// the bounds, all from the weighted sources (a zero-weight source gets
    /// none), the same for the same seed and different for another; flocks
    /// on inactive BSPs, or not initially created, spawn none.
    #[test]
    fn boids_settle_inside_their_sources_repeatably() {
        let near = FlockSource { position: [10.0, 0.0, 5.0], yaw_pitch: [90.0, 0.0], radius: 3.0, weight: 1.0 };
        let never = FlockSource { position: [500.0, 0.0, 0.0], yaw_pitch: [0.0, 0.0], radius: 1.0, weight: 0.0 };
        let flocks = vec![
            flock(0, vec![near, never]),
            flock(1, vec![near]),
            Flock { not_initially_created: true, ..flock(0, vec![near]) },
        ];
        let active = BspMask::single(0);
        let boids = flock_boids(&flocks, active, 7);
        assert_eq!(boids.len(), 20, "only the first flock: the second is on an inactive BSP, the third not created");
        for boid in &boids {
            let d: f32 = (0..3).map(|k| (boid.position[k] - near.position[k]).powi(2)).sum::<f32>().sqrt();
            assert!(d <= 3.0 + 1e-4, "{boid:?}");
            assert!((0.8..=1.2).contains(&boid.scale));
            assert!((boid.yaw - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
        }
        assert_eq!(boids, flock_boids(&flocks, active, 7), "the same seed, the same flock");
        assert_ne!(boids, flock_boids(&flocks, active, 8), "another seed, another flock");
        let spread: f32 = boids.iter().map(|b| (b.position[0] - 10.0).abs()).fold(0.0, f32::max);
        assert!(spread > 0.5, "boids are spread inside the radius, not stacked");
        let one = Flock { one_creature_per_source: true, ..flock(0, vec![near, never]) };
        assert_eq!(flock_boids(&[one], active, 1).len(), 2, "one creature per source");
    }

    #[test]
    fn the_generator_is_uniform_enough() {
        let mut random = FlockRandom::new(3);
        let values: Vec<f32> = (0..10_000).map(|_| random.unit()).collect();
        assert!(values.iter().all(|v| (0.0..1.0).contains(v)));
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        assert!((mean - 0.5).abs() < 0.02, "{mean}");
        let low = values.iter().filter(|&&v| v < 0.1).count();
        assert!((800..1200).contains(&low), "{low}");
    }
}

use crate::scenario::scenario_level_assembly::Halo3LevelAssembly;

/// The weather `change_pvs` starts for the `active` clusters (each a slot in
/// the assembly's BSPs and a cluster index), where `setting` gives a
/// cluster's atmosphere setting index: one effect per distinct setting that
/// has one, in the order first met.
pub fn weather_for_clusters(setting: impl Fn(usize, u16) -> Option<u16>, effects: &[Option<TagRef>], active: &[(usize, u16)]) -> Vec<WeatherEffect> {
    weather_effects(effects, active.iter().map(|&(bsp, cluster)| setting(bsp, cluster)))
}

/// [`weather_for_clusters`] over a Halo 3 or ODST assembly's per-cluster
/// settings (E-H's `atmosphere_settings`).
pub fn halo3_weather(assembly: &Halo3LevelAssembly, effects: &[Option<TagRef>], active: &[(usize, u16)]) -> Vec<WeatherEffect> {
    let setting = |bsp: usize, cluster: u16| assembly.bsps.get(bsp).and_then(|b| b.atmosphere_settings.get(usize::from(cluster)).copied().flatten());
    weather_for_clusters(setting, effects, active)
}

#[cfg(test)]
mod weather_tests {
    use super::*;
    use crate::effects::weather_halo1::WeatherSystemDefinition;

    fn tag(path: &str) -> TagRef {
        TagRef { group: "effect".into(), path: path.into() }
    }

    /// Weather starts for the clusters the PVS holds whose setting has an
    /// effect, once per setting, and for no other: a PVS of unweathered
    /// clusters starts none, and a cluster outside the PVS adds nothing.
    #[test]
    fn weather_draws_where_the_active_clusters_say() {
        // BSP slot 0: clusters 0 and 1 snow (setting 1), 2 clear (setting 0),
        // 3 none; slot 1: cluster 0 rain (setting 2).
        let settings: Vec<Vec<Option<u16>>> = vec![vec![Some(1), Some(1), Some(0), None], vec![Some(2)]];
        let setting = |bsp: usize, cluster: u16| settings.get(bsp).and_then(|b| b.get(usize::from(cluster)).copied().flatten());
        let effects = vec![None, Some(tag("snow")), Some(tag("rain"))];
        let snow = weather_for_clusters(setting, &effects, &[(0, 0), (0, 1), (0, 2)]);
        assert_eq!(snow, vec![WeatherEffect { setting: 1, effect: tag("snow") }], "two snowy clusters start one snow");
        assert!(weather_for_clusters(setting, &effects, &[(0, 2), (0, 3)]).is_empty(), "clear clusters start nothing");
        let both = weather_for_clusters(setting, &effects, &[(1, 0), (0, 3), (0, 1)]);
        assert_eq!(both.len(), 2);
        assert_eq!(both[0].effect, tag("rain"), "in the order first met");
        assert!(weather_for_clusters(setting, &effects, &[(0, 9), (5, 0)]).is_empty(), "no such cluster, no weather");
    }
}
