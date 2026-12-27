//! The air of a level at a point: which of its settings count there and how
//! much ([`setting_weights`], every game's), what fog that makes for a view
//! ([`fog_view`]), and the light of the skies ([`sky_lights`]). The math of Halo
//! 3's and ODST's `sky_atm_parameters` is here too (Ares
//! `sky_atm/atmosphere.cpp`, `sky_atm_definitions.h`); Reach's and Halo 4's fog
//! have files of their own.
//!
//! # The tag's load step
//!
//! Loose kit tags hold zero β vectors in every setting (158 of 158 in the
//! Halo 3 kit); the game reads them as baked and has no code to compute
//! them (the precompute is absent from `halo3.dll`). So a level drawn from
//! loose tags has to run tool's postprocess first: defaults, clamps, and the
//! four β vectors of every setting. [`LevelAtmosphere`] is the tag after it.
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

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use blam_tags::TagLoadError;
use blam_tags::game::GameId;
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::render_method::GlobalSortLayer;
use blam_tags_definitions::runtime::{TagReference, TagStructDecode};
use blam_tags_definitions::sky_atm::sky_atm_definitions::{AtmosphereSettingBlock, OldSoloFogParameters};

use super::atmosphere_fog_halo4::{Halo4ScreenFogConstants, halo4_screen_fog_constants};
use super::atmosphere_fog_reach::{Dumpling, ScreenFogConstants, precalculate_runtime_constants, screen_fog_lut_constants};
use super::atmosphere_tables::{K_N2_1_AMPLITUDES, K_SPECTRUM};
use super::patchy_fog::tag_reference;
use super::sky_math::SpectralCurve;
use crate::game::game_rules::GameRules;
use crate::geometry::geometry_sampling::{Sh9Light, render_model_default_lightprobe};
use crate::geometry::lightprobe_definitions::Sh9Rgb;
use crate::render::camera_fx_settings::parameter_flag;
use crate::render::lighting_interface::ProbeLighting;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_level_assembly::BspAssembly;
use crate::scenario::scenario_rules::SettingBlend;
use crate::scenario::scenario_settings::MapType;
use crate::scenario::scenario_zone_state::{Level, LoadedLevel};
use crate::structures::cluster_partitions::structure_clusters_in_sphere;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_cluster_palettes::AtmospherePaletteEntry;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::{LoadedTag, Tags};
use crate::visibility::visibility_collection::{Portal, PortalGraph};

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
///
/// Every setting of every tag takes the same curves: they are made once.
pub fn scattering_curves() -> ScatteringCurves {
    static CURVES: OnceLock<ScatteringCurves> = OnceLock::new();
    *CURVES.get_or_init(sample_scattering_curves)
}

fn sample_scattering_curves() -> ScatteringCurves {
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

/// A `sky_atm_parameters` tag after its load step, as far as the fog, the
/// patchy fog and the weather read it.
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
    /// Each setting's `Weather effect`: what falls around the camera.
    pub weather_effects: Vec<Option<TagReference>>,
    /// `Fog Bitmap`: the texture of the patchy fog's sheets.
    pub fog_bitmap: Option<TagReference>,
    pub texture_repeat_rate: f32,
    pub distance_between_sheets: f32,
    pub depth_fade_factor: f32,
    pub transparent_sort_distance: f32,
    /// `Transparent sort layer`, as stored.
    pub sort_layer: GlobalSortLayer,
}

impl RuntimeTag for LevelAtmosphere {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        // A kit whose game is not known is read by Halo 3's names.
        let (mut parameters, _) = SkyAtmParameters::decode_root(root, cx.game().unwrap_or(GameId::Halo3));
        sky_atm_parameters_postprocess(&mut parameters);
        Ok(LevelAtmosphere {
            weather_effects: root.elements("atmosphere settings").iter().map(|setting| tag_reference(setting, "Weather effect")).collect(),
            fog_bitmap: tag_reference(&root, "Fog Bitmap"),
            sort_layer: root.option("Transparent sort layer").parse().unwrap_or_default(),
            ..LevelAtmosphere::of(&parameters)
        })
    }

    fn heap_bytes(&self) -> usize {
        let names: usize = self.weather_effects.iter().chain([&self.fog_bitmap]).flatten().map(|reference| reference.path.capacity()).sum();
        names + self.settings.capacity() * size_of::<AtmosphereValues>() + self.weather_effects.capacity() * size_of::<Option<TagReference>>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

impl LevelAtmosphere {
    /// The numbers of a tag already through [`sky_atm_parameters_postprocess`].
    fn of(skya: &SkyAtmParameters) -> Self {
        Self {
            search_radius: skya.cluster_search_radius.unwrap_or(25.0),
            falloff_start: skya.max_fog_distance,
            falloff_power: skya.distance_falloff_power,
            lock_effects_to_nearest_cluster: skya.flags.as_ref().is_some_and(|f| parameter_flag(f, "Lock Effects To Nearest Cluster")),
            settings: skya.atmosphere_settings.iter().map(AtmosphereValues::from_setting).collect(),
            texture_repeat_rate: skya.texture_repeat_rate,
            distance_between_sheets: skya.distance_between_sheets,
            depth_fade_factor: skya.depth_fade_factor,
            transparent_sort_distance: skya.transparent_sort_distance,
            ..Self::default()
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
    let center = RealPoint3d { x: eye[0], y: eye[1], z: eye[2] };
    let clusters = structure_clusters_in_sphere(g, start, center, (search_radius * 3.0).max(20.0), MAX_BLENDED_CLUSTERS);
    let distances = cluster_distances(g, start, eye, &clusters);
    clusters.into_iter().zip(distances).collect()
}

/// What [`clusters_around`] found for one eye.
struct Walk {
    portals: Weak<PortalGraph>,
    start: ClusterReference,
    eye: [u32; 3],
    radius: u32,
    found: Arc<[(ClusterReference, f32)]>,
}

/// As many eyes as may look at levels at a time.
const KEPT_WALKS: usize = 8;

/// [`clusters_around`], walked once for as long as the eye stands still.
fn clusters_around_kept(portals: &Arc<PortalGraph>, start: ClusterReference, eye: [f32; 3], search_radius: f32) -> Arc<[(ClusterReference, f32)]> {
    // Newest at the end.
    static WALKS: Mutex<VecDeque<Walk>> = Mutex::new(VecDeque::new());
    let walks = || WALKS.lock().unwrap_or_else(PoisonError::into_inner);
    let (at, radius) = (eye.map(f32::to_bits), search_radius.to_bits());
    // A graph that is held weakly keeps its address to itself.
    let is_this = |walk: &Walk| std::ptr::eq(walk.portals.as_ptr(), Arc::as_ptr(portals)) && walk.start == start && walk.eye == at && walk.radius == radius;
    if let Some(walk) = walks().iter().find(|walk| is_this(walk)) {
        return Arc::clone(&walk.found);
    }
    let found: Arc<[(ClusterReference, f32)]> = clusters_around(portals, start, eye, search_radius).into();
    let mut walks = walks();
    walks.retain(|walk| walk.portals.strong_count() > 0);
    if walks.len() >= KEPT_WALKS {
        walks.pop_front();
    }
    walks.push_back(Walk { portals: Arc::downgrade(portals), start, eye: at, radius, found: Arc::clone(&found) });
    found
}

// ---------------------------------------------------------------- the weights

/// How much each setting counts at a point: `(row, weight)`, for fog, camera
/// effects and weather alike.
///
/// - `atmosphere`: Halo 3's and ODST's `atmosphere settings`, the others' rows
///   of the fog palette. A row past the palette stays in the list: it gives no
///   fog, but its weight thins the others'.
/// - `camera_fx`: rows of the camera effects palette, `None` where the cluster
///   names none (the scenario's and the globals' settings then decide).
/// - `weather`: Halo 3's and ODST's `atmosphere settings` (their `Weather
///   effect`), Halo CE's and Reach's rows of the weather palette. In Halo 2 the
///   number is no share but a distance: how far the eye is from the plane of the
///   nearest portal to a neighbor with this weather, −1 in the weather itself.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SettingWeights {
    pub atmosphere: Vec<(u16, f32)>,
    pub camera_fx: Vec<(Option<u16>, f32)>,
    pub weather: Vec<(u16, f32)>,
}

/// The weights at `at`, in `cluster`, from one walk.
///
/// - Halo CE, Halo 2: the cluster's own entries. The picture eases to them over
///   time.
/// - Halo 3, ODST: the clusters around the point, by their distance through the
///   portals (`compute_cluster_weights`, S `0x14068CEF0`). A multiplayer level
///   whose palette has at most one entry takes the camera's cluster alone.
///   Weather follows the same weights, or the camera's cluster alone where the
///   tag has `Lock Effects To Nearest Cluster` (S `0x14068C8B0`).
/// - Reach, Halo 4, Halo 2 Anniversary (S `0x140BDBD10`, `0x140C980C0`,
///   `0x140C35A60`): the fog volumes the point is in, then the cluster's entry
///   for what they leave of 1, then row 0, all divided by the total. Reach's rain
///   has volumes of its own; Halo 4 draws none.
pub fn setting_weights(level: &LoadedLevel, at: [f32; 3], cluster: Option<ClusterReference>) -> SettingWeights {
    let scenario = &level.scenario;
    let fog_of = |c: ClusterReference| cluster_entry(level, c, |bsp| &bsp.atmosphere);
    let weather_of = |c: ClusterReference| cluster_entry(level, c, |bsp| &bsp.weather);
    let camera_fx_of = |c: ClusterReference| cluster_entry(level, c, |bsp| &bsp.camera_fx);
    let mut out = SettingWeights { camera_fx: cluster.map(|c| (camera_fx_of(c), 1.0)).into_iter().collect(), ..SettingWeights::default() };
    match GameRules::of(Some(scenario.game)).scenario.settings {
        SettingBlend::Cluster => {
            let Some(start) = cluster else { return out };
            out.atmosphere = fog_of(start).map(|row| (row, 1.0)).into_iter().collect();
            out.weather = match scenario.game {
                GameId::Halo2 => neighbor_weather(&level.portals, start, at, weather_of),
                GameId::HaloCe
                | GameId::Halo3
                | GameId::Halo3Odst
                | GameId::HaloReach
                | GameId::Halo4
                | GameId::Halo2Amp
                | GameId::CampaignEvolved
                | GameId::Halo5
                | GameId::HaloCeSpeartest => weather_of(start).map(|row| (row, 1.0)).into_iter().collect(),
            };
        }
        SettingBlend::Portals => {
            let Some(start) = cluster else { return out };
            let Some(atmosphere) = level.assembly.halo3().and_then(|own| own.atmosphere.as_ref()) else { return out };
            let one_fog = scenario.settings.map_type == MapType::Multiplayer && scenario.cluster_palettes.atmosphere.len() <= 1;
            let setting = |c: ClusterReference| fog_of(c).map(usize::from);
            let weights = if one_fog {
                cluster_weights(atmosphere, &[(setting(start), 0.0)])
            } else {
                let around = clusters_around_kept(&level.portals, start, at, atmosphere.search_radius);
                out.camera_fx = camera_fx_weights(atmosphere, around.iter().map(|&(c, distance)| (camera_fx_of(c), distance)));
                let clusters: Vec<(Option<usize>, f32)> = around.iter().map(|&(c, distance)| (setting(c), distance)).collect();
                cluster_weights(atmosphere, &clusters)
            };
            out.atmosphere = weights.iter().zip(0u16..).filter(|&(&weight, _)| weight > 0.0).map(|(&weight, row)| (row, weight)).collect();
            out.weather = if atmosphere.lock_effects_to_nearest_cluster {
                fog_of(start).map(|row| (row, 1.0)).into_iter().collect()
            } else {
                out.atmosphere.clone()
            };
        }
        SettingBlend::Dumplings => {
            let own_fog = cluster.map(fog_of);
            if let Some(own) = level.assembly.reach() {
                out.atmosphere = volume_weights(&own.atmosphere.dumplings, at, own_fog);
                out.weather = rain_weights(&own.atmosphere.weather_dumplings, at, scenario.acoustics.rain.len());
            } else if let Some(own) = level.assembly.halo4() {
                out.atmosphere = volume_weights(&own.atmosphere.dumplings, at, own_fog);
            }
        }
    }
    out
}

/// Missing camera rows select the scenario/global settings and blend as a
/// separate entry. Several portal paths can lead to clusters with one row.
fn camera_fx_weights(atmosphere: &LevelAtmosphere, clusters: impl Iterator<Item = (Option<u16>, f32)>) -> Vec<(Option<u16>, f32)> {
    let mut weights: Vec<(Option<u16>, f32)> = Vec::new();
    let mut total = 0.0;
    for (row, distance) in clusters {
        let weight = single_cluster_weight(distance, atmosphere.falloff_start, atmosphere.falloff_power, atmosphere.search_radius);
        if weight > 0.0 {
            total += weight;
            match weights.iter_mut().find(|(other, _)| *other == row) {
                Some((_, sum)) => *sum += weight,
                None => weights.push((row, weight)),
            }
        }
    }
    for (_, weight) in &mut weights {
        *weight /= total;
    }
    weights
}

/// Of `count` atmosphere settings, those whose weather one of `clusters` names.
pub fn settings_in_clusters(level: &LoadedLevel, clusters: &[ClusterReference], count: usize) -> Vec<bool> {
    let mut named = vec![false; count];
    for cluster in clusters {
        let Some(bsp) = level.assembly.bsp(cluster.bsp) else { continue };
        let Some(entry) = bsp.palettes.clusters.get(usize::from(cluster.cluster)) else { continue };
        let setting = weather_setting(level.scenario.game, entry.atmosphere, &level.scenario.cluster_palettes.atmosphere);
        if let Some(named) = setting.and_then(|setting| named.get_mut(usize::from(setting))) {
            *named = true;
        }
    }
    named
}

/// The setting whose weather a cluster names, by its `atmosphere index`. With
/// none, the cluster has the air of setting 0
/// ([`atmosphere_setting_index`](crate::scenario::scenario_level_assembly::atmosphere_setting_index)),
/// but in Halo 3 no weather (Sapien 0x14068CB30), and in ODST that of the
/// palette's first entry (Sapien 0x1406C7CC0).
fn weather_setting(game: GameId, stored: Option<u8>, palette: &[AtmospherePaletteEntry]) -> Option<u16> {
    let entry = if game == GameId::Halo3Odst { Some(stored.unwrap_or(0)) } else { stored };
    palette.get(usize::from(entry?))?.setting
}

/// A cluster's entry in one of its BSP's finished lists.
fn cluster_entry(level: &LoadedLevel, cluster: ClusterReference, list: impl Fn(&BspAssembly) -> &Vec<Option<u16>>) -> Option<u16> {
    list(level.assembly.bsp(cluster.bsp)?).get(usize::from(cluster.cluster)).copied().flatten()
}

/// Adds `weight` to the row `index`, a negative one (`None`) being row 0. A
/// weight that is not positive adds nothing. Whether the palette has the row is
/// for the blend to see.
pub(crate) fn add_weight(out: &mut Vec<(u16, f32)>, index: Option<u16>, weight: f32) {
    if weight.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return;
    }
    let row = index.unwrap_or(0);
    match out.iter_mut().find(|(known, _)| *known == row) {
        Some((_, sum)) => *sum += weight,
        None => out.push((row, weight)),
    }
}

/// The rule of Reach on: each volume the point is in, by how far inside; while
/// the total is below 1 the entry of the point's cluster (`own`; `None` in no
/// cluster) takes what is left; what is left then goes to row 0.
fn volume_weights(volumes: &[Dumpling], at: [f32; 3], own: Option<Option<u16>>) -> Vec<(u16, f32)> {
    let mut out = Vec::new();
    let mut total = 0.0f32;
    for volume in volumes {
        let inside = volume.contains(at);
        if inside > 0.0 {
            total += inside;
            add_weight(&mut out, volume.entry, inside);
        }
    }
    if let Some(entry) = own.filter(|_| total < 1.0) {
        let rest = 1.0 - total;
        total += rest;
        add_weight(&mut out, entry, rest);
    }
    share_of_total(out, total)
}

/// Reach's rain: the weather volumes the point is in, by their own inner and
/// outer values. A volume with no row of the palette is passed over; what is
/// left below 1 goes to row 0. Without a palette it never rains.
fn rain_weights(volumes: &[Dumpling], at: [f32; 3], palette: usize) -> Vec<(u16, f32)> {
    if palette == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut total = 0.0f32;
    for volume in volumes {
        let inside = volume.contains(at);
        let Some(row) = volume.entry.filter(|&row| inside > 0.0 && usize::from(row) < palette) else { continue };
        let weight = volume.weather_weight(inside);
        if weight > 0.0 {
            total += weight;
            add_weight(&mut out, Some(row), weight);
        }
    }
    share_of_total(out, total)
}

/// Gives row 0 what `total` lacks of 1, and divides by the total.
fn share_of_total(mut out: Vec<(u16, f32)>, mut total: f32) -> Vec<(u16, f32)> {
    if total < 1.0 {
        let rest = 1.0 - total;
        total += rest;
        add_weight(&mut out, None, rest);
    }
    let total = total.max(0.0001);
    out.iter_mut().for_each(|(_, weight)| *weight /= total);
    out
}

/// Halo 2's weather at `eye` in the cluster `camera` (`render_weather`, M
/// `0x6ABA80`): its own, and each neighbor's by the distance to the plane of
/// the nearest portal between them. Weather further off is out of sight.
fn neighbor_weather(g: &PortalGraph, camera: ClusterReference, eye: [f32; 3], weather_of: impl Fn(ClusterReference) -> Option<u16>) -> Vec<(u16, f32)> {
    let mut out: Vec<(u16, f32)> = weather_of(camera).map(|row| (row, -1.0)).into_iter().collect();
    let Some(bsp) = g.bsp(camera.bsp) else { return out };
    let Some(cluster) = bsp.clusters.get(usize::from(camera.cluster)) else { return out };
    for portal in cluster.portals.iter().filter_map(|&index| bsp.portals.get(usize::from(index))) {
        let across = if portal.back == camera.cluster { portal.front } else { portal.back };
        let Some(row) = weather_of(ClusterReference { bsp: camera.bsp, cluster: across }) else { continue };
        let n = &portal.plane;
        let distance = (n.i * eye[0] + n.j * eye[1] + n.k * eye[2] - n.d).abs();
        match out.iter_mut().find(|(known, _)| *known == row) {
            Some((_, nearest)) => *nearest = nearest.min(distance),
            None => out.push((row, distance)),
        }
    }
    out
}

/// `weights` as one number for each of the tag's settings.
pub(super) fn dense_weights(atmosphere: &LevelAtmosphere, weights: &SettingWeights) -> Vec<f32> {
    let mut dense = vec![0.0; atmosphere.settings.len()];
    for &(row, weight) in &weights.atmosphere {
        if let Some(slot) = dense.get_mut(usize::from(row)) {
            *slot += weight;
        }
    }
    dense
}

// ---------------------------------------------------------------- the settings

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
/// (`set_atmosphere_constants_by_index`); past the block, disabled.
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

// ---------------------------------------------------------------- the view

/// The fog at a camera, for every game that fogs by atmosphere settings; empty
/// for Halo CE and Halo 2, whose fog has its own records.
#[derive(Debug, Clone, Default)]
pub struct FogView {
    /// Halo 3 and ODST: `v_atmosphere_constant_0..5` and `_extra`. Reach, Halo
    /// 4 and Halo 2 Anniversary: the seven rows the screen fog and the
    /// materials read, four that place a point in the table and three for the
    /// fog light.
    pub constants: AtmosphereConstants,
    /// Reach: the table and its type.
    pub screen: Option<ScreenFogConstants>,
    /// Halo 4 and Halo 2 Anniversary.
    pub halo4: Option<Halo4ScreenFogConstants>,
    /// Whether there is any fog.
    pub enabled: bool,
    pub distance_bias: f32,
    /// `(direction to the sun, color)` of the camera's BSP.
    pub sun: Option<([f32; 3], [f32; 3])>,
}

/// The fog of a view with these `weights`, the camera at `camera` in `bsp`.
pub fn fog_view(level: &LoadedLevel, weights: &SettingWeights, camera: [f32; 3], bsp: Option<BspIndex>) -> FogView {
    let sun = bsp.and_then(|bsp| level.assembly.bsp(bsp)).and_then(|bsp| bsp.sun);
    let [_, _, height] = camera;
    if let Some(own) = level.assembly.halo3() {
        let Some(atmosphere) = own.atmosphere.as_ref() else {
            return FogView { constants: DISABLED, sun, ..FogView::default() };
        };
        let blend = accumulate(atmosphere, &dense_weights(atmosphere, weights), sun.map(|(toward, color)| (color, toward)));
        return FogView { constants: atmosphere_constants(&blend), enabled: blend.enabled, distance_bias: blend.distance_bias, sun, ..FogView::default() };
    }
    if let Some(own) = level.assembly.reach() {
        let Some(blend) = own.atmosphere.blend(&weights.atmosphere) else {
            return FogView { sun, ..FogView::default() };
        };
        let screen = precalculate_runtime_constants(&blend);
        let enabled = screen.fog_type != 0;
        let constants = if enabled {
            let [distances, heights, slopes, offsets] = screen_fog_lut_constants(&blend, height);
            let [_, _, _, _, direction, color, falloff] = screen.vectors;
            [distances, heights, slopes, offsets, direction, color, falloff]
        } else {
            AtmosphereConstants::default()
        };
        return FogView { constants, screen: Some(screen), enabled, distance_bias: blend.distance_bias, sun, ..FogView::default() };
    }
    if let Some(own) = level.assembly.halo4() {
        let blend = own.atmosphere.blend(&weights.atmosphere, height, sun.map(|(toward, color)| (toward.map(|c| -c), color)));
        let screen = halo4_screen_fog_constants(&blend, height);
        let [distances, heights, slopes, offsets] = screen.lut;
        let [direction, color, falloff] = screen.fog_light.unwrap_or_default();
        return FogView {
            constants: [distances, heights, slopes, offsets, direction, color, falloff],
            enabled: screen.fog_type >= 0,
            halo4: Some(screen),
            distance_bias: blend.distance_bias,
            sun,
            ..FogView::default()
        };
    }
    FogView { sun, ..FogView::default() }
}

// ---------------------------------------------------------------- weather

/// One weather effect: started at the camera for an active setting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeatherEffect {
    pub setting: u16,
    pub effect: TagReference,
}

/// The weather `change_pvs` creates for the `active` settings (each cluster's,
/// where it has one): one effect per distinct setting that has one, in the
/// order first met.
pub fn weather_effects(effects: &[Option<TagReference>], active: impl IntoIterator<Item = Option<u16>>) -> Vec<WeatherEffect> {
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

// ---------------------------------------------------------------- attachments

/// What a thing the level itself attaches starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttachmentKind {
    Effect,
    Light,
    LensFlare,
    LoopingSound,
    Other,
}

// ---------------------------------------------------------------- the skies

/// What a scenario sky lights the level with.
#[derive(Debug, Clone, Default)]
pub struct SkyLight {
    /// The render model's default lightprobe.
    pub probe: Option<Sh9Rgb>,
    /// `(intensity, direction toward the sun)` from the last `sky lights`
    /// element (`get_sun_constants_from_sky`, Ares `atmosphere.cpp:353`).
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

/// Every scenario sky's light, from its scenery's render model. A sky that will
/// not read lights nothing and leaves a warning.
pub fn sky_lights(level: &Level, tags: &Tags, warnings: &mut Vec<String>) -> Vec<SkyLight> {
    let mut light = |scenery: &TagReference| {
        let render_model = match sky_render_model(tags, scenery) {
            Ok(render_model) => render_model,
            Err(TagLoadError::NoReference | TagLoadError::Cancelled) => return None,
            Err(error) => {
                warnings.push(format!("sky {}: {error}", scenery.path));
                return None;
            }
        };
        let root = render_model.root();
        let sun = root.elements("sky lights").last().map(|light| {
            let (direction, intensity) = (light.read_vec3("direction"), light.read_vec3("intensity"));
            let k = light.real("solid angle") * 0.2;
            ([intensity.i * k, intensity.j * k, intensity.k * k], [direction.i, direction.j, direction.k])
        });
        Some(SkyLight { probe: render_model_default_lightprobe(&root), sun })
    };
    level.scenario.skies.iter().map(|sky| sky.sky.as_ref().and_then(&mut light).unwrap_or_default()).collect()
}

fn sky_render_model(tags: &Tags, scenery: &TagReference) -> Result<LoadedTag, TagLoadError> {
    let scenery = tags.tag(scenery)?;
    let object = scenery.root().holder_of("model").ok_or(TagLoadError::NoReference)?;
    let model = tags.tag(object.reference("model").ok_or(TagLoadError::NoReference)?)?;
    tags.tag(model.root().reference("render model").ok_or(TagLoadError::NoReference)?)
}

/// The sun the atmosphere uses with the camera in `camera_bsp`: the BSP's
/// `default sky`'s, `None` where it has none (the caller's white
/// straight down).
pub fn camera_bsp_sun(level: &Level, skies: &[SkyLight], camera_bsp: Option<u8>) -> Option<([f32; 3], [f32; 3])> {
    let bsp = level.scenario.bsps.get(usize::from(camera_bsp?))?;
    skies.get(usize::from(bsp.default_sky?))?.sun
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference numbers of a double-precision Python port of the Ares
    /// function (multipliers 1, no desaturation). An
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

    /// Jungle's `light_haze` override sun, heading 240 and pitch 58: the
    /// direction the game's constants hold there.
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
    /// layout of values (c2.w 1.75, c3.w −10, c4.w 25, c5.w 100,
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
        assert_eq!(view_constants(&level, Some(3), None), DISABLED, "a palette index past the block is no setting");
        assert_eq!(custom_constants(&level, 0, None), c);
        assert_eq!(custom_constants(&level, -1, None), DISABLED);
        let off = LevelAtmosphere { settings: vec![AtmosphereValues { enabled: false, ..guardian_like() }], ..level };
        assert_eq!(view_constants(&off, None, None), DISABLED);
    }

    /// A portal in the plane x = 0, centered at the origin, radius 2,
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
    /// to the rim outside it; the camera's cluster is 0 away, a neighbor
    /// its portal's distance, a cluster with no portal unreachable
    /// (`f32::MAX`). Gathered through the portal the sphere reaches, the
    /// blend then weighs the neighbor by its distance.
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

    /// Halo 2's weather: the camera's own at −1, a neighbor's at the distance
    /// to the portal's plane, the nearer of two that share a row.
    #[test]
    fn weather_next_door_counts_by_the_portal_plane() {
        let g = two_rooms();
        let camera = ClusterReference { bsp: 0, cluster: 0 };
        let eye = [-3.0, 9.0, 0.0];
        assert_eq!(neighbor_weather(&g, camera, eye, |c| Some(c.cluster + 4)), vec![(4, -1.0), (5, 3.0)]);
        assert_eq!(neighbor_weather(&g, camera, eye, |_| Some(4)), vec![(4, -1.0)]);
        assert!(neighbor_weather(&g, camera, eye, |_| None).is_empty());
    }

    /// The walk is kept while the eye and its cluster stay, and no longer than
    /// its graph.
    #[test]
    fn a_still_eye_walks_the_portals_once() {
        let (g, other) = (Arc::new(two_rooms()), Arc::new(two_rooms()));
        let start = ClusterReference { bsp: 0, cluster: 0 };
        let walk = |g: &Arc<PortalGraph>, x: f32| clusters_around_kept(g, start, [x, 0.0, 0.0], 25.0);
        let first = walk(&g, -3.0);
        assert!(Arc::ptr_eq(&first, &walk(&g, -3.0)));
        assert!(!Arc::ptr_eq(&first, &walk(&g, -4.0)));
        assert!(!Arc::ptr_eq(&first, &walk(&other, -3.0)));
    }

    /// The weights: full inside F, falling as a power to 0 at R; a cluster
    /// without a setting dilutes the rest.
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

    /// Riverworld's sky dome (`skydome.shader`, `use custom setting` 1,
    /// `haze_skydome`) fogs with that setting alone. At sky distance (the dome
    /// reaches 7400 units up and out) from the spawn its inscatter is blue:
    /// straight up about (0.104, 0.174, 0.499), at the horizon about (0.85,
    /// 0.88, 1.35) with the dome's own color extinguished. The numbers are a
    /// double-precision port of `compute_scattering` over the setting's
    /// multipliers, the port `curves_match_the_reference_port` holds the
    /// curves to. The controls: the disabled set scatters nothing, and the
    /// level's view setting (0, `haze_level`) is another blue.
    #[test]
    fn riverworld_skydome_setting_scatters_blue_at_sky_distance() {
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let tag = TagReference { group: Some(u32::from_be_bytes(*b"skya")), path: r"levels\multi\riverworld\sky\riverworld".to_owned() };
        let level = tags.runtime::<LevelAtmosphere>(&tag, &()).unwrap_or_else(|error| panic!("{error}"));
        let dome = custom_constants(&level, 1, None);
        let eye = [78.09, -56.76, 2.8];
        let (up_extinction, up) = compute_scattering(&dome, eye, [78.09, -56.76, 7396.0]);
        let (horizon_extinction, horizon) = compute_scattering(&dome, eye, [7500.0, -56.76, 2.8]);
        let (_, thin) = compute_scattering(&custom_constants(&level, 0, None), eye, [78.09, -56.76, 7396.0]);
        let close = |got: [f32; 3], want: [f32; 3], what: &str| {
            for (g, w) in got.iter().zip(want) {
                assert!(((g - w) / w).abs() < 0.01, "{what}: {got:?} against {want:?}");
            }
        };
        close(up, [0.104_104, 0.173_992, 0.498_808], "straight up");
        close(up_extinction, [0.881_276, 0.807_789, 0.640_569], "straight up, extinction");
        close(horizon, [0.853_794, 0.880_059, 1.345_657], "the horizon");
        assert!(horizon_extinction.iter().all(|e| *e < 1e-5), "the horizon's own color is gone: {horizon_extinction:?}");
        assert!(up[2] > 2.5 * up[0] && horizon[2] > horizon[0], "blue: {up:?} {horizon:?}");
        assert_eq!(compute_scattering(&DISABLED, eye, [78.09, -56.76, 7396.0]), ([1.0; 3], [0.0; 3]), "the control: unfogged");
        assert!((thin[2] - up[2]).abs() > 0.01, "the control: the view's setting is another blue ({thin:?})");
    }
}

#[cfg(test)]
mod tests_volumes {

    use super::*;
    use crate::sky_atm::atmosphere_fog_reach::dumpling_postprocess;

    /// Full within 1 of the origin, nothing past 3.
    fn volume(entry: Option<u16>) -> Dumpling {
        let square = |r: f32| [(-r, -r), (r, -r), (r, r), (-r, r)].map(|(x, y)| RealPoint3d { x, y, z: 0.0 }).to_vec();
        let mut volume = Dumpling { inner: square(1.0), outer: square(3.0), height: 10.0, sink: 1.0, inner_value: 0.8, outer_value: 0.4, entry, ..Dumpling::default() };
        dumpling_postprocess(&mut volume);
        volume
    }

    const HALFWAY: [f32; 3] = [2.0, 0.0, 0.0];
    const AWAY: [f32; 3] = [50.0, 0.0, 0.0];

    #[test]
    fn portal_camera_effects_blend_with_the_default_row() {
        let atmosphere = LevelAtmosphere { falloff_start: 0.0, falloff_power: 1.0, search_radius: 8.0, ..LevelAtmosphere::default() };
        let clusters = [(Some(2), 0.0), (None, 4.0), (Some(2), 4.0), (Some(3), 8.0)];
        assert_eq!(camera_fx_weights(&atmosphere, clusters.into_iter()), [(Some(2), 0.75), (None, 0.25)]);
    }

    /// Volumes first, the cluster takes the rest, and row 0 only what is left
    /// without a cluster; a negative index is row 0 in each step, a row past the
    /// palette keeps its share.
    #[test]
    fn the_cluster_takes_what_the_volumes_leave() {
        assert_eq!(volume_weights(&[volume(Some(2))], HALFWAY, Some(Some(1))), vec![(2, 0.5), (1, 0.5)]);
        assert_eq!(volume_weights(&[volume(Some(2))], [0.0; 3], Some(Some(1))), vec![(2, 1.0)]);
        assert_eq!(volume_weights(&[volume(Some(2))], HALFWAY, None), vec![(2, 0.5), (0, 0.5)]);
        assert_eq!(volume_weights(&[volume(None)], HALFWAY, Some(Some(900))), vec![(0, 0.5), (900, 0.5)]);
        assert_eq!(volume_weights(&[volume(Some(2))], AWAY, Some(None)), vec![(0, 1.0)]);
        // Two volumes at once: more than 1 together, divided at the end.
        assert_eq!(volume_weights(&[volume(Some(2)), volume(Some(3))], [0.0; 3], Some(Some(1))), vec![(2, 0.5), (3, 0.5)]);
    }

    #[test]
    fn rain_has_its_own_values_and_needs_a_palette() {
        let close = |got: Vec<(u16, f32)>, want: &[(u16, f32)]| {
            assert!(got.len() == want.len() && got.iter().zip(want).all(|(g, w)| g.0 == w.0 && (g.1 - w.1).abs() < 1e-6), "{got:?} vs {want:?}");
        };
        close(rain_weights(&[volume(Some(1))], [0.0; 3], 2), &[(1, 0.8), (0, 0.2)]);
        close(rain_weights(&[volume(Some(1))], HALFWAY, 2), &[(1, 0.6), (0, 0.4)]);
        close(rain_weights(&[volume(Some(2)), volume(None)], [0.0; 3], 2), &[(0, 1.0)]);
        assert!(rain_weights(&[volume(Some(1))], [0.0; 3], 0).is_empty());
    }
}

#[cfg(test)]
mod tests_weather {

    use super::*;

    fn tag(path: &str) -> TagReference {
        TagReference { group: Some(u32::from_be_bytes(*b"effe")), path: path.into() }
    }

    /// A cluster without an atmosphere names no weather in Halo 3 and that of
    /// the palette's first entry in ODST; never setting 0 for being the first.
    #[test]
    fn a_cluster_without_an_atmosphere_names_weather_by_game() {
        let palette: Vec<_> = [Some(3), Some(0), None].into_iter().map(|setting| AtmospherePaletteEntry { name: None, setting, tag: None }).collect();
        let named = |game, stored| weather_setting(game, stored, &palette);
        assert_eq!([None, Some(0), Some(1), Some(2), Some(9)].map(|stored| named(GameId::Halo3, stored)), [None, Some(3), Some(0), None, None]);
        assert_eq!([None, Some(1)].map(|stored| named(GameId::Halo3Odst, stored)), [Some(3), Some(0)]);
        assert_eq!(weather_setting(GameId::Halo3Odst, None, &[]), None, "no palette");
    }

    #[test]
    fn weather_is_one_effect_per_active_setting() {
        let effects = vec![Some(tag("rain")), None, Some(tag("snow"))];
        let active = [Some(2), None, Some(0), Some(2), Some(1), Some(0), Some(7)];
        let weather = weather_effects(&effects, active);
        assert_eq!(weather, vec![WeatherEffect { setting: 2, effect: tag("snow") }, WeatherEffect { setting: 0, effect: tag("rain") }]);
        assert!(weather_effects(&effects, [Some(1), None]).is_empty(), "a setting without an effect starts none");
    }
}
