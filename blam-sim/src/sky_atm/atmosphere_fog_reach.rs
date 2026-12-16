//! Reach's atmosphere fog (Ares has no Reach file; named after Reach's
//! `sky_atm/atmosphere_definition.cpp`): the `atmosphere_fog` (`fogg`) tag
//! and its load-time postprocess, the scenario's atmosphere palette and
//! dumplings, the per-view blend of one setting, and the constants the
//! screen fog pass and the transparents' per-vertex fog read. Package R-E.
//!
//! Sources (1-reach §5, 3-reach §4.7; X = Xbox 360 debug build, M = MCC
//! `reach_tag_test.exe`):
//!
//! - postprocess: `s_atmosphere_definition::postprocess` X `0x8279ffc0`,
//!   `0x8279f248`, `0x8279f2e8`; M `0x1407FEB40` (identical);
//! - selection: `c_atmosphere_fog_interface::sample_atmosphere` X
//!   `0x82723240`, M `0x140803F60`;
//! - blend: accumulate M `0x14089BAE0` (X `0x82775ff8`, `0x82776280`,
//!   `0x8279f558`), normalise M `0x14089BFE0`;
//! - constants: `s_atmosphere_parameters::precalculate_runtime_constants` X
//!   `0x82776408`, M `0x14089C140` / `0x1407FF2D0`; actual thickness X
//!   `0x8279f1a0`;
//! - LUT: `calculate_screen_fog_LUT_constants` X `0x827767e8`, M
//!   `0x14089BC90`;
//! - dumplings: `scenario_dumpling_test_point` X `0x82F9B1C8`, M
//!   `0x140355B40`.
//!
//! `sky_atm_parameters` is "NO LONGER USED" in Reach (1-reach §5.1): fog is
//! entirely this tag. Ares `sky_atm/atmosphere.cpp` is Halo 3's scattering
//! model, which Reach replaced with these height-fog layers; the names here
//! are the Reach 360 build's symbols as the reports give them, not Ares's.

use std::collections::HashMap;

use blam_tags::TagStruct;
use blam_tags::math::RealPoint3d;

use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

/// `K = log2(1000) = −log2(0.001)`: the optical depth at which the LUT's
/// range ends (1-reach §5.3; 3-reach §4.7).
const LUT_K: f32 = 9.965_784;

/// One of the two height-fog layers (`solo_fog_parameters_struct_definition`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SoloFog {
    pub base_height: f32,
    pub fog_height: f32,
    /// `fog thickness`: the layer's strength.
    pub thickness: f32,
    pub max_fog_distance: f32,
    /// `fog color`; × `fog color intensity` after the postprocess.
    pub color: [f32; 3],
    pub color_intensity: f32,
}

/// `fog light 1 tint`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FogLight {
    /// Degrees, as stored.
    pub pitch: f32,
    pub yaw: f32,
    pub angular_radius: f32,
    /// `tint color`; × `tint color intensity` after the postprocess.
    pub tint: [f32; 3],
    /// `tint color intensity`: the light's strength.
    pub intensity: f32,
    pub angular_falloff_steepness: f32,
    pub distance_falloff_steepness: f32,
    pub nearby_cutoff_percentage: f32,
    /// Filled by the postprocess: `(1 − 0.9·cos(π·r))` × the unit direction
    /// of pitch and yaw, `r = saturate(angular radius / 180)`.
    pub direction: [f32; 3],
}

/// The patchy fog fields (drawn by `c_patchy_fog::render_patchy_fog`, not by
/// the screen pass).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PatchyFog {
    pub sheet_density: f32,
    pub color_tint: [f32; 3],
    pub color_tint_inner: [f32; 3],
    pub intensity: f32,
    pub full_intensity_height: f32,
    pub half_intensity_height: f32,
    pub wind_direction: [f32; 3],
    pub reference_plane_height: f32,
}

/// The `Flags` field, by option name.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AtmosphereFlags {
    pub sky_fog: bool,
    pub ground_fog: bool,
    pub fog_light: bool,
    pub patchy_fog: bool,
    pub dont_auto_calc_threshold: bool,
}

/// One `atmosphere_fog` tag (`s_atmosphere_definition`, 188 bytes).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AtmosphereFogDefinition {
    pub flags: AtmosphereFlags,
    pub version: i8,
    pub distance_bias: f32,
    pub min_fog_threshold: f32,
    pub sky: SoloFog,
    pub ground: SoloFog,
    pub fog_light: FogLight,
    pub patchy: PatchyFog,
    pub weather_effect: Option<TagReference>,
}

fn rgb(s: &TagStruct<'_>, name: &str) -> [f32; 3] {
    let c = s.read_rgb(name);
    [c.red, c.green, c.blue]
}

fn vec3(s: &TagStruct<'_>, name: &str) -> [f32; 3] {
    let v = s.read_vec3(name);
    [v.i, v.j, v.k]
}

fn real(s: &TagStruct<'_>, name: &str) -> f32 {
    s.read_real(name).unwrap_or(0.0)
}

fn read_solo(s: Option<TagStruct<'_>>) -> SoloFog {
    let Some(s) = s else { return SoloFog::default() };
    SoloFog {
        base_height: real(&s, "base height"),
        fog_height: real(&s, "fog height"),
        thickness: real(&s, "fog thickness"),
        max_fog_distance: real(&s, "max fog distance"),
        color: rgb(&s, "fog color"),
        color_intensity: real(&s, "fog color intensity"),
    }
}

/// A `fogg` tag's root read by field name, as stored.
pub fn atmosphere_fog_read(root: TagStruct<'_>) -> AtmosphereFogDefinition {
    let names: Vec<String> = root.read_flag_names("Flags").unwrap_or_default().into_iter().map(|(_, n)| n.to_ascii_lowercase()).collect();
    let has = |n: &str| names.iter().any(|x| x == n);
    let flags = AtmosphereFlags {
        sky_fog: has("sky fog"),
        ground_fog: has("ground fog"),
        fog_light: has("fog light 1"),
        patchy_fog: has("patchy fog"),
        dont_auto_calc_threshold: has("dont auto calc threshold"),
    };
    let sub = |name: &str| root.field(name).and_then(|f| f.as_struct());
    let fog_light = sub("fog light 1 tint").map_or_else(FogLight::default, |l| FogLight {
        pitch: real(&l, "pitch angle"),
        yaw: real(&l, "yaw angle"),
        angular_radius: real(&l, "angular radius"),
        tint: rgb(&l, "tint color"),
        intensity: real(&l, "tint color intensity"),
        angular_falloff_steepness: real(&l, "angular falloff steepness"),
        distance_falloff_steepness: real(&l, "distance falloff steepness"),
        nearby_cutoff_percentage: real(&l, "nearby cutoff percentage"),
        direction: [0.0; 3],
    });
    AtmosphereFogDefinition {
        flags,
        version: root.read_int_any("Version").unwrap_or(0) as i8,
        distance_bias: real(&root, "distance bias"),
        min_fog_threshold: real(&root, "min fog threshold"),
        sky: read_solo(sub("sky fog")),
        ground: read_solo(sub("ground fog")),
        fog_light,
        patchy: PatchyFog {
            sheet_density: real(&root, "Sheet density"),
            color_tint: rgb(&root, "Color tint"),
            color_tint_inner: rgb(&root, "Color tint inner"),
            intensity: real(&root, "Intensity"),
            full_intensity_height: real(&root, "Full intensity height"),
            half_intensity_height: real(&root, "Half intensity height"),
            wind_direction: vec3(&root, "Wind direction"),
            reference_plane_height: real(&root, "Reference plane height"),
        },
        weather_effect: tag_ref_field(&root, "Weather effect"),
    }
}

fn saturate(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

fn max3(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2])
}

/// The automatic `min fog threshold` from the brightest colour `b`
/// (1-reach §5.2): `clamp(0.0125 · clamp(b, 1e-4, 100)^−0.45, 0.008, 0.038)`.
pub fn auto_min_fog_threshold(b: f32) -> f32 {
    (0.0125 * b.clamp(1e-4, 100.0).powf(-0.45)).clamp(0.008, 0.038)
}

/// `s_atmosphere_definition::postprocess` (X `0x8279ffc0`, M `0x1407FEB40`;
/// 1-reach §5.2, 3-reach §4.7), in place:
///
/// 1. a tag whose version byte is 0 or 1 gets its seven patchy-fog scale
///    floats set to 1.0 (M). Which seven is `[inferred]`: the patchy block's
///    `Color tint` (3), `Color tint inner` (3) and `Intensity`, the only seven
///    that read as scales;
/// 2. a cleared flag zeroes its block's strength: Sky Fog → sky thickness,
///    Ground Fog → ground thickness, Fog Light 1 → tint intensity, Patchy
///    Fog → sheet density;
/// 3. sky and ground `fog color *= fog color intensity`;
/// 4. the fog light's direction (pitch, yaw in degrees) scaled by
///    `1 − 0.9·cos(π·r)`, `r = saturate(angular radius / 180)`; `tint *=
///    intensity`;
/// 5. sky fog on and ground fog off: the two blocks are swapped and the
///    flags become ground only;
/// 6. unless `Dont Auto Calc Threshold`: the threshold from the brightest of
///    the sky colour, ground colour and tint ([`auto_min_fog_threshold`]);
///    "brightest" is taken as the largest channel after steps 3–4
///    `[inferred]`.
///
/// The step order is the reports' listing order `[inferred]`.
pub fn atmosphere_fog_postprocess(d: &mut AtmosphereFogDefinition) {
    if d.version == 0 || d.version == 1 {
        d.patchy.color_tint = [1.0; 3];
        d.patchy.color_tint_inner = [1.0; 3];
        d.patchy.intensity = 1.0;
    }
    if !d.flags.sky_fog {
        d.sky.thickness = 0.0;
    }
    if !d.flags.ground_fog {
        d.ground.thickness = 0.0;
    }
    if !d.flags.fog_light {
        d.fog_light.intensity = 0.0;
    }
    if !d.flags.patchy_fog {
        d.patchy.sheet_density = 0.0;
    }
    for layer in [&mut d.sky, &mut d.ground] {
        let k = layer.color_intensity;
        layer.color = layer.color.map(|c| c * k);
    }
    let l = &mut d.fog_light;
    let (p, y) = (l.pitch.to_radians(), l.yaw.to_radians());
    let r = saturate(l.angular_radius / 180.0);
    let length = 1.0 - 0.9 * (std::f32::consts::PI * r).cos();
    l.direction = [p.cos() * y.cos() * length, p.cos() * y.sin() * length, p.sin() * length];
    let k = l.intensity;
    l.tint = l.tint.map(|c| c * k);
    if d.flags.sky_fog && !d.flags.ground_fog {
        std::mem::swap(&mut d.sky, &mut d.ground);
        d.flags.sky_fog = false;
        d.flags.ground_fog = true;
    }
    if !d.flags.dont_auto_calc_threshold {
        let b = max3(d.sky.color).max(max3(d.ground.color)).max(max3(d.fog_light.tint));
        d.min_fog_threshold = auto_min_fog_threshold(b);
    }
}

// ---------------------------------------------------------------- dumplings

/// One `atmosphere dumplings` element: a prism over an inner and an outer
/// polygon in xy.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AtmosphereDumpling {
    pub inner: Vec<RealPoint3d>,
    pub outer: Vec<RealPoint3d>,
    pub height: f32,
    pub sink: f32,
    /// `inner value` / `outer value`: rain only (`scenario_dumpling_get_weight`).
    pub inner_value: f32,
    pub outer_value: f32,
    pub center: RealPoint3d,
    pub trivial_cull_radius_squared: f32,
    /// `atmosphere`: a palette index; `None` when negative.
    pub atmosphere: Option<u16>,
}

/// An `atmosphere dumplings` element read by field name.
pub fn atmosphere_dumpling_read(e: &TagStruct<'_>) -> AtmosphereDumpling {
    let atmosphere = e.read_int_any("atmosphere").and_then(|v| u16::try_from(v).ok());
    let Some(d) = e.field("dumpling").and_then(|f| f.as_struct()) else {
        return AtmosphereDumpling { atmosphere, ..AtmosphereDumpling::default() };
    };
    let points = |name: &str| -> Vec<RealPoint3d> {
        d.field(name).and_then(|f| f.as_block()).map(|b| b.iter().map(|p| p.read_point3d("position")).collect()).unwrap_or_default()
    };
    AtmosphereDumpling {
        inner: points("inner points"),
        outer: points("outer points"),
        height: real(&d, "height"),
        sink: real(&d, "sink"),
        inner_value: real(&d, "inner value"),
        outer_value: real(&d, "outer value"),
        center: d.read_point3d("center point"),
        trivial_cull_radius_squared: real(&d, "trivial cull radius squared"),
        atmosphere,
    }
}

/// Even-odd point-in-polygon test in xy.
fn inside_xy(poly: &[RealPoint3d], x: f32, y: f32) -> bool {
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + n - 1) % n]);
        if (a.y > y) != (b.y > y) && x < (b.x - a.x) * (y - a.y) / (b.y - a.y) + a.x {
            inside = !inside;
        }
    }
    inside
}

/// The distance in xy from `(x, y)` to the nearest point of a polygon's
/// edges (a single point when the polygon has one).
fn distance_xy(poly: &[RealPoint3d], x: f32, y: f32) -> f32 {
    let n = poly.len();
    let mut best = f32::MAX;
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        let (ex, ey) = (b.x - a.x, b.y - a.y);
        let len2 = ex * ex + ey * ey;
        let t = if len2 > 0.0 { saturate(((x - a.x) * ex + (y - a.y) * ey) / len2) } else { 0.0 };
        let (dx, dy) = (a.x + ex * t - x, a.y + ey * t - y);
        best = best.min((dx * dx + dy * dy).sqrt());
    }
    best
}

/// `scenario_dumpling_test_point` (X `0x82F9B1C8`, M `0x140355B40`;
/// 3-reach §4.7): the dumpling's weight at `p`.
///
/// - farther than the trivial cull radius from the centre: 0;
/// - above the highest point + `height`, or below the lowest − `sink`: 0
///   (over the points of both polygons `[inferred]`);
/// - outside the outer polygon: 0; inside the inner one: 1;
/// - between: `d_outer / (d_inner + d_outer)`, each the distance to the
///   nearest point of that polygon's edges.
pub fn scenario_dumpling_test_point(d: &AtmosphereDumpling, p: RealPoint3d) -> f32 {
    let (dx, dy, dz) = (p.x - d.center.x, p.y - d.center.y, p.z - d.center.z);
    if dx * dx + dy * dy + dz * dz > d.trivial_cull_radius_squared {
        return 0.0;
    }
    let zs = d.inner.iter().chain(&d.outer).map(|q| q.z);
    let (lo, hi) = zs.fold((f32::MAX, f32::MIN), |(lo, hi), z| (lo.min(z), hi.max(z)));
    if d.outer.is_empty() || p.z > hi + d.height || p.z < lo - d.sink {
        return 0.0;
    }
    if !inside_xy(&d.outer, p.x, p.y) {
        return 0.0;
    }
    if !d.inner.is_empty() && inside_xy(&d.inner, p.x, p.y) {
        return 1.0;
    }
    if d.inner.is_empty() {
        return 1.0;
    }
    let d_inner = distance_xy(&d.inner, p.x, p.y);
    let d_outer = distance_xy(&d.outer, p.x, p.y);
    let sum = d_inner + d_outer;
    if sum > 0.0 { d_outer / sum } else { 1.0 }
}

/// `sample_atmosphere`'s weights (M `0x140803F60`; 1-reach §5.1, 3-reach
/// §4.7) as `(palette index, weight)`, one entry per index:
///
/// 1. a palette of one entry: weight 1 on entry 0;
/// 2. otherwise each dumpling at the camera adds its test weight to its
///    `atmosphere` index (a negative index counts as 0, the accumulator's
///    rule, M `0x14089BAE0`);
/// 3. while the total is below 1 the camera cluster's `atmosphere index`
///    gets `(1 − total) + 1e-4`; an index ≤ 0 or none counts as entry 0, so
///    entry 0 takes the rest whenever the cluster names none.
pub fn sample_atmosphere_weights(palette_len: usize, dumplings: &[AtmosphereDumpling], cluster_atmosphere: Option<i16>, camera: RealPoint3d) -> Vec<(u16, f32)> {
    if palette_len == 0 {
        return Vec::new();
    }
    if palette_len == 1 {
        return vec![(0, 1.0)];
    }
    let mut out: Vec<(u16, f32)> = Vec::new();
    let add = |index: u16, w: f32, out: &mut Vec<(u16, f32)>| match out.iter_mut().find(|(i, _)| *i == index) {
        Some(e) => e.1 += w,
        None => out.push((index, w)),
    };
    let mut total = 0.0f32;
    for d in dumplings {
        let w = scenario_dumpling_test_point(d, camera);
        if w > 0.0 {
            add(d.atmosphere.unwrap_or(0), w, &mut out);
            total += w;
        }
    }
    if total < 1.0 {
        let index = cluster_atmosphere.filter(|&i| i > 0).map_or(0, |i| i as u16);
        add(index, (1.0 - total) + 1e-4, &mut out);
    }
    out
}

// ---------------------------------------------------------------- the blend

/// One view's blended atmosphere (`s_atmosphere_parameters`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AtmosphereParameters {
    pub distance_bias: f32,
    /// `saturate(1 − Σ(w·min fog threshold)/total)` (M `0x14089BFE0`):
    /// what vector 3's `w` carries.
    pub threshold_complement: f32,
    /// Thickness averaged by blend weight; the other fields by blend weight
    /// × thickness.
    pub sky: SoloFog,
    pub ground: SoloFog,
    /// Intensity averaged by blend weight; the other fields by blend weight
    /// where the light's intensity is above 0.
    pub fog_light: FogLight,
    pub patchy: PatchyFog,
    pub total_weight: f32,
}

#[derive(Default)]
struct SoloSum {
    strength: f32,
    weight: f32,
    acc: SoloFog,
}

impl SoloSum {
    fn add(&mut self, f: &SoloFog, w: f32) {
        self.strength += w * f.thickness;
        let s = w * f.thickness;
        self.weight += s;
        self.acc.base_height += s * f.base_height;
        self.acc.fog_height += s * f.fog_height;
        self.acc.max_fog_distance += s * f.max_fog_distance;
        for c in 0..3 {
            self.acc.color[c] += s * f.color[c];
        }
    }

    fn finish(self, total: f32) -> SoloFog {
        let k = if self.weight > 0.0 { 1.0 / self.weight } else { 0.0 };
        SoloFog {
            base_height: self.acc.base_height * k,
            fog_height: self.acc.fog_height * k,
            thickness: self.strength / total,
            max_fog_distance: self.acc.max_fog_distance * k,
            color: self.acc.color.map(|c| c * k),
            color_intensity: 1.0,
        }
    }
}

/// The accumulate and normalise steps (M `0x14089BAE0`, `0x14089BFE0`;
/// 1-reach §5.1, 3-reach §4.7) over `(setting, weight)`: sums `w`, `w ·
/// distance bias`, `w · min fog threshold` and per block `w · strength`
/// (sky and ground thickness, fog-light intensity, patchy sheet density);
/// each block's other fields weighted by `w · strength` (the fog light's by
/// `w` when its intensity is above 0), so colours average by strength while
/// the strengths average by blend weight. `total = max(Σw, 1e-4)`.
///
/// The per-field weights passed to the block accumulators are xmm arguments
/// MCC's decompile drops; the 360 reading stands (3-reach §4.7 item 8), and
/// weighting heights and distances like the colours is `[inferred]`.
pub fn atmosphere_accumulate(settings: &[(&AtmosphereFogDefinition, f32)]) -> AtmosphereParameters {
    let mut sum_w = 0.0f32;
    let mut bias = 0.0f32;
    let mut threshold = 0.0f32;
    let (mut sky, mut ground) = (SoloSum::default(), SoloSum::default());
    let mut light_strength = 0.0f32;
    let mut light_weight = 0.0f32;
    let mut light = FogLight::default();
    let mut patchy_strength = 0.0f32;
    let mut patchy_weight = 0.0f32;
    let mut patchy = PatchyFog::default();
    for &(d, w) in settings {
        sum_w += w;
        bias += w * d.distance_bias;
        threshold += w * d.min_fog_threshold;
        sky.add(&d.sky, w);
        ground.add(&d.ground, w);
        let l = &d.fog_light;
        light_strength += w * l.intensity;
        if l.intensity > 0.0 {
            light_weight += w;
            for c in 0..3 {
                light.tint[c] += w * l.tint[c];
                light.direction[c] += w * l.direction[c];
            }
            light.angular_falloff_steepness += w * l.angular_falloff_steepness;
            light.distance_falloff_steepness += w * l.distance_falloff_steepness;
            light.nearby_cutoff_percentage += w * l.nearby_cutoff_percentage;
        }
        let p = &d.patchy;
        patchy_strength += w * p.sheet_density;
        let s = w * p.sheet_density;
        patchy_weight += s;
        for c in 0..3 {
            patchy.color_tint[c] += s * p.color_tint[c];
            patchy.color_tint_inner[c] += s * p.color_tint_inner[c];
            patchy.wind_direction[c] += s * p.wind_direction[c];
        }
        patchy.intensity += s * p.intensity;
        patchy.full_intensity_height += s * p.full_intensity_height;
        patchy.half_intensity_height += s * p.half_intensity_height;
        patchy.reference_plane_height += s * p.reference_plane_height;
    }
    let total = sum_w.max(1e-4);
    let kl = if light_weight > 0.0 { 1.0 / light_weight } else { 0.0 };
    let light = FogLight {
        intensity: light_strength / total,
        tint: light.tint.map(|c| c * kl),
        direction: light.direction.map(|c| c * kl),
        angular_falloff_steepness: light.angular_falloff_steepness * kl,
        distance_falloff_steepness: light.distance_falloff_steepness * kl,
        nearby_cutoff_percentage: light.nearby_cutoff_percentage * kl,
        ..FogLight::default()
    };
    let kp = if patchy_weight > 0.0 { 1.0 / patchy_weight } else { 0.0 };
    let patchy = PatchyFog {
        sheet_density: patchy_strength / total,
        color_tint: patchy.color_tint.map(|c| c * kp),
        color_tint_inner: patchy.color_tint_inner.map(|c| c * kp),
        intensity: patchy.intensity * kp,
        full_intensity_height: patchy.full_intensity_height * kp,
        half_intensity_height: patchy.half_intensity_height * kp,
        wind_direction: patchy.wind_direction.map(|c| c * kp),
        reference_plane_height: patchy.reference_plane_height * kp,
    };
    AtmosphereParameters {
        distance_bias: bias / total,
        threshold_complement: saturate(1.0 - threshold / total),
        sky: sky.finish(total),
        ground: ground.finish(total),
        fog_light: light,
        patchy,
        total_weight: sum_w,
    }
}

// ---------------------------------------------------------------- constants

/// The screen fog pass's seven vectors and fog type (PS c200–206, MCC
/// cbuffer 0x80 registers 0–6; VS c232–238 for the screen VS).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ScreenFogConstants {
    pub vectors: [[f32; 4]; 7],
    /// 0 none, 1 fog, 2 fog with fog light.
    pub fog_type: u8,
}

/// A layer's actual thickness (X `0x8279f1a0`, M `0x14089C140`): `0.01·t`,
/// with `t = max(0, 2(t − 1e-4))` below 2e-4.
pub fn actual_thickness(t: f32) -> f32 {
    let t = if t < 2e-4 { (2.0 * (t - 1e-4)).max(0.0) } else { t };
    0.01 * t
}

/// `precalculate_runtime_constants` (X `0x82776408`, M `0x14089C140`,
/// `0x1407FF2D0`; 1-reach §5.3, 3-reach §4.7):
///
/// | Vector | Contents |
/// | --- | --- |
/// | 0 | sky colour, sky actual thickness |
/// | 1 | sky fog height, base height, max fog distance, distance bias |
/// | 2 | ground colour, ground actual thickness |
/// | 3 | ground fog height, base height, max fog distance, threshold complement |
/// | 4 | fog-light direction normalised, `radius_scale = 1/(1.001 − c)`, `c = (|dir| − 1)/−0.9` |
/// | 5 | fog-light colour, `radius_offset = −c · radius_scale` |
/// | 6 | angular falloff, distance falloff, nearby cutoff, 0 |
///
/// The fog type is 0 when neither layer has thickness, 2 when the fog light
/// has intensity, else 1 (what makes a layer or the light "active" is
/// `[inferred]`: a strength above 0).
pub fn precalculate_runtime_constants(a: &AtmosphereParameters) -> ScreenFogConstants {
    let (s, g, l) = (&a.sky, &a.ground, &a.fog_light);
    let len = (l.direction[0] * l.direction[0] + l.direction[1] * l.direction[1] + l.direction[2] * l.direction[2]).sqrt();
    let dir = if len > 0.0 { l.direction.map(|c| c / len) } else { [0.0, 0.0, 1.0] };
    let c = (len - 1.0) / -0.9;
    let radius_scale = 1.0 / (1.001 - c);
    let fog = s.thickness > 0.0 || g.thickness > 0.0;
    let fog_type = match (fog, l.intensity > 0.0) {
        (false, _) => 0,
        (true, true) => 2,
        (true, false) => 1,
    };
    ScreenFogConstants {
        vectors: [
            [s.color[0], s.color[1], s.color[2], actual_thickness(s.thickness)],
            [s.fog_height, s.base_height, s.max_fog_distance, a.distance_bias],
            [g.color[0], g.color[1], g.color[2], actual_thickness(g.thickness)],
            [g.fog_height, g.base_height, g.max_fog_distance, a.threshold_complement],
            [dir[0], dir[1], dir[2], radius_scale],
            [l.tint[0], l.tint[1], l.tint[2], -c * radius_scale],
            [l.angular_falloff_steepness, l.distance_falloff_steepness, l.nearby_cutoff_percentage, 0.0],
        ],
        fog_type,
    }
}

/// `calculate_screen_fog_LUT_constants` (X `0x827767e8`, M `0x14089BC90`;
/// 1-reach §5.3): the four LUT vectors for a camera at height `camera_z`
/// (VS c232–235 / MCC cbuffer 0x6E 0–3 for transparents; PS c232–235 /
/// cbuffer 0x80 7–10 for the screen pass). A layer's range is `K /
/// thickness` with its actual thickness `[inferred: which thickness]`, 100
/// when that is at most 1e-6; a layer is active when its thickness is above
/// 0 `[inferred]`.
pub fn screen_fog_lut_constants(a: &AtmosphereParameters, camera_z: f32) -> [[f32; 4]; 4] {
    let (s, g) = (&a.sky, &a.ground);
    let (ts, tg) = (actual_thickness(s.thickness), actual_thickness(g.thickness));
    let (sky_active, ground_active) = (s.thickness > 0.0, g.thickness > 0.0);
    let mut ground_top = g.fog_height + g.base_height;
    let mut sky_top = s.fog_height + s.base_height;
    let mut ground_range = if tg > 1e-6 { LUT_K / tg } else { 100.0 };
    let mut sky_range = if ts > 1e-6 { LUT_K / ts } else { 100.0 };
    if !ground_active {
        ground_top = sky_top - 1.0;
        ground_range = sky_range;
    }
    if !sky_active {
        sky_top = ground_top + 1.0;
        sky_range = ground_range;
    }
    sky_top = sky_top.max(ground_top + 30.0);
    let floor = ground_top.min(camera_z) - ground_range;
    let ceiling = sky_top.min(camera_z + sky_range);
    let half = (ceiling + floor) / 2.0;
    let middle = (if sky_active && ground_active { ground_top } else { half }).min(half);
    let n = (ceiling - floor).log2();
    let m = (middle - floor).log2();
    let a_ = 2f32.powf(-n / (m - n));
    let b = n - m;
    [
        [10000.0, 0.0001, floor, ceiling],
        [a_, b, camera_z.clamp(floor.min(ceiling), ceiling.max(floor)), middle],
        [1.0 / b, a_.log2(), a_.log2(), 0.0],
        [1.0 / (ceiling - middle), -middle / (ceiling - middle), 1.0 / (middle - floor), -floor / (middle - floor)],
    ]
}

// ---------------------------------------------------------------- the level

/// One `atmosphere` palette entry.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReachAtmospherePaletteEntry {
    pub name: Option<String>,
    /// `atmosphere`: the `atmosphere_fog` tag.
    pub tag: Option<TagReference>,
    /// The tag as a [`ReachAtmosphere::settings`] index; `None` for a null or
    /// unreadable reference.
    pub setting: Option<usize>,
}

/// What [`ReachAtmosphere::sample`] returns: the weights, the blended
/// setting and the screen pass constants.
pub type AtmosphereSample = (Vec<(u16, f32)>, AtmosphereParameters, ScreenFogConstants);

/// A Reach level's atmosphere: what `sample_atmosphere` reads.
#[derive(Debug, Clone, Default)]
pub struct ReachAtmosphere {
    /// `atmosphere globals` (`atgf`): patchy-fog texture and underwater
    /// settings. Fog runs only when it is set.
    pub globals: Option<TagReference>,
    pub palette: Vec<ReachAtmospherePaletteEntry>,
    /// Each `atmosphere_fog` tag read once and postprocessed.
    pub settings: Vec<(TagReference, AtmosphereFogDefinition)>,
    pub dumplings: Vec<AtmosphereDumpling>,
    /// The dumplings came from the `scenario_dumplings_resource`.
    pub dumplings_from_resource: Option<String>,
}

impl ReachAtmosphere {
    /// One view's fog for a camera at `camera` in a cluster whose stored
    /// `atmosphere index` is `cluster_atmosphere`: the weights, the blended
    /// setting and the screen pass constants. `None` where the game fogs
    /// nothing: no `atmosphere globals` or an empty palette (M `0x140803F60`;
    /// the game-state fog flag is on in a preview, 3-reach §4.7). Palette
    /// entries whose tag is missing contribute nothing to the blend.
    pub fn sample(&self, cluster_atmosphere: Option<i16>, camera: RealPoint3d) -> Option<AtmosphereSample> {
        self.globals.as_ref()?;
        if self.palette.is_empty() {
            return None;
        }
        let weights = sample_atmosphere_weights(self.palette.len(), &self.dumplings, cluster_atmosphere, camera);
        let settings: Vec<(&AtmosphereFogDefinition, f32)> = weights
            .iter()
            .filter_map(|&(i, w)| {
                let s = self.palette.get(usize::from(i))?.setting?;
                Some((&self.settings.get(s)?.1, w))
            })
            .collect();
        let parameters = atmosphere_accumulate(&settings);
        let constants = precalculate_runtime_constants(&parameters);
        Some((weights, parameters, constants))
    }
}

const DUMPLINGS_RESOURCE: &str = "scenario_dumplings_resource";

fn read_dumplings(root: &TagStruct<'_>) -> Vec<AtmosphereDumpling> {
    root.field("atmosphere dumplings").and_then(|f| f.as_block()).map(|b| b.iter().map(|e| atmosphere_dumpling_read(&e)).collect()).unwrap_or_default()
}

/// The level's atmosphere: the scenario's `atmosphere globals`, its
/// `atmosphere` palette and `atmosphere dumplings` (from the
/// `scenario_dumplings_resource` the scenario names, when it reads; that the
/// resource replaces the inline block as the other resource types do is
/// `[inferred]`), and each palette tag read once and postprocessed.
pub fn reach_atmosphere_load(p: &BackendTags, level: &Level, warnings: &mut Vec<String>) -> ReachAtmosphere {
    let mut out = ReachAtmosphere::default();
    let mut raw: Vec<(Option<String>, Option<TagReference>)> = Vec::new();
    let mut resource = None;
    match p.read_tag_shared("scenario", &level.scenario.path) {
        Ok(t) => {
            let root = t.root();
            out.globals = tag_ref_field(&root, "atmosphere globals");
            if let Some(b) = root.field("atmosphere").and_then(|f| f.as_block()) {
                raw = b.iter().map(|e| (e.read_string_id("name"), tag_ref_field(&e, "atmosphere"))).collect();
            }
            out.dumplings = read_dumplings(&root);
            resource = root
                .descend("scenario resources[0]/new split resources[0]")
                .and_then(|s| tag_ref_field(&s, "dumpling reference resource"));
        }
        Err(e) => warnings.push(format!("scenario {}: {e}", level.scenario.path)),
    }
    // The palette comes from the layer that owns the cluster data, as the
    // cluster indices index it: the `scenario_cluster_data_resource` when the
    // scenario merged one (its `atmosphere palette`), else the scenario
    // (E-H's rule for Halo 3, the same resource layout in Reach).
    if let Some(src) = level.scenario.merges.sources.iter().find(|s| s.group == "scenario_cluster_data_resource") {
        match p.read_tag_shared(&src.group, &src.path) {
            Ok(t) => {
                if let Some(b) = t.root().field("atmosphere palette").and_then(|f| f.as_block()) {
                    raw = b.iter().map(|e| (e.read_string_id("name"), tag_ref_field(&e, "atmosphere"))).collect();
                }
            }
            Err(e) => warnings.push(format!("{} {}: {e}", src.group, src.path)),
        }
    }
    if let Some(r) = resource {
        match p.read_tag_shared(DUMPLINGS_RESOURCE, &r.path) {
            Ok(t) => {
                out.dumplings = read_dumplings(&t.root());
                out.dumplings_from_resource = Some(r.path);
            }
            Err(e) => warnings.push(format!("{DUMPLINGS_RESOURCE} {}: {e} (the scenario's own dumplings are used)", r.path)),
        }
    }
    let mut seen: HashMap<String, Option<usize>> = HashMap::new();
    for (name, tag) in raw {
        let setting = tag.as_ref().and_then(|r| {
            *seen.entry(r.path.to_ascii_lowercase()).or_insert_with(|| match p.read_reference_shared(r) {
                Ok(t) => {
                    let mut d = atmosphere_fog_read(t.root());
                    atmosphere_fog_postprocess(&mut d);
                    out.settings.push((r.clone(), d));
                    Some(out.settings.len() - 1)
                }
                Err(e) => {
                    warnings.push(format!("atmosphere {} {}: {e}", crate::tag_files::reference_group_name(r), r.path));
                    None
                }
            })
        });
        out.palette.push(ReachAtmospherePaletteEntry { name, tag, setting });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pt(x: f32, y: f32, z: f32) -> RealPoint3d {
        RealPoint3d { x, y, z }
    }

    fn square(h: f32) -> Vec<RealPoint3d> {
        vec![pt(-h, -h, 0.0), pt(h, -h, 0.0), pt(h, h, 0.0), pt(-h, h, 0.0)]
    }

    fn dumpling(atmosphere: u16) -> AtmosphereDumpling {
        AtmosphereDumpling {
            inner: square(1.0),
            outer: square(3.0),
            height: 10.0,
            sink: 1.0,
            center: pt(0.0, 0.0, 0.0),
            trivial_cull_radius_squared: 100.0,
            atmosphere: Some(atmosphere),
            ..AtmosphereDumpling::default()
        }
    }

    #[test]
    fn threshold_formula_and_clamps() {
        // 0.0125 · 1^−0.45 = 0.0125, inside the clamps.
        assert!((auto_min_fog_threshold(1.0) - 0.0125).abs() < 1e-6);
        // Dark → the upper clamp; bright → the lower.
        assert_eq!(auto_min_fog_threshold(0.0), 0.038);
        assert_eq!(auto_min_fog_threshold(1000.0), 0.008);
        // The postprocess uses the brightest colour after × intensity.
        let mut d = AtmosphereFogDefinition { flags: AtmosphereFlags { sky_fog: true, ground_fog: true, ..Default::default() }, ..Default::default() };
        d.sky = SoloFog { thickness: 1.0, color: [0.5, 0.2, 0.1], color_intensity: 2.0, ..SoloFog::default() };
        d.version = 2;
        atmosphere_fog_postprocess(&mut d);
        assert_eq!(d.sky.color, [1.0, 0.4, 0.2]);
        assert!((d.min_fog_threshold - 0.0125).abs() < 1e-6);
        // `Dont Auto Calc Threshold` keeps the stored value.
        let mut k = AtmosphereFogDefinition { min_fog_threshold: 0.5, ..Default::default() };
        k.flags.dont_auto_calc_threshold = true;
        atmosphere_fog_postprocess(&mut k);
        assert_eq!(k.min_fog_threshold, 0.5);
    }

    #[test]
    fn sky_only_becomes_ground_and_cleared_flags_zero_strengths() {
        let mut d = AtmosphereFogDefinition { version: 2, ..Default::default() };
        d.flags.sky_fog = true;
        d.sky = SoloFog { base_height: 5.0, thickness: 0.4, color_intensity: 1.0, ..SoloFog::default() };
        d.ground = SoloFog { base_height: -5.0, thickness: 0.9, color_intensity: 1.0, ..SoloFog::default() };
        d.fog_light.intensity = 3.0;
        d.patchy.sheet_density = 2.0;
        atmosphere_fog_postprocess(&mut d);
        assert!(!d.flags.sky_fog && d.flags.ground_fog);
        assert_eq!((d.ground.base_height, d.ground.thickness), (5.0, 0.4));
        // The old ground (flag clear) was zeroed before the swap.
        assert_eq!((d.sky.base_height, d.sky.thickness), (-5.0, 0.0));
        assert_eq!(d.fog_light.intensity, 0.0);
        assert_eq!(d.patchy.sheet_density, 0.0);
        // Both on: no swap.
        let mut e = AtmosphereFogDefinition { version: 2, ..Default::default() };
        e.flags.sky_fog = true;
        e.flags.ground_fog = true;
        e.sky.base_height = 5.0;
        atmosphere_fog_postprocess(&mut e);
        assert!(e.flags.sky_fog && e.sky.base_height == 5.0);
    }

    #[test]
    fn fog_light_direction_length_follows_the_radius() {
        let mut d = AtmosphereFogDefinition { version: 2, ..Default::default() };
        d.flags.fog_light = true;
        d.fog_light = FogLight { pitch: 90.0, angular_radius: 0.0, intensity: 1.0, ..FogLight::default() };
        atmosphere_fog_postprocess(&mut d);
        // r = 0: length 1 − 0.9 = 0.1, straight up.
        assert!((d.fog_light.direction[2] - 0.1).abs() < 1e-5);
        let a = AtmosphereParameters { fog_light: d.fog_light, ..Default::default() };
        let k = precalculate_runtime_constants(&a);
        // c = (0.1 − 1)/−0.9 = 1 → radius_scale = 1/0.001.
        assert!((k.vectors[4][3] - 1000.0).abs() < 1.0);
        assert!((k.vectors[5][3] + 1000.0).abs() < 1.0);
        assert!((k.vectors[4][2] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn dumpling_weights() {
        let d = dumpling(1);
        assert_eq!(scenario_dumpling_test_point(&d, pt(0.0, 0.0, 1.0)), 1.0);
        // Halfway between inner (|x| = 1) and outer (|x| = 3): d_in = d_out = 1.
        assert!((scenario_dumpling_test_point(&d, pt(2.0, 0.0, 1.0)) - 0.5).abs() < 1e-6);
        // Nearer the inner edge weighs more.
        assert!((scenario_dumpling_test_point(&d, pt(1.5, 0.0, 1.0)) - 0.75).abs() < 1e-6);
        assert_eq!(scenario_dumpling_test_point(&d, pt(4.0, 0.0, 1.0)), 0.0);
        // Above the top + height, below the bottom − sink, beyond the cull.
        assert_eq!(scenario_dumpling_test_point(&d, pt(0.0, 0.0, 10.5)), 0.0);
        assert_eq!(scenario_dumpling_test_point(&d, pt(0.0, 0.0, -1.5)), 0.0);
        let far = AtmosphereDumpling { trivial_cull_radius_squared: 0.5, ..dumpling(1) };
        assert_eq!(scenario_dumpling_test_point(&far, pt(0.0, 0.0, 1.0)), 0.0);
    }

    #[test]
    fn weight_rule() {
        let camera = pt(2.0, 0.0, 1.0);
        assert_eq!(sample_atmosphere_weights(1, &[dumpling(1)], Some(3), camera), [(0, 1.0)]);
        assert!(sample_atmosphere_weights(0, &[], None, camera).is_empty());
        // A dumpling at half weight, the cluster takes the rest + 1e-4.
        let w = sample_atmosphere_weights(4, &[dumpling(1)], Some(2), camera);
        assert_eq!(w.len(), 2);
        assert_eq!(w[0], (1, 0.5));
        assert_eq!(w[1].0, 2);
        assert!((w[1].1 - 0.5001).abs() < 1e-6);
        // Cluster −1 (and 0, and none) lands on entry 0.
        for c in [Some(-1), Some(0), None] {
            let w = sample_atmosphere_weights(4, &[], c, camera);
            assert_eq!(w.len(), 1);
            assert_eq!(w[0].0, 0);
        }
        // A full dumpling leaves nothing for the cluster.
        let w = sample_atmosphere_weights(4, &[dumpling(3)], Some(2), pt(0.0, 0.0, 1.0));
        assert_eq!(w, [(3, 1.0)]);
    }

    #[test]
    fn blend_averages_colour_by_strength_and_thickness_by_weight() {
        let a = AtmosphereFogDefinition { sky: SoloFog { thickness: 1.0, color: [1.0, 0.0, 0.0], ..SoloFog::default() }, ..AtmosphereFogDefinition::default() };
        let b = AtmosphereFogDefinition { sky: SoloFog { thickness: 0.0, color: [0.0, 1.0, 0.0], ..SoloFog::default() }, ..AtmosphereFogDefinition::default() };
        let p = atmosphere_accumulate(&[(&a, 0.5), (&b, 0.5)]);
        assert!((p.sky.thickness - 0.5).abs() < 1e-6);
        // b has no strength: the colour is a's alone.
        assert_eq!(p.sky.color, [1.0, 0.0, 0.0]);
    }

    #[test]
    fn lut_constants_hand_case() {
        let a = AtmosphereParameters {
            // Ground: top 10, thickness 1 → actual 0.01, range K/0.01.
            ground: SoloFog { base_height: 0.0, fog_height: 10.0, thickness: 1.0, ..SoloFog::default() },
            // Sky: top 20, below ground top + 30 → raised to 40.
            sky: SoloFog { base_height: 15.0, fog_height: 5.0, thickness: 1.0, ..SoloFog::default() },
            ..AtmosphereParameters::default()
        };
        let range = LUT_K / 0.01;
        let l = screen_fog_lut_constants(&a, 0.0);
        let floor = 0.0f32.min(10.0) - range;
        let ceiling = 40.0f32.min(range);
        assert!((l[0][2] - floor).abs() < 1e-3);
        assert!((l[0][3] - ceiling).abs() < 1e-3, "the +30 rule: {}", l[0][3]);
        // Both active: middle = min(ground top, (C + F)/2).
        assert!((l[1][3] - 10.0f32.min((ceiling + floor) / 2.0)).abs() < 1e-3);
        assert_eq!(l[0][0], 10000.0);
        // Without the +30 rule the ceiling would be 20: it must not be.
        assert!((l[0][3] - 20.0).abs() > 1.0);
        // Ground inactive: its top is sky top − 1, its range the sky's.
        let mut s = a;
        s.ground.thickness = 0.0;
        let l = screen_fog_lut_constants(&s, 0.0);
        assert!((l[0][2] - (0.0f32.min(19.0) - range)).abs() < 1e-3);
    }

    #[test]
    fn actual_thickness_ramps_below_two_ten_thousandths() {
        assert_eq!(actual_thickness(0.5), 0.005);
        assert_eq!(actual_thickness(0.00005), 0.0);
        assert!((actual_thickness(0.00015) - 0.01 * 0.0001).abs() < 1e-9);
    }
}
