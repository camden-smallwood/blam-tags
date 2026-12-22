//! Reach's atmosphere fog (Ares has no Reach file; named after Reach's
//! `sky_atm/atmosphere_definition.cpp`): the `atmosphere_fog` (`fogg`) tag
//! and its load step, the scenario's atmosphere palette, the volumes that
//! choose from it, the blend of a view's settings, and the constants the
//! screen fog pass and the transparents' per-vertex fog read.
//!
//! Sources (X = Xbox 360 debug build, M = MCC `reach_tag_test.exe`, S =
//! Reach's Sapien):
//!
//! - load step: `s_atmosphere_definition::postprocess` X `0x8279ffc0`,
//!   `0x8279f248`, `0x8279f2e8`; M `0x1407FEB40`; S `0x140B3B060`;
//! - which settings, and how much of each:
//!   [`setting_weights`](super::atmosphere::setting_weights);
//! - blend: accumulate M `0x14089BAE0` (X `0x82775ff8`, `0x82776280`,
//!   `0x8279f558`), S `0x140BDBD10`, normalize M `0x14089BFE0`;
//! - constants: `s_atmosphere_parameters::precalculate_runtime_constants` X
//!   `0x82776408`, M `0x14089C140` / `0x1407FF2D0`; actual thickness X
//!   `0x8279f1a0`;
//! - LUT: `calculate_screen_fog_LUT_constants` X `0x827767e8`, M
//!   `0x14089BC90`;
//! - dumplings: load step S `0x14044AE70` (Halo 4 `0x14051C690`), test
//!   `scenario_dumpling_test_point` X `0x82F9B1C8`, M `0x140355B40`.
//!
//! `sky_atm_parameters` is "NO LONGER USED" in Reach: fog is entirely this
//! tag. Ares `sky_atm/atmosphere.cpp` is Halo 3's scattering model, which
//! Reach replaced with these height-fog layers; the names here are the Reach
//! 360 build's symbols, not Ares's.

use std::collections::HashMap;

use blam_tags::TagStruct;
use blam_tags::math::RealPoint3d;

use super::patchy_fog::tag_reference;
use crate::scenario::scenario_layers::Category;
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::{TagLoadError, Tags};
use blam_tags_definitions::runtime::TagReference;

/// `K = log2(1000) = −log2(0.001)`: the optical depth at which the LUT's
/// range ends.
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
    /// `Color tint` and `Color tint inner`, each × `Intensity` after postprocess.
    pub color_tint: [f32; 3],
    pub color_tint_inner: [f32; 3],
    /// `Intensity` as authored; 1 once baked into the tints.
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

impl RuntimeTag for AtmosphereFogDefinition {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let mut fog = atmosphere_fog_read(tag.root());
        atmosphere_fog_postprocess(&mut fog);
        Ok(fog)
    }

    fn heap_bytes(&self) -> usize {
        self.weather_effect.as_ref().map_or(0, |tag| tag.path.capacity())
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

fn read_solo(fog: &TagStruct<'_>, name: &str) -> SoloFog {
    let Some(s) = fog.field(name).and_then(|f| f.as_struct()) else { return SoloFog::default() };
    SoloFog {
        base_height: s.real("base height"),
        fog_height: s.real("fog height"),
        thickness: s.real("fog thickness"),
        max_fog_distance: s.real("max fog distance"),
        color: s.rgb("fog color"),
        color_intensity: s.real("fog color intensity"),
    }
}

/// A `fogg` tag's root read by field name, as stored.
pub fn atmosphere_fog_read(root: TagStruct<'_>) -> AtmosphereFogDefinition {
    let has = |option: &str| root.has_flag("Flags", option);
    let flags = AtmosphereFlags {
        sky_fog: has("Sky Fog"),
        ground_fog: has("Ground Fog"),
        fog_light: has("Fog Light 1"),
        patchy_fog: has("Patchy Fog"),
        dont_auto_calc_threshold: has("Dont Auto Calc Threshold"),
    };
    let fog_light = root.field("fog light 1 tint").and_then(|f| f.as_struct()).map_or_else(FogLight::default, |l| FogLight {
        pitch: l.real("pitch angle"),
        yaw: l.real("yaw angle"),
        angular_radius: l.real("angular radius"),
        tint: l.rgb("tint color"),
        intensity: l.real("tint color intensity"),
        angular_falloff_steepness: l.real("angular falloff steepness"),
        distance_falloff_steepness: l.real("distance falloff steepness"),
        nearby_cutoff_percentage: l.real("nearby cutoff percentage"),
        direction: [0.0; 3],
    });
    let wind = root.read_vec3("Wind direction");
    AtmosphereFogDefinition {
        flags,
        version: root.int("Version") as i8,
        distance_bias: root.real("distance bias"),
        min_fog_threshold: root.real("min fog threshold"),
        sky: read_solo(&root, "sky fog"),
        ground: read_solo(&root, "ground fog"),
        fog_light,
        patchy: PatchyFog {
            sheet_density: root.real("Sheet density"),
            color_tint: root.rgb("Color tint"),
            color_tint_inner: root.rgb("Color tint inner"),
            intensity: root.real("Intensity"),
            full_intensity_height: root.real("Full intensity height"),
            half_intensity_height: root.real("Half intensity height"),
            wind_direction: [wind.i, wind.j, wind.k],
            reference_plane_height: root.real("Reference plane height"),
        },
        weather_effect: tag_reference(&root, "Weather effect"),
    }
}

fn saturate(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

/// How bright a color is to the cut-off (S `0x14050B6B0`).
fn luminance(c: [f32; 3]) -> f32 {
    0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
}

/// The automatic `min fog threshold` from the brightest color `b`:
/// `clamp(0.0125 · clamp(b, 1e-4, 100)^−0.45, 0.008, 0.038)`.
pub fn auto_min_fog_threshold(b: f32) -> f32 {
    (0.0125 * b.clamp(1e-4, 100.0).powf(-0.45)).clamp(0.008, 0.038)
}

/// `s_atmosphere_definition::postprocess` (X `0x8279ffc0`, M `0x1407FEB40`, S
/// `0x140B3B060`), in place and once for each read of the tag:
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
/// 5. both patchy tints are multiplied by patchy intensity, which is then set
///    to 1. The accumulator weights these products (S `0x140BDBD10` →
///    `0x140B3B670`);
/// 6. a sky layer with thickness over a ground layer without: the two blocks
///    are swapped and the flags become ground only;
/// 7. unless `Dont Auto Calc Threshold`: the threshold from the highest
///    luminance of the sky color, ground color and tint after steps 3 and 4
///    ([`auto_min_fog_threshold`]).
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
    let k = d.patchy.intensity;
    d.patchy.color_tint = d.patchy.color_tint.map(|c| c * k);
    d.patchy.color_tint_inner = d.patchy.color_tint_inner.map(|c| c * k);
    d.patchy.intensity = 1.0;
    if d.sky.thickness > 0.0 && d.ground.thickness <= 0.0 {
        std::mem::swap(&mut d.sky, &mut d.ground);
        d.flags.sky_fog = false;
        d.flags.ground_fog = true;
    }
    if !d.flags.dont_auto_calc_threshold {
        let b = luminance(d.sky.color).max(luminance(d.ground.color)).max(luminance(d.fog_light.tint));
        d.min_fog_threshold = auto_min_fog_threshold(b);
    }
}

// ---------------------------------------------------------------- dumplings

/// One `atmosphere dumplings` or `weather dumplings` element
/// (`scenario_dumpling_struct` and its palette index): a prism over an inner
/// and an outer polygon in xy.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Dumpling {
    pub inner: Vec<RealPoint3d>,
    pub outer: Vec<RealPoint3d>,
    pub height: f32,
    pub sink: f32,
    /// What a weather volume gives inside and at its outer edge
    /// ([`Self::weather_weight`]); an atmosphere volume has no use for them.
    pub inner_value: f32,
    pub outer_value: f32,
    /// Filled by [`dumpling_postprocess`].
    pub center: RealPoint3d,
    pub trivial_cull_radius_squared: f32,
    /// The palette row it names; `None` when negative.
    pub entry: Option<u16>,
}

/// An element read by field name; `index` is its palette index field.
fn dumpling_read(e: &TagStruct<'_>, index: &str) -> Dumpling {
    let entry = e.index(index).and_then(|v| u16::try_from(v).ok());
    let Some(d) = e.field("dumpling").and_then(|f| f.as_struct()) else {
        return Dumpling { entry, ..Dumpling::default() };
    };
    let points = |name: &str| -> Vec<RealPoint3d> { d.elements(name).iter().map(|p| p.read_point3d("position")).collect() };
    Dumpling {
        inner: points("inner points"),
        outer: points("outer points"),
        height: d.real("height"),
        sink: d.real("sink"),
        inner_value: d.real("inner value"),
        outer_value: d.real("outer value"),
        entry,
        ..Dumpling::default()
    }
}

/// The volume's load step (Reach S `0x14044AE70`, Halo 4 `0x14051C690`, Halo 2
/// Anniversary `0x14051A820`): the center is the mean of the outer points, the
/// squared cull radius the larger of `height` and `sink` squared plus the
/// largest squared distance in xy from the center to an outer point. What the
/// tag stores in the two fields is stale (Halo 4's 184 volumes hold zeros).
pub fn dumpling_postprocess(d: &mut Dumpling) {
    let count = d.outer.len().max(1) as f32;
    let sum = d.outer.iter().fold([0.0f32; 3], |s, p| [s[0] + p.x, s[1] + p.y, s[2] + p.z]);
    d.center = RealPoint3d { x: sum[0] / count, y: sum[1] / count, z: sum[2] / count };
    let flat = d.outer.iter().map(|p| (p.x - d.center.x).powi(2) + (p.y - d.center.y).powi(2)).fold(0.0f32, f32::max);
    d.trivial_cull_radius_squared = d.height.max(d.sink).powi(2) + flat;
}

/// The finished volumes of `block` in every layer of the scenario that holds
/// such blocks. `rows`: the palette block of each layer that is appended to the
/// layers' before it (Halo 4 and Halo 2 Anniversary, whose merge renumbers
/// every index, `0x1408E3E80`); the volumes' indices move with it.
pub(super) fn dumplings_load(tags: &Tags, level: &Level, block: &str, index: &str, rows: Option<&str>) -> Vec<Dumpling> {
    let mut out = Vec::new();
    let mut before = 0usize;
    for layer in level.scenario.layers.iter().filter(|layer| layer.categories.contains(&Category::Dumplings)) {
        let Some(tag) = tags.noted(tags.tag(&layer.key)) else { continue };
        let root = tag.root();
        for e in root.elements(block) {
            let mut d = dumpling_read(&e, index);
            // Past any palette when it does not fit, never row 0.
            d.entry = d.entry.map(|own| u16::try_from(usize::from(own) + before).unwrap_or(u16::MAX));
            dumpling_postprocess(&mut d);
            out.push(d);
        }
        before += rows.map_or(0, |rows| root.elements(rows).len());
    }
    out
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

impl Dumpling {
    /// `scenario_dumpling_test_point` (X `0x82F9B1C8`, M `0x140355B40`, Halo 4
    /// S `0x14051CDF0`): how far inside the volume `p` is, 0 to 1.
    ///
    /// - farther than the cull radius from the center: 0;
    /// - above the highest point + `height`, or below the lowest − `sink`: 0
    ///   (over the points of both polygons `[inferred]`);
    /// - outside the outer polygon: 0; inside the inner one: 1;
    /// - between: `d_outer / (d_inner + d_outer)`, each the distance to the
    ///   nearest point of that polygon's edges; 0 without an inner polygon,
    ///   where the search for that point fails.
    pub fn contains(&self, p: [f32; 3]) -> f32 {
        let [x, y, z] = p;
        let (dx, dy, dz) = (x - self.center.x, y - self.center.y, z - self.center.z);
        if self.outer.is_empty() || dx * dx + dy * dy + dz * dz > self.trivial_cull_radius_squared {
            return 0.0;
        }
        let heights = self.inner.iter().chain(&self.outer).map(|q| q.z);
        let (lo, hi) = heights.fold((f32::MAX, f32::MIN), |(lo, hi), z| (lo.min(z), hi.max(z)));
        if z > hi + self.height || z < lo - self.sink || !inside_xy(&self.outer, x, y) || self.inner.is_empty() {
            return 0.0;
        }
        if inside_xy(&self.inner, x, y) {
            return 1.0;
        }
        let (d_inner, d_outer) = (distance_xy(&self.inner, x, y), distance_xy(&self.outer, x, y));
        let sum = d_inner + d_outer;
        if sum > 0.0 { d_outer / sum } else { 1.0 }
    }

    /// `scenario_dumpling_get_weight` (X `0x82F9B7C0`): a weather volume's
    /// weight where [`Self::contains`] gives `inside`.
    pub fn weather_weight(&self, inside: f32) -> f32 {
        (self.inner_value - self.outer_value) * inside + self.outer_value
    }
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

/// The accumulate and normalize steps (M `0x14089BAE0`, `0x14089BFE0`) over
/// `(postprocessed setting, weight)`: sums `w`, `w ·
/// distance bias`, `w · min fog threshold` and per block `w · strength`
/// (sky and ground thickness, fog-light intensity, patchy sheet density);
/// each block's other fields weighted by `w · strength` (the fog light's by
/// `w` when its intensity is above 0), so colors average by strength while
/// the strengths average by blend weight. `total = max(Σw, 1e-4)`.
///
/// The per-field weights passed to the block accumulators are xmm arguments
/// MCC's decompile drops; the 360 reading stands, and weighting heights and
/// distances like the colors is `[inferred]`.
pub fn atmosphere_accumulate(settings: &[(&AtmosphereFogDefinition, f32)]) -> AtmosphereParameters {
    accumulate_rows(settings.iter().map(|&(setting, weight)| (Some(setting), weight)))
}

fn accumulate_rows<'a>(settings: impl Iterator<Item = (Option<&'a AtmosphereFogDefinition>, f32)>) -> AtmosphereParameters {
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
    for (definition, w) in settings {
        sum_w += w;
        let Some(d) = definition.filter(|_| w > 0.0) else { continue };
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
        intensity: 1.0,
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
/// `0x1407FF2D0`):
///
/// | Vector | Contents |
/// | --- | --- |
/// | 0 | sky color, sky actual thickness |
/// | 1 | sky fog height, base height, max fog distance, distance bias |
/// | 2 | ground color, ground actual thickness |
/// | 3 | ground fog height, base height, max fog distance, threshold complement |
/// | 4 | fog-light direction normalized, `radius_scale = 1/(1.001 − c)`, `c = (\|dir\| − 1)/−0.9` |
/// | 5 | fog-light color, `radius_offset = −c · radius_scale` |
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

/// `calculate_screen_fog_LUT_constants` (X `0x827767e8`, M `0x14089BC90`): the
/// four LUT vectors for a camera at height `camera_z`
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

/// A Reach level's atmosphere: its settings, and the volumes that choose among
/// them.
#[derive(Debug, Clone, Default)]
pub struct ReachAtmosphere {
    /// `atmosphere globals` (`atgf`): patchy-fog texture and underwater
    /// settings. Fog runs only when it is set.
    pub globals: Option<TagReference>,
    pub palette: Vec<ReachAtmospherePaletteEntry>,
    /// Each `atmosphere_fog` tag read once and finished.
    pub settings: Vec<(TagReference, AtmosphereFogDefinition)>,
    pub dumplings: Vec<Dumpling>,
    /// The rain's volumes; their rows are the `weather palette`'s.
    pub weather_dumplings: Vec<Dumpling>,
}

impl ReachAtmosphere {
    /// The fog of a view with these `weights` of palette rows. `None` where the
    /// game fogs nothing: no `atmosphere globals` or an empty palette (M
    /// `0x140803F60`). A row without a readable tag, or past the palette, gives
    /// no fog, but its weight counts: it thins the rest (S `0x140BDBD10`).
    pub fn blend(&self, weights: &[(u16, f32)]) -> Option<AtmosphereParameters> {
        if self.globals.is_none() || self.palette.is_empty() {
            return None;
        }
        Some(accumulate_rows(weights.iter().map(|&(row, weight)| {
            let setting = self.palette.get(usize::from(row)).and_then(|entry| self.settings.get(entry.setting?));
            (setting.map(|(_, definition)| definition), weight)
        })))
    }
}

/// The level's atmosphere: the scenario's `atmosphere globals` and `atmosphere`
/// palette, each palette tag read once and finished, and the volumes for fog
/// and rain from the layer that holds them (the `scenario_dumplings_resource`
/// when the scenario names one).
pub fn reach_atmosphere_load(tags: &Tags, level: &Level) -> ReachAtmosphere {
    let mut out = ReachAtmosphere {
        globals: level.scenario.settings.atmosphere_globals.clone(),
        dumplings: dumplings_load(tags, level, "atmosphere dumplings", "atmosphere", None),
        weather_dumplings: dumplings_load(tags, level, "weather dumplings", "weather", None),
        ..ReachAtmosphere::default()
    };
    let mut seen: HashMap<String, Option<usize>> = HashMap::new();
    for row in &level.scenario.cluster_palettes.atmosphere {
        let setting = row.tag.as_ref().and_then(|reference| {
            *seen.entry(reference.path.to_ascii_lowercase()).or_insert_with(|| {
                let definition = tags.noted(tags.runtime::<AtmosphereFogDefinition>(reference, &()))?;
                out.settings.push((reference.clone(), (*definition).clone()));
                Some(out.settings.len() - 1)
            })
        });
        out.palette.push(ReachAtmospherePaletteEntry { name: row.name.clone(), tag: row.tag.clone(), setting });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sky_atm::patchy_fog::PatchyFogWeighted;

    fn pt(x: f32, y: f32, z: f32) -> RealPoint3d {
        RealPoint3d { x, y, z }
    }

    fn square(h: f32) -> Vec<RealPoint3d> {
        vec![pt(-h, -h, 0.0), pt(h, -h, 0.0), pt(h, h, 0.0), pt(-h, h, 0.0)]
    }

    fn dumpling(entry: u16) -> Dumpling {
        let mut d = Dumpling { inner: square(1.0), outer: square(3.0), height: 10.0, sink: 1.0, entry: Some(entry), ..Dumpling::default() };
        dumpling_postprocess(&mut d);
        d
    }

    #[test]
    fn threshold_formula_and_clamps() {
        // 0.0125 · 1^−0.45 = 0.0125, inside the clamps.
        assert!((auto_min_fog_threshold(1.0) - 0.0125).abs() < 1e-6);
        // Dark → the upper clamp; bright → the lower.
        assert_eq!(auto_min_fog_threshold(0.0), 0.038);
        assert_eq!(auto_min_fog_threshold(1000.0), 0.008);
        // The step takes the luminance after × intensity, not the largest
        // channel.
        let mut d = AtmosphereFogDefinition { flags: AtmosphereFlags { sky_fog: true, ground_fog: true, ..Default::default() }, ..Default::default() };
        d.sky = SoloFog { thickness: 1.0, color: [0.5, 0.2, 0.1], color_intensity: 2.0, ..SoloFog::default() };
        // Sapien moves sky fog to the ground block if ground thickness is zero.
        d.ground.thickness = 1.0;
        d.version = 2;
        atmosphere_fog_postprocess(&mut d);
        assert_eq!(d.sky.color, [1.0, 0.4, 0.2]);
        assert!((d.min_fog_threshold - auto_min_fog_threshold(0.299 + 0.587 * 0.4 + 0.114 * 0.2)).abs() < 1e-6);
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

    /// The two fields the test starts with come from the outer points, whatever
    /// the tag stored.
    #[test]
    fn the_load_step_fills_center_and_cull_radius() {
        let mut d = Dumpling {
            outer: vec![pt(10.0, 0.0, 2.0), pt(14.0, 0.0, 2.0), pt(14.0, 6.0, 4.0), pt(10.0, 6.0, 4.0)],
            height: 2.0,
            sink: 5.0,
            ..Dumpling::default()
        };
        dumpling_postprocess(&mut d);
        assert_eq!((d.center.x, d.center.y, d.center.z), (12.0, 3.0, 3.0));
        assert_eq!(d.trivial_cull_radius_squared, 25.0 + 13.0);
    }

    #[test]
    fn dumpling_weights() {
        let d = dumpling(1);
        assert_eq!(d.contains([0.0, 0.0, 1.0]), 1.0);
        // Halfway between inner (|x| = 1) and outer (|x| = 3): d_in = d_out = 1.
        assert!((d.contains([2.0, 0.0, 1.0]) - 0.5).abs() < 1e-6);
        // Nearer the inner edge weighs more.
        assert!((d.contains([1.5, 0.0, 1.0]) - 0.75).abs() < 1e-6);
        assert_eq!(d.contains([4.0, 0.0, 1.0]), 0.0);
        // Above the top + height, below the bottom − sink, beyond the cull.
        assert_eq!(d.contains([0.0, 0.0, 10.5]), 0.0);
        assert_eq!(d.contains([0.0, 0.0, -1.5]), 0.0);
        let far = Dumpling { trivial_cull_radius_squared: 0.5, ..dumpling(1) };
        assert_eq!(far.contains([0.0, 0.0, 1.0]), 0.0);
        let hollow = Dumpling { inner: Vec::new(), ..dumpling(1) };
        assert_eq!(hollow.contains([0.0, 0.0, 1.0]), 0.0);
        let rain = Dumpling { inner_value: 0.8, outer_value: 0.2, ..dumpling(1) };
        assert!((rain.weather_weight(0.5) - 0.5).abs() < 1e-6);
    }

    /// A row without a tag and a row past the palette thin the fog of the rest.
    #[test]
    fn rows_without_a_tag_count_in_the_total() {
        let row = |setting| ReachAtmospherePaletteEntry { setting, ..Default::default() };
        let atmosphere = ReachAtmosphere {
            globals: Some(TagReference::default()),
            palette: vec![row(Some(0)), row(None)],
            settings: vec![(TagReference::default(), AtmosphereFogDefinition { sky: SoloFog { thickness: 1.0, color: [1.0; 3], ..Default::default() }, ..Default::default() })],
            ..ReachAtmosphere::default()
        };
        let whole = atmosphere.blend(&[(0, 1.0)]).expect("a palette");
        assert_eq!((whole.sky.thickness, whole.sky.color), (1.0, [1.0; 3]));
        for other in [1, 9] {
            let thinned = atmosphere.blend(&[(0, 0.5), (other, 0.5)]).expect("a palette");
            assert_eq!((thinned.sky.thickness, thinned.sky.color), (0.5, [1.0; 3]));
        }
        assert!(ReachAtmosphere { globals: None, ..atmosphere }.blend(&[(0, 1.0)]).is_none());
    }

    #[test]
    fn blend_averages_color_by_strength_and_thickness_by_weight() {
        let a = AtmosphereFogDefinition { sky: SoloFog { thickness: 1.0, color: [1.0, 0.0, 0.0], ..SoloFog::default() }, ..AtmosphereFogDefinition::default() };
        let b = AtmosphereFogDefinition { sky: SoloFog { thickness: 0.0, color: [0.0, 1.0, 0.0], ..SoloFog::default() }, ..AtmosphereFogDefinition::default() };
        let p = atmosphere_accumulate(&[(&a, 0.5), (&b, 0.5)]);
        assert!((p.sky.thickness - 0.5).abs() < 1e-6);
        // b has no strength: the color is a's alone.
        assert_eq!(p.sky.color, [1.0, 0.0, 0.0]);
    }

    #[test]
    fn patchy_tints_are_premultiplied_before_blending_across_a_volume() {
        let tag = TagReference::default();
        let setting = |sheet_density, color_tint, color_tint_inner, intensity| {
            let mut d = AtmosphereFogDefinition {
                version: 2,
                flags: AtmosphereFlags { patchy_fog: true, ..Default::default() },
                patchy: PatchyFog { sheet_density, color_tint, color_tint_inner, intensity, ..Default::default() },
                ..Default::default()
            };
            atmosphere_fog_postprocess(&mut d);
            (tag.clone(), d)
        };
        let atmosphere = ReachAtmosphere {
            globals: Some(tag.clone()),
            palette: (0..2).map(|index| ReachAtmospherePaletteEntry { setting: Some(index), ..Default::default() }).collect(),
            settings: vec![
                setting(2.0, [1.0, 0.5, 0.0], [0.0, 0.5, 1.0], 0.5),
                setting(4.0, [0.0, 0.5, 1.0], [1.0, 0.25, 0.0], 2.0),
            ],
            dumplings: vec![dumpling(1)],
            ..Default::default()
        };
        let fog_at = |x| {
            let inside = atmosphere.dumplings[0].contains([x, 0.0, 0.0]);
            let blend = atmosphere.blend(&[(0, 1.0 - inside), (1, inside)]).expect("a palette");
            PatchyFogWeighted::from(&blend.patchy)
        };

        let outside = fog_at(4.0);
        assert_eq!((outside.density, outside.tint, outside.tint_inner), (2.0, [0.5, 0.25, 0.0], [0.0, 0.25, 0.5]));
        let inside = fog_at(0.0);
        assert_eq!((inside.density, inside.tint, inside.tint_inner), (4.0, [0.0, 1.0, 2.0], [2.0, 0.5, 0.0]));

        // At half volume weight, density weights the premultiplied tints 1:2.
        let mixed = fog_at(2.0);
        assert_eq!(mixed.density, 3.0);
        let expected_tints = [1.0 / 6.0, 0.75, 4.0 / 3.0, 4.0 / 3.0, 5.0 / 12.0, 1.0 / 6.0];
        for (actual, expected) in mixed.tint.into_iter().chain(mixed.tint_inner).zip(expected_tints) {
            assert!((actual - expected).abs() < 1e-6, "{actual} vs {expected}");
        }
    }

    #[test]
    fn legacy_patchy_tints_still_default_to_white() {
        for version in [0, 1] {
            let mut d = AtmosphereFogDefinition {
                version,
                flags: AtmosphereFlags { patchy_fog: true, ..Default::default() },
                patchy: PatchyFog { sheet_density: 2.0, color_tint: [0.0; 3], color_tint_inner: [0.5; 3], intensity: 0.25, ..Default::default() },
                ..Default::default()
            };
            atmosphere_fog_postprocess(&mut d);
            let blend = atmosphere_accumulate(&[(&d, 1.0)]);
            let patchy = PatchyFogWeighted::from(&blend.patchy);
            assert_eq!((patchy.density, patchy.tint, patchy.tint_inner), (2.0, [1.0; 3], [1.0; 3]));
        }
    }

    #[test]
    fn fog_thins_as_the_eye_moves_toward_empty_and_missing_rows() {
        let tag = TagReference::default();
        let authored = AtmosphereFogDefinition {
            distance_bias: 4.0,
            min_fog_threshold: 0.5,
            ground: SoloFog { thickness: 2.0, color: [0.25, 0.5, 1.0], ..SoloFog::default() },
            patchy: PatchyFog { sheet_density: 8.0, ..PatchyFog::default() },
            ..AtmosphereFogDefinition::default()
        };
        let level = ReachAtmosphere {
            globals: Some(tag.clone()),
            palette: vec![
                ReachAtmospherePaletteEntry { name: None, tag: Some(tag.clone()), setting: Some(0) },
                ReachAtmospherePaletteEntry { name: None, tag: None, setting: None },
            ],
            settings: vec![(tag, authored)],
            ..ReachAtmosphere::default()
        };
        for row in [1, 99] {
            for weight in [1.0, 0.75, 0.25, 0.0] {
                let fog = level.blend(&[(0, weight), (row, 1.0 - weight)]).expect("a palette");
                assert_eq!(fog.total_weight, 1.0);
                assert_eq!(fog.distance_bias, 4.0 * weight);
                assert_eq!(fog.threshold_complement, 1.0 - 0.5 * weight);
                assert_eq!(fog.ground.thickness, 2.0 * weight);
                assert_eq!(fog.patchy.sheet_density, 8.0 * weight);
                if weight > 0.0 {
                    assert_eq!(fog.ground.color, [0.25, 0.5, 1.0]);
                }
            }
        }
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
