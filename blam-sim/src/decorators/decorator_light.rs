//! The light baked into a level's decorators: ten short rays from inside
//! each plant's model box, sampled as the level's own light is, their mean
//! written into the packed placement.
//!
//! - Halo 3: the `s_decorator_lightmap_sampler` system, a placement T
//!   `0x140C4AF00`; ODST `0x14092B010` (`atlas_tag_test`).
//! - Reach: `light_placement`, Sapien `0x140B1A8C0` (read from the
//!   disassembly), through the SH9 form of its dual vMF (`0x140B79B20`).
//! - Halo 4: `light_placement`, Sapien `0x140BEAE60`; Halo 2 Anniversary's
//!   `0x140BE9FD0` is the same.
//!
//! The rays, their weights and what they start from are one; what a ray
//! samples, whether a hit serves the later rays too, what stands in for no
//! hit and how the color is stored are each game's own.

// Channels and terms are indexed as the games' loops index them.
#![allow(clippy::needless_range_loop)]

use blam_tags::math::floating_point_tools::{encode_rgbe_halo3, encode_rgbe_odst, encode_rgbk_halo4};
use blam_tags::math::matrix_math::quaternion_basis;
use blam_tags::math::real_math::{basis_apply, cross, dot, perpendicular, unit_or_unchanged, unit_unless_under_1e_4};
use blam_tags::math::{RealPoint3d, RealVector3d};

use crate::decorators::decorator_bake::{Unpacked, unpack_instance};
use crate::decorators::decorator_rules::{DecoratorLightRule, InstanceEncoding};
use crate::decorators::decorator_tag_definitions::{DecoratorSetDefinition, DecoratorShader};
use crate::geometry::geometry_sampling::{LevelSampling, SampleOutcome, level_sampling_load, ravi_order_3, sample, sampled_bsps};
use crate::geometry::geometry_sampling_halo4::{Halo4SampleOutcome, Halo4Sampling, halo4_sample, halo4_sampling_load, sh_evaluate};
use crate::geometry::geometry_sampling_reach::{ReachSampleOutcome, ReachSampling, reach_sample, reach_sampling_load};
use crate::geometry::material_albedo_halo4::halo4_albedo_load;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_lightmap_halo4::{Halo4Vmf, Sh27};
use crate::scenario::scenario_lightmap_reach::{ReachSkyLighting, SKY_ANALYTICAL_LIGHT, VmfTerms};
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::Tags;

/// A place a plant could stand at, to ask what light falls there.
#[derive(Debug, Clone, Copy)]
pub struct DecoratorProbe {
    pub bsp: BspIndex,
    pub position: [f32; 3],
    pub up: [f32; 3],
    /// The middle of the plant's model box, in the level.
    pub center: [f32; 3],
    pub scale: f32,
    /// The set's ray pattern is the hanging one.
    pub hanging: bool,
    /// Rays may start behind a wall: off for a set with `dont sample light
    /// through geometry`.
    pub through_geometry: bool,
}

/// A packed placement and what the bake knows about it. The games light the
/// packed bytes, not the placement they came from.
#[derive(Debug, Clone, Copy)]
pub struct PackedPlant<'a> {
    pub bytes: &'a [u8; 16],
    pub encoding: InstanceEncoding,
    pub bounds_min: [f32; 3],
    pub bounds_size: [f32; 3],
    pub set: &'a DecoratorSetDefinition,
    /// The set's `do not desaturate` (Halo 4).
    pub do_not_desaturate: bool,
    pub bsp: BspIndex,
    pub cluster: u16,
}

/// What the light writes into a packed placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlantLight {
    /// Bytes 12 to 15.
    pub color: [u8; 4],
    /// How much of the sun reaches it: byte 4 in Reach and Halo 4; in Halo 3
    /// and ODST the motion byte, only for a set that is lit by the sun alone.
    pub sun: Option<u8>,
}

/// One game's light bake over a level. It holds what it samples, so it can
/// light a plant again after an edit.
pub trait DecoratorLightSampler: Sync {
    /// The light on a plant's mean surface at `at`, before any color of its
    /// own. `None`: no ray found light.
    fn light(&self, at: &DecoratorProbe) -> Option<[f32; 3]>;

    /// The light of a packed placement. `None`: no ray found light, and the
    /// game removes the plant (Halo 3, ODST).
    fn plant_light(&self, plant: &PackedPlant<'_>) -> Option<PlantLight>;
}

/// The light bake of `rule` over the active BSPs. `None`: none of them has a
/// lightmap, so no plant is lit by rays.
pub fn decorator_light(level: &Level, rule: DecoratorLightRule, tags: &Tags) -> Option<Box<dyn DecoratorLightSampler>> {
    if level.bsps.iter().all(|bsp| bsp.lightmap.is_none()) {
        return None;
    }
    let level = level.clone();
    let mappings = level_sampling_load(sampled_bsps(&level), tags);
    let sampler: Box<dyn DecoratorLightSampler> = match rule {
        DecoratorLightRule::Halo3 | DecoratorLightRule::Odst => {
            Box::new(ProbeLight { level, sampling: mappings, odst: rule == DecoratorLightRule::Odst })
        }
        DecoratorLightRule::Reach => {
            let sampling = reach_sampling_load(sampled_bsps(&level), tags);
            let ambient = SkyAmbient::of(sampling.skies.first());
            Box::new(ReachLight { level, mappings, sampling, ambient })
        }
        DecoratorLightRule::Halo4 => {
            let mut sampling = halo4_sampling_load(sampled_bsps(&level), tags);
            if sampling.albedo.is_none() {
                sampling.albedo = Some(halo4_albedo_load(tags, &level));
            }
            Box::new(Halo4Light { level, mappings, sampling })
        }
    };
    Some(sampler)
}

/// The light of plants no ray is cast for: their BSP has no lightmap.
#[derive(Debug, Clone)]
pub(crate) enum UnlitDecorators {
    Halo3,
    Odst,
    Reach(SkyAmbient),
    /// `decorator sunlight minimum` by scenario BSP.
    Halo4(Vec<f32>),
}

impl UnlitDecorators {
    /// For a level [`decorator_light`] gives no sampler for.
    pub(crate) fn load(level: &Level, rule: DecoratorLightRule, tags: &Tags) -> Self {
        match rule {
            DecoratorLightRule::Halo3 => Self::Halo3,
            DecoratorLightRule::Odst => Self::Odst,
            DecoratorLightRule::Reach => {
                Self::Reach(SkyAmbient::of(reach_sampling_load(sampled_bsps(level), tags).skies.first()))
            }
            DecoratorLightRule::Halo4 => Self::Halo4(level.scenario.bsps.iter().map(|bsp| bsp.decorator_sunlight_minimum).collect()),
        }
    }

    pub(crate) fn plant_light(&self, plant: &PackedPlant<'_>) -> PlantLight {
        match self {
            Self::Halo3 => unlit_probe_plant(plant, false),
            Self::Odst => unlit_probe_plant(plant, true),
            Self::Reach(sky) => unlit_reach_plant(plant, sky),
            Self::Halo4(minimum) => unlit_halo4_plant(plant, minimum.get(usize::from(plant.bsp)).copied().unwrap_or(0.0)),
        }
    }
}

fn has_lightmap(level: &Level, bsp: BspIndex) -> bool {
    level.bsp(bsp).is_some_and(|bsp| bsp.lightmap.is_some())
}

fn point(at: [f32; 3]) -> RealPoint3d {
    RealPoint3d { x: at[0], y: at[1], z: at[2] }
}

fn vector(along: [f32; 3]) -> RealVector3d {
    RealVector3d { i: along[0], j: along[1], k: along[2] }
}

fn coordinates(at: RealPoint3d) -> [f32; 3] {
    [at.x, at.y, at.z]
}

// ---------------------------------------------------------------- the rays

/// A ray of a set's `light sampling pattern`: where it starts, as a share of
/// the model box; its direction; its length in radii of the box.
type RayRow = ([f32; 3], [f32; 3], f32);

/// Halo 3 T `0x141348120`, Halo 4 M `0x141DE4EC0`.
const GROUND_RAYS: [RayRow; 10] = [
    ([0.5, 0.5, 0.9], [0.0, 0.0, -1.0], 2.8),
    ([0.5, 0.5, 0.1], [0.0, 0.0, 1.0], 2.0),
    ([0.5, 0.1, 0.5], [0.0, 1.0, 0.0], 2.0),
    ([0.5, 0.9, 0.5], [0.0, -1.0, 0.0], 2.0),
    ([0.1, 0.5, 0.5], [1.0, 0.0, 0.0], 2.0),
    ([0.9, 0.5, 0.5], [-1.0, 0.0, 0.0], 2.0),
    ([0.9, 0.5, 0.9], [0.0, 0.0, -1.0], 2.8),
    ([0.1, 0.5, 0.9], [0.0, 0.0, -1.0], 2.8),
    ([0.5, 0.9, 0.9], [0.0, 0.0, -1.0], 2.8),
    ([0.5, 0.1, 0.9], [0.0, 0.0, -1.0], 2.8),
];

/// Halo 3 T `0x141348240`, Halo 4 M `0x141DE4FE0`.
const HANGING_RAYS: [RayRow; 10] = [
    ([0.1, 0.5, 0.9], [1.0, 0.0, -0.1], 1.5),
    ([0.9, 0.5, 0.9], [-1.0, 0.0, -0.1], 1.5),
    ([0.5, 0.1, 0.9], [0.0, 1.0, -0.1], 1.5),
    ([0.5, 0.9, 0.9], [0.0, -1.0, -0.1], 1.5),
    ([0.1, 0.1, 0.8], [0.7, 0.7, 0.3], 1.5),
    ([0.9, 0.9, 0.8], [-0.7, -0.7, 0.3], 1.5),
    ([0.1, 0.9, 0.8], [0.7, -0.7, 0.3], 1.5),
    ([0.9, 0.1, 0.8], [-0.7, 0.7, 0.1], 1.5),
    ([0.5, 0.5, 0.7], [0.0, 0.0, 1.0], 1.0),
    ([0.5, 0.5, 0.9], [0.0, 0.0, -1.0], 2.0),
];

/// The rays of one plant, in the level.
#[derive(Debug, Clone, Copy, PartialEq)]
struct RayFrame {
    position: [f32; 3],
    /// The middle of its model box, where the `dont sample light through
    /// geometry` test starts.
    center: [f32; 3],
    /// Added to a hit's distance before it divides: `max(0.3 r, 1e-4)`.
    floor: f32,
    /// Start and whole length, in the order of the pattern.
    rays: [([f32; 3], [f32; 3]); 10],
}

impl RayFrame {
    /// A model box from `low`, `size` wide, placed at `position`, turned by
    /// `basis` and scaled: `p + R(low + size * share) * s`. A ray is
    /// `R(direction) * r * length * s` with `r` half the box's diagonal.
    fn new(position: [f32; 3], basis: &[[f32; 3]; 3], scale: f32, low: [f32; 3], size: [f32; 3], hanging: bool) -> Self {
        let place = |share: [f32; 3]| -> [f32; 3] {
            let turned = basis_apply(basis, std::array::from_fn(|axis| size[axis] * share[axis] + low[axis]));
            std::array::from_fn(|axis| turned[axis] * scale + position[axis])
        };
        let radius = dot(size, size).sqrt() * 0.5;
        let pattern = if hanging { &HANGING_RAYS } else { &GROUND_RAYS };
        let rays = std::array::from_fn(|ray| {
            let (start, direction, length) = pattern[ray];
            let reach = radius * length * scale;
            (place(start), basis_apply(basis, direction).map(|along| along * reach))
        });
        Self { position, center: place([0.5; 3]), floor: (radius * 0.3).max(1e-4), rays }
    }

    /// The rays of a placement read back from its bytes. The quaternion's
    /// squared length is the scale; it turns points only after it is
    /// normalized (Halo 4 Sapien `0x140BEB188`, `0x140BEB199`), which
    /// `quaternion_basis` does.
    fn of_plant(plant: &Unpacked, bounds: [[f32; 3]; 2], hanging: bool) -> Self {
        let [low, high] = bounds;
        let size = std::array::from_fn(|axis| high[axis] - low[axis]);
        Self::new(plant.position, &quaternion_basis(plant.rotation), plant.scale, low, size, hanging)
    }

    /// The rays of a plant whose box is a cube about the probe's center that
    /// ends at its position.
    fn of_probe(at: &DecoratorProbe) -> Self {
        let up = unit_or_unchanged(at.up);
        let forward = unit_or_unchanged(perpendicular(up));
        let away: [f32; 3] = std::array::from_fn(|axis| at.center[axis] - at.position[axis]);
        let half = dot(away, away).sqrt() / at.scale.max(1e-4);
        let frame = Self::new(at.center, &[forward, cross(up, forward), up], at.scale, [-half; 3], [2.0 * half; 3], at.hanging);
        Self { position: at.position, ..frame }
    }
}

/// What a ray found on the level's surface.
#[derive(Debug, Clone, Copy)]
struct RayHit {
    point: [f32; 3],
    normal: [f32; 3],
    albedo: [f32; 3],
    /// The light there, nine terms a channel.
    sh: [[f32; 9]; 3],
    sun: f32,
}

/// The hits of a plant's rays summed, each weighted by one over its distance
/// from the plant plus the frame's floor.
#[derive(Debug, Clone, Copy, Default)]
struct Gathered {
    sh: [[f32; 9]; 3],
    albedo: [f32; 3],
    normal: [f32; 3],
    sun: f32,
    weight: f32,
}

/// Casts a plant's rays. `through_geometry` off: a hit between the box's
/// center and a ray's start is taken in place of the ray's own. `keeps_hit`:
/// Reach and Halo 4 set the outcome to a miss once, before the loop, so
/// without that test the first hit serves every later ray; Halo 3 and ODST
/// cast each.
fn gather(frame: &RayFrame, through_geometry: bool, keeps_hit: bool, mut cast: impl FnMut([f32; 3], [f32; 3]) -> Option<RayHit>) -> Gathered {
    let mut sum = Gathered::default();
    let mut last: Option<RayHit> = None;
    for (start, step) in &frame.rays {
        if !through_geometry {
            last = cast(frame.center, std::array::from_fn(|axis| start[axis] - frame.center[axis]));
        } else if !keeps_hit {
            last = None;
        }
        if last.is_none() {
            last = cast(*start, *step);
        }
        let Some(hit) = &last else { continue };
        // A hit whose constant term is 0 or less in all channels adds
        // nothing.
        if !hit.sh.iter().any(|channel| channel[0] > 0.0) {
            continue;
        }
        let away: [f32; 3] = std::array::from_fn(|axis| frame.position[axis] - hit.point[axis]);
        let weight = 1.0 / (dot(away, away).sqrt() + frame.floor);
        for channel in 0..3 {
            for (total, term) in sum.sh[channel].iter_mut().zip(&hit.sh[channel]) {
                *total += term * weight;
            }
            sum.albedo[channel] += hit.albedo[channel] * weight;
            sum.normal[channel] += hit.normal[channel] * weight;
        }
        sum.sun += hit.sun * weight;
        sum.weight += weight;
    }
    sum
}

// ---------------------------------------------------------------- Halo 3, ODST

/// Halo 3's and ODST's light: the lightprobe of each hit.
struct ProbeLight {
    level: Level,
    sampling: LevelSampling,
    odst: bool,
}

impl ProbeLight {
    fn gather(&self, frame: &RayFrame, through_geometry: bool) -> Option<Gathered> {
        let sum = gather(frame, through_geometry, false, |from, along| {
            let (outcome, hit) = sample(&self.level, &self.sampling, point(from), vector(along), true, true);
            (outcome == SampleOutcome::Success).then(|| RayHit {
                point: coordinates(hit.point),
                normal: hit.normal,
                albedo: hit.diffuse,
                sh: hit.light.sh.0,
                sun: 0.0,
            })
        });
        (sum.weight > 0.0).then_some(sum)
    }

    /// The mean light along the mean normal.
    fn falling(&self, sum: &Gathered) -> [f32; 3] {
        let normal = if self.odst { unit_unless_under_1e_4(sum.normal) } else { unit_or_unchanged(sum.normal) };
        std::array::from_fn(|channel| (ravi_order_3(normal, &sum.sh[channel]) / sum.weight).max(0.0))
    }

    /// The sun of the sky a cluster sees: direction and color. White and
    /// straight down where it sees none.
    fn sun(&self, bsp: BspIndex, cluster: u16) -> ([f32; 3], [f32; 3]) {
        self.level
            .bsp(bsp)
            .and_then(|bsp| bsp.structure.clusters.get(usize::from(cluster))?.sky)
            .and_then(|sky| self.sampling.skies.get(usize::try_from(sky).ok()?))
            .map_or(([0.0, 0.0, -1.0], [1.0; 3]), |sky| sky.sun_or_default())
    }
}

impl DecoratorLightSampler for ProbeLight {
    fn light(&self, at: &DecoratorProbe) -> Option<[f32; 3]> {
        self.gather(&RayFrame::of_probe(at), at.through_geometry).map(|sum| self.falling(&sum))
    }

    fn plant_light(&self, plant: &PackedPlant<'_>) -> Option<PlantLight> {
        if !has_lightmap(&self.level, plant.bsp) {
            return Some(unlit_probe_plant(plant, self.odst));
        }
        let read = unpack_instance(plant.encoding, plant.bytes, plant.bounds_min, plant.bounds_size);
        let sum = self.gather(&RayFrame::of_plant(&read, plant.set.bounds, plant.set.hanging), !plant.set.no_light_through_geometry)?;
        // A set lit by the sun alone: how much of the sun's color the hits
        // hold goes into the motion byte, and the baked light keeps the rest.
        let mut kept = 1.0;
        let mut sun = None;
        if plant.set.shader == DecoratorShader::StillSunLight {
            let (direction, color) = self.sun(plant.bsp, plant.cluster);
            let share = (0..3)
                .map(|channel| (ravi_order_3(direction, &sum.sh[channel]) / sum.weight).max(0.0) / color[channel].max(1e-4))
                .fold(f32::INFINITY, f32::min);
            let share = (5.0 * share).clamp(0.0, 1.0);
            kept = 1.0 - 0.75 * share;
            sun = Some((255.0 * share) as u8);
        }
        let light = self.falling(&sum);
        let ground = read.ground_tint;
        let color = std::array::from_fn(|channel| {
            ((sum.albedo[channel] / sum.weight) * ground + read.tint[channel] * (1.0 - ground)) * (light[channel] * kept)
        });
        Some(PlantLight { color: encode_probe_color(color, self.odst), sun })
    }
}

fn encode_probe_color(color: [f32; 3], odst: bool) -> [u8; 4] {
    if odst { encode_rgbe_odst(color) } else { encode_rgbe_halo3(color) }
}

/// The tint alone, without a ground part; no sun for a set lit by the sun
/// alone (T `0x140C4AF00` with lighting off, Halo 3 Sapien `0x1407F1290`,
/// ODST `0x14092B010`).
fn unlit_probe_plant(plant: &PackedPlant<'_>, odst: bool) -> PlantLight {
    let read = unpack_instance(plant.encoding, plant.bytes, plant.bounds_min, plant.bounds_size);
    PlantLight { color: encode_probe_color(read.tint, odst), sun: (plant.set.shader == DecoratorShader::StillSunLight).then_some(0) }
}

// ---------------------------------------------------------------- Reach

/// The game's float-to-int store of a byte (`cvttss2si`, low byte kept): no
/// clamp; out of the int range (and NaN) the conversion's 0x80000000, so 0.
fn truncated_byte(x: f32) -> u8 {
    if x.is_nan() || !(-2_147_483_648.0..2_147_483_648.0).contains(&x) { 0 } else { x as i32 as u8 }
}

/// `maxss a, b`: `a` when it is greater, else `b` (so a NaN `a` gives `b`).
fn maxss(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// The largest of three as the light's code takes it: `max(g, b)`, then `r`
/// when greater.
fn max3(c: [f32; 3]) -> f32 {
    let m = maxss(c[1], c[2]);
    if c[0] > m { c[0] } else { m }
}

/// The exponent `frexp` gives a positive normal double (`x = m·2^e`, `m` in
/// `[0.5, 1)`).
fn frexp_exponent(x: f64) -> i32 {
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7FF) as i32;
    if e == 0 {
        // Subnormal: scale into the normal range first.
        return frexp_exponent(x * 2f64.powi(54)) - 54;
    }
    e - 1022
}

/// The quarter-stop encoding of a lit color against its tinted color
/// (Reach Sapien `0x140B1A8C0` tail, from the disassembly): `ratio =
/// max(final) / max(max(tinted), 0.01)`; at or below 1e-32 all four bytes
/// are 0. Otherwise `e` = `frexp(ratio)`'s exponent, `v = 2^e·2^−¼` and `k =
/// 4e`, then while `v > ratio`, `v ·= 2^−¼` and `k −= 1` (so `k =
/// floor(4·log2 ratio) + 1`); rgb = `trunc(clamp(final·255 / 2^(k/4), 0,
/// 255))`, a = `trunc(clamp(k + 127, 0, 255))`. The shader reads `rgb/255 ·
/// 2^(a/4 − 31.75)`.
fn encode_decorator_light(color: [f32; 3], tinted: [f32; 3]) -> [u8; 4] {
    let ratio = max3(color) / maxss(max3(tinted), 0.01);
    if f64::from(ratio).partial_cmp(&1e-32) != Some(std::cmp::Ordering::Greater) {
        return [0; 4];
    }
    let e = frexp_exponent(f64::from(ratio));
    let mut v = if e == 2 { 4.0 } else { 2f32.powf(e as f32) };
    let step = 0.5f32.powf(0.25);
    let mut k = 4 * e;
    v *= step;
    while v > ratio {
        v *= step;
        k -= 1;
    }
    let scale = 255.0 / 2f32.powf(k as f32 * 0.25);
    let ch = |x: f32| {
        let y = (x * scale).max(0.0);
        (if 255.0 > y { y } else { 255.0 }) as i32 as u8
    };
    let a = ((k + 127) as f32).max(0.0);
    [ch(color[0]), ch(color[1]), ch(color[2]), (if 255.0 > a { a } else { 255.0 }) as i32 as u8]
}

/// A vMF lobe's bandwidth as its sharpness (Sapien `0x140B7A0F0`):
/// `pow(56.976875 − 56·clamp(b, 0, 1), −0.93375814)·55.384312 − 0.81427675`.
fn vmf_sharpness(bandwidth: f32) -> f32 {
    let b = if bandwidth.max(0.0) >= 1.0 {
        1.0
    } else if bandwidth > 0.0 {
        bandwidth
    } else {
        0.0
    };
    (56.976_875 - b * 56.0).powf(-0.933_758_14) * 55.384_31 - 0.814_276_75
}

/// The three zonal-harmonic normalizations (Sapien `0x14002D770`,
/// `0x14002D7C0`): `0.5/√π·√(4π)`, `√(3/π)·√(4π/3)·0.5`, `√(5/π)·√(4π/5)·0.5`
/// (each 1 up to rounding), computed as the game does in floats.
fn vmf_czh() -> [f32; 3] {
    let s = [12.566_371f32.sqrt(), 4.188_790_3f32.sqrt(), 2.513_274_2f32.sqrt()];
    [(0.5 / std::f32::consts::PI.sqrt()) * s[0], (0.954_929_65f32.sqrt() * s[1]) * 0.5, (1.591_549_4f32.sqrt() * s[2]) * 0.5]
}

/// A vMF lobe of sharpness `k` as order-3 zonal harmonics (Sapien
/// `0x140B7A170`): `[C0, (coth(k)·k − 1)·C1/k, ((k² + 3) − 3k·coth(k))·C2/k²]`,
/// the last two zero when `e^{2k} − 1` is within 1e-15 of 0, `coth` 1 when
/// it overflows; bands 1 and 2 are then capped at band 0.
fn vmf_zonal(k: f32) -> [f32; 3] {
    let c = vmf_czh();
    let e = (k + k).exp();
    let x = e - 1.0;
    let coth = if x.is_finite() {
        if f64::from(x).abs() <= 1e-15 { f32::MAX } else { (e + 1.0) / x }
    } else {
        1.0
    };
    let (c1, c2) = if coth == f32::MAX {
        (0.0, 0.0)
    } else {
        let v12 = (k * 3.0) * coth;
        ((((coth * k) - 1.0) * c[1]) / k, ((((k * k) + 3.0) - v12) * c[2]) / (k * k))
    };
    [c[0], if c1 <= c[0] { c1 } else { c[0] }, if c2 <= c[0] { c2 } else { c[0] }]
}

/// The order-3 basis at a direction (Sapien `0x1408BEE50`).
fn sh9_basis(d: [f32; 3]) -> [f32; 9] {
    let (x, y, z) = (d[0], d[1], d[2]);
    let v8 = 1.0 / std::f32::consts::PI.sqrt();
    let v9 = 3f32.sqrt() * v8;
    let v10 = 15f32.sqrt();
    [
        v8 * 0.5,
        (v9 * y) * -0.5,
        (v9 * z) * 0.5,
        (v9 * x) * -0.5,
        ((y * x) * (v10 * v8)) * 0.5,
        (((v10 * v8) * y) * z) * -0.5,
        ((5f32.sqrt() * (((z * z) * 3.0) - 1.0)) * v8) * 0.25,
        ((z * x) * (v10 * v8)) * -0.5,
        ((((x * x) - (y * y)) * v10) * v8) * 0.25,
    ]
}

/// A sample's dual vMF as nine SH terms a channel (Sapien `0x140B79B20`, from
/// the disassembly; the decorator light passes the third, analytical lobe
/// off): lobe 0 (direction `t[0]`, color `t[1]`, bandwidth `t[1][3]`) and
/// lobe 1 (isotropic: only the constant basis term; color `t[3]`,
/// bandwidth `t[3][3]`), each band scaled by its lobe's zonal harmonics.
fn dual_vmf_to_sh9(t: &VmfTerms) -> [[f32; 9]; 3] {
    let z0 = vmf_zonal(vmf_sharpness(t[1][3]));
    let z1 = vmf_zonal(vmf_sharpness(t[3][3]));
    let y0 = sh9_basis([t[0][0], t[0][1], t[0][2]]);
    let mut out = [[0.0f32; 9]; 3];
    for idx in 0..9 {
        let band = if idx == 0 { 0 } else if idx < 4 { 1 } else { 2 };
        let a = z0[band] * y0[idx];
        let b = z1[band] * if idx == 0 { y0[0] } else { 0.0 };
        for c in 0..3 {
            out[c][idx] = a * t[1][c] + b * t[3][c];
        }
    }
    out
}

/// Nine SH terms evaluated with the clamped-cosine convolution (Sapien
/// `0x1408BE4C0`).
fn sh9_evaluate(n: [f32; 3], sh: &[f32; 9]) -> f32 {
    let (x, y, z) = (n[0], n[1], n[2]);
    let quadratic = ((y * x) * sh[4] - (z * y) * sh[5]) - (z * x) * sh[7];
    let linear = (z * sh[2]) - ((y * sh[1]) + (x * sh[3]));
    ((quadratic * 0.273_136_9 + (linear * 0.325_735_23 + sh[0] * 0.282_095)) + ((((z * 3.0) * z) - 1.0) * sh[6]) * 0.078_847_97)
        + (((x * x) - (y * y)) * sh[8]) * 0.136_568_46
}

/// The game's built-in sky when the scenario has none (Sapien
/// `0x140B7BD50`, `xmmword_1421BC69C`..`6EC`): its default dual vMF, then the
/// sun's direction and intensity.
const MISSING_SKY: [f32; 22] = [
    -0.045_971_25,
    -0.256_160_5,
    0.965_541_5,
    1.0,
    1.754_306,
    1.543_852,
    2.033_247,
    0.294_311_2,
    -0.174_406_5,
    -0.984_354_4,
    0.025_110_66,
    1.0,
    0.289_907,
    0.122_186_8,
    0.0,
    0.996_935_4,
    -0.122_787_8,
    -0.696_364_3,
    // 0x3F3504F4: one ulp above `FRAC_1_SQRT_2`, as the binary holds it.
    f32::from_bits(0x3F35_04F4),
    4.659_558,
    3.947_189,
    3.600_812,
];

/// The light of a plant no ray lights (Sapien `0x140B7A350` over the sky's
/// 22 reals, its default dual vMF then its sun): `((a7·a[4..6] + a[12..14]) +
/// a11²·a[19..21]) / π`, and the sun's share `a[11]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SkyAmbient {
    light: [f32; 3],
    sun: f32,
}

impl SkyAmbient {
    /// Of the scenario's first sky, whose object's render model the game asks
    /// first too (`0x140B7C060`, then `0x140B7BD50`).
    fn of(sky: Option<&ReachSkyLighting>) -> Self {
        let a = match sky.and_then(|sky| sky.dual_vmf.map(|terms| (terms, sky.sun))) {
            None => MISSING_SKY,
            Some((terms, sun)) => {
                let mut a = [0.0f32; 22];
                for (value, term) in a.iter_mut().zip(terms.iter().flatten()) {
                    *value = *term;
                }
                if let Some((direction, intensity)) = sun {
                    a[16..19].copy_from_slice(&direction);
                    a[19..22].copy_from_slice(&intensity);
                }
                a
            }
        };
        let share = a[11] * a[11];
        Self {
            light: std::array::from_fn(|channel| (((a[7] * a[4 + channel]) + a[12 + channel]) + (share * a[19 + channel])) * 0.318_309_87),
            sun: a[11],
        }
    }
}

/// `tint·(1 − g) + 0.3·g` under the sky's light.
fn unlit_reach_plant(plant: &PackedPlant<'_>, sky: &SkyAmbient) -> PlantLight {
    let read = unpack_instance(plant.encoding, plant.bytes, plant.bounds_min, plant.bounds_size);
    let ground = read.ground_tint;
    let tinted: [f32; 3] = std::array::from_fn(|channel| read.tint[channel] * (1.0 - ground) + ground * 0.3);
    let color = std::array::from_fn(|channel| tinted[channel] * sky.light[channel]);
    PlantLight { color: encode_decorator_light(color, tinted), sun: Some(truncated_byte(sky.sun * 255.0)) }
}

/// Reach's light: each hit's dual vMF as nine SH terms.
struct ReachLight {
    level: Level,
    mappings: LevelSampling,
    sampling: ReachSampling,
    ambient: SkyAmbient,
}

/// The surface the game's sample buffer holds after a ray (Sapien
/// `0x14052A320`): the hit's; nothing after a miss; on a BSP without a
/// lightmap, which is no success either, white and facing up.
#[derive(Debug, Clone, Copy, Default)]
struct LastSurface {
    normal: [f32; 3],
    albedo: [f32; 3],
}

impl ReachLight {
    fn cast(&self, from: [f32; 3], along: [f32; 3]) -> (Option<RayHit>, LastSurface) {
        match reach_sample(&self.level, &self.mappings, &self.sampling, point(from), vector(along)) {
            (ReachSampleOutcome::Success, Some(hit)) => {
                // A lamp's visibility is not the sun's.
                let sunlit = hit.analytical_light_index & SKY_ANALYTICAL_LIGHT == SKY_ANALYTICAL_LIGHT;
                let found = RayHit {
                    point: coordinates(hit.point),
                    normal: hit.normal,
                    albedo: hit.albedo,
                    sh: dual_vmf_to_sh9(&hit.terms),
                    sun: if sunlit { hit.sun } else { 0.0 },
                };
                (Some(found), LastSurface { normal: hit.normal, albedo: hit.albedo })
            }
            (ReachSampleOutcome::NoLightmapForBsp, _) => (None, LastSurface { normal: [0.0, 0.0, 1.0], albedo: [1.0; 3] }),
            (
                ReachSampleOutcome::Success
                | ReachSampleOutcome::NoHit
                | ReachSampleOutcome::HitButFailure
                | ReachSampleOutcome::NoLightmaps,
                _,
            ) => (None, LastSurface::default()),
        }
    }

    fn gather(&self, frame: &RayFrame, through_geometry: bool) -> (Gathered, LastSurface) {
        let mut last = LastSurface::default();
        let sum = gather(frame, through_geometry, true, |from, along| {
            let (hit, surface) = self.cast(from, along);
            last = surface;
            hit
        });
        (sum, last)
    }

    /// What the game sums when no ray brought light: the default light of a
    /// sky on the last surface, turned up. The sky is the `default sky` of
    /// the BSP that holds the plant's center; here, unlike where a ray meets
    /// a BSP without a lightmap, none counts as the first.
    fn sky_gathered(&self, center: [f32; 3], last: LastSurface) -> Gathered {
        let mut sum = Gathered { weight: 1.0, ..Gathered::default() };
        let sky = self
            .level
            .collision
            .leaf_at(self.level.active, point(center))
            .and_then(|(bsp, _)| self.level.scenario.bsps.get(usize::from(bsp))?.default_sky)
            .map_or(0, usize::from);
        if let Some(terms) = self.sampling.skies.get(sky).and_then(|sky| sky.dual_vmf) {
            let sh = dual_vmf_to_sh9(&terms);
            if sh.iter().any(|channel| channel[0] > 0.0) {
                sum.sh = sh;
                sum.albedo = last.albedo;
                sum.normal = [last.normal[0], last.normal[1], 1.0 + last.normal[2]];
            }
        }
        sum
    }

    fn falling(sum: &Gathered) -> [f32; 3] {
        let normal = unit_unless_under_1e_4(sum.normal);
        std::array::from_fn(|channel| maxss(sh9_evaluate(normal, &sum.sh[channel]) / sum.weight, 0.0))
    }
}

impl DecoratorLightSampler for ReachLight {
    fn light(&self, at: &DecoratorProbe) -> Option<[f32; 3]> {
        let (sum, _) = self.gather(&RayFrame::of_probe(at), at.through_geometry);
        (sum.weight > 0.0).then(|| Self::falling(&sum))
    }

    fn plant_light(&self, plant: &PackedPlant<'_>) -> Option<PlantLight> {
        if !has_lightmap(&self.level, plant.bsp) {
            return Some(unlit_reach_plant(plant, &self.ambient));
        }
        let read = unpack_instance(plant.encoding, plant.bytes, plant.bounds_min, plant.bounds_size);
        let frame = RayFrame::of_plant(&read, plant.set.bounds, plant.set.hanging);
        let (mut sum, last) = self.gather(&frame, !plant.set.no_light_through_geometry);
        if sum.weight.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            sum = self.sky_gathered(frame.center, last);
        }
        let light = Self::falling(&sum);
        let ground = read.ground_tint;
        let share = 1.0 / sum.weight;
        let tinted: [f32; 3] =
            std::array::from_fn(|channel| ((sum.albedo[channel] * share) * ground) + read.tint[channel] * (1.0 - ground));
        let color = std::array::from_fn(|channel| tinted[channel] * light[channel]);
        Some(PlantLight { color: encode_decorator_light(color, tinted), sun: Some(truncated_byte((sum.sun / sum.weight) * 255.0)) })
    }
}

// ---------------------------------------------------------------- Halo 4

/// A lobe pair as linear SH (`s_lightmap_sample::ConvertLinearSHToQuadraticSH`,
/// X `0x83AE5458`: per lobe `(w, −y, z, −x)` × its color, summed; the
/// quadratic terms zero), so `sh_evaluate` (`ravi_order_3`) gives
/// `color·(fC1·d·n + fC0·w)` per lobe.
fn vmf_to_linear_sh(vmf: &Halo4Vmf) -> Sh27 {
    let mut sh = [[0.0; 9]; 3];
    for (direction, color) in [(vmf[0], vmf[1]), (vmf[2], vmf[3])] {
        for (terms, color) in sh.iter_mut().zip(color) {
            terms[0] += direction[3] * color;
            terms[1] += -direction[1] * color;
            terms[2] += direction[2] * color;
            terms[3] += -direction[0] * color;
        }
    }
    sh
}

/// The sun byte (Sapien `0x140BEBAF5`): the BSP's `decorator sunlight
/// minimum` unless the sun is above it, × 255, truncated with no clamp.
fn sun_byte(minimum: f32, sun: f32) -> u8 {
    let minimum = minimum.clamp(0.0, 1.0);
    let share = if minimum - sun >= 0.0 { minimum } else { sun };
    truncated_byte(share * 255.0)
}

fn toward(from: f32, to: f32, share: f32) -> f32 {
    from + (to - from) * share
}

/// The tint leaning to 0.3 by its ground part.
fn unlit_halo4_plant(plant: &PackedPlant<'_>, sunlight_minimum: f32) -> PlantLight {
    let read = unpack_instance(plant.encoding, plant.bytes, plant.bounds_min, plant.bounds_size);
    let color = read.tint.map(|tint| toward(tint, 0.3, read.ground_tint));
    PlantLight { color: encode_rgbk_halo4(color), sun: Some(sun_byte(sunlight_minimum, 0.0)) }
}

/// Halo 4's light: each hit's lobe pair as linear SH.
struct Halo4Light {
    level: Level,
    mappings: LevelSampling,
    sampling: Halo4Sampling,
}

impl Halo4Light {
    fn gather(&self, frame: &RayFrame, through_geometry: bool) -> Option<Gathered> {
        let sum = gather(frame, through_geometry, true, |from, along| {
            // Any outcome but a success is a miss here (M `0x140BEB55D`): a
            // surface of a BSP without a lightmap too.
            let (outcome, hit) = halo4_sample(&self.level, &self.mappings, &self.sampling, point(from), vector(along));
            let hit = hit.filter(|_| outcome == Halo4SampleOutcome::Success)?;
            Some(RayHit {
                point: coordinates(hit.position),
                normal: hit.normal,
                albedo: hit.albedo,
                sh: vmf_to_linear_sh(&hit.vmf),
                sun: hit.vmf[1][3],
            })
        });
        (sum.weight > 0.0).then_some(sum)
    }

    fn falling(sum: &Gathered) -> [f32; 3] {
        let length = dot(sum.normal, sum.normal).sqrt().max(1e-6);
        sh_evaluate(&sum.sh, sum.normal.map(|axis| axis / length)).map(|light| light / sum.weight)
    }
}

impl DecoratorLightSampler for Halo4Light {
    fn light(&self, at: &DecoratorProbe) -> Option<[f32; 3]> {
        self.gather(&RayFrame::of_probe(at), at.through_geometry).map(|sum| Self::falling(&sum))
    }

    fn plant_light(&self, plant: &PackedPlant<'_>) -> Option<PlantLight> {
        let bsp = self.level.scenario.bsps.get(usize::from(plant.bsp));
        let sunlight_minimum = bsp.map_or(0.0, |bsp| bsp.decorator_sunlight_minimum);
        if !has_lightmap(&self.level, plant.bsp) {
            return Some(unlit_halo4_plant(plant, sunlight_minimum));
        }
        let read = unpack_instance(plant.encoding, plant.bytes, plant.bounds_min, plant.bounds_size);
        let frame = RayFrame::of_plant(&read, plant.set.bounds, plant.set.hanging);
        let (light, surface, sun) = match self.gather(&frame, !plant.set.no_light_through_geometry) {
            Some(sum) => (Self::falling(&sum), sum.albedo.map(|albedo| albedo / sum.weight), sum.sun / sum.weight),
            // No ray brought light: a gray surface facing up under half a
            // unit of the constant term, in red alone.
            None => {
                let mut sh = [[0.0f32; 9]; 3];
                sh[0][0] = 0.5;
                (sh_evaluate(&sh, [0.0, 0.0, 1.0]), [0.5; 3], 0.0)
            }
        };
        let keeps_color = plant.do_not_desaturate || bsp.is_some_and(|bsp| bsp.flags.do_not_desaturate_decorators);
        let light = if keeps_color { light } else { [((light[0] + light[1] + light[2]) / 3.0).max(0.0); 3] };
        let color = std::array::from_fn(|channel| toward(read.tint[channel], surface[channel], read.ground_tint) * light[channel]);
        Some(PlantLight { color: encode_rgbk_halo4(color), sun: Some(sun_byte(sunlight_minimum, sun)) })
    }
}

#[cfg(test)]
mod tests {
    use blam_tags::math::RealQuaternion;

    use super::*;
    use crate::decorators::decorator_bake::{Plant, pack_instance};

    /// The rows as Sapien M `0x141DE4EC0` / `0x141DE4FE0` hold them (read
    /// as f32 from the MCC binary); Halo 3's are the same.
    #[test]
    fn ray_tables_match_the_mcc_binary() {
        let ground: [f32; 70] = [
            0.5, 0.5, 0.9, 0.0, 0.0, -1.0, 2.8, 0.5, 0.5, 0.1, 0.0, 0.0, 1.0, 2.0, 0.5, 0.1, 0.5, 0.0, 1.0, 0.0, 2.0, 0.5, 0.9, 0.5, 0.0, -1.0, 0.0, 2.0, 0.1,
            0.5, 0.5, 1.0, 0.0, 0.0, 2.0, 0.9, 0.5, 0.5, -1.0, 0.0, 0.0, 2.0, 0.9, 0.5, 0.9, 0.0, 0.0, -1.0, 2.8, 0.1, 0.5, 0.9, 0.0, 0.0, -1.0, 2.8, 0.5, 0.9,
            0.9, 0.0, 0.0, -1.0, 2.8, 0.5, 0.1, 0.9, 0.0, 0.0, -1.0, 2.8,
        ];
        let hanging: [f32; 70] = [
            0.1, 0.5, 0.9, 1.0, 0.0, -0.1, 1.5, 0.9, 0.5, 0.9, -1.0, 0.0, -0.1, 1.5, 0.5, 0.1, 0.9, 0.0, 1.0, -0.1, 1.5, 0.5, 0.9, 0.9, 0.0, -1.0, -0.1, 1.5,
            0.1, 0.1, 0.8, 0.7, 0.7, 0.3, 1.5, 0.9, 0.9, 0.8, -0.7, -0.7, 0.3, 1.5, 0.1, 0.9, 0.8, 0.7, -0.7, 0.3, 1.5, 0.9, 0.1, 0.8, -0.7, 0.7, 0.1, 1.5, 0.5,
            0.5, 0.7, 0.0, 0.0, 1.0, 1.0, 0.5, 0.5, 0.9, 0.0, 0.0, -1.0, 2.0,
        ];
        let flat = |rows: &[RayRow; 10]| {
            rows.iter().flat_map(|(start, direction, length)| start.iter().chain(direction).copied().chain([*length])).collect::<Vec<f32>>()
        };
        assert_eq!(flat(&GROUND_RAYS), ground.to_vec());
        assert_eq!(flat(&HANGING_RAYS), hanging.to_vec());
    }

    /// A scaled plant, turned a quarter about x: its rays start inside its
    /// box and grow with it once. A quaternion that turns points before it
    /// is normalized would apply the scale twice.
    #[test]
    fn a_scaled_and_turned_plant_casts_from_its_own_box() {
        let half = std::f32::consts::FRAC_1_SQRT_2;
        for (encoding, scale) in [
            (InstanceEncoding::Halo3, 2.0),
            (InstanceEncoding::Odst, 2.0),
            (InstanceEncoding::Reach, 0.5),
            (InstanceEncoding::Halo4, 4.0),
        ] {
            let plant = Plant {
                position: [10.0, 0.0, 0.0],
                rotation: RealQuaternion { i: half, j: 0.0, k: 0.0, w: half },
                scale,
                mesh: 0,
                motion: 0,
                ground_tint: 0,
                tint: [0.0; 3],
            };
            let bytes = pack_instance(encoding, &plant, plant.position, [1.0; 3]);
            let read = unpack_instance(encoding, &bytes, plant.position, [1.0; 3]);
            let frame = RayFrame::of_plant(&read, [[0.0; 3], [1.0; 3]], false);
            let near = |found: [f32; 3], expected: [f32; 3]| {
                for axis in 0..3 {
                    assert!((found[axis] - expected[axis]).abs() < 0.04 * scale, "{encoding:?}: {found:?} for {expected:?}");
                }
            };
            near(frame.center, [10.0 + 0.5 * scale, -0.5 * scale, 0.5 * scale]);
            let (start, step) = frame.rays[0];
            near(start, [10.0 + 0.5 * scale, -0.9 * scale, 0.5 * scale]);
            near(step, [0.0, 3f32.sqrt() * 0.5 * 2.8 * scale, 0.0]);
        }
    }

    fn hit(constant: f32) -> RayHit {
        RayHit { point: [0.0; 3], normal: [0.0, 0.0, 1.0], albedo: [1.0; 3], sh: [[constant; 9]; 3], sun: 1.0 }
    }

    /// Reach and Halo 4 cast on only until a ray hits, unless each start is
    /// tested from the center first; Halo 3 and ODST cast all ten.
    #[test]
    fn a_hit_serves_the_later_rays_in_reach_and_halo_4() {
        let frame = RayFrame::new([0.0; 3], &quaternion_basis(RealQuaternion::IDENTITY), 1.0, [0.0; 3], [1.0; 3], false);
        let casts = |through: bool, keeps_hit: bool| {
            let mut count = 0;
            let sum = gather(&frame, through, keeps_hit, |_, _| {
                count += 1;
                (count > 2).then(|| hit(1.0))
            });
            (count, (sum.weight * frame.floor).round())
        };
        assert_eq!(casts(true, true), (3, 8.0));
        assert_eq!(casts(true, false), (10, 8.0));
        // The first ray's two casts miss; from then on every test from the
        // center hits.
        assert_eq!(casts(false, true).0, 11);
        // Light with no positive constant term is no light.
        assert_eq!(gather(&frame, true, false, |_, _| Some(hit(0.0))).weight, 0.0);
    }

    #[test]
    fn reachs_light_byte_reads_back_through_the_shader() {
        let tint = [0.5, 0.4, 0.3];
        let color = [1.2, 0.9, 0.6];
        let bytes = encode_decorator_light(color, tint);
        let scale = 2f32.powf(f32::from(bytes[3]) / 4.0 - 31.75);
        for channel in 0..3 {
            let back = f32::from(bytes[channel]) / 255.0 * scale;
            assert!((back - color[channel]).abs() / color[channel] < 0.02, "{back}");
        }
    }

    /// The game's zero test is on the ratio and writes four zeros (Sapien
    /// `0x140B1A8C0`). A ratio just above 1e-32 still encodes.
    #[test]
    fn zero_light_encodes_as_four_zeros() {
        assert_eq!(encode_decorator_light([0.0; 3], [0.5; 3]), [0; 4]);
        assert_ne!(encode_decorator_light([1e-20, 0.0, 0.0], [0.5; 3]), [0; 4]);
        // k = floor(4·log2(ratio)) + 1 against the tint: ratio 1.1 → k 1.
        assert_eq!(encode_decorator_light([0.55; 3], [0.5; 3])[3], 128);
    }

    /// The sun byte is truncated with no clamp (`cvttss2si`, low byte).
    #[test]
    fn the_sun_byte_is_not_clamped() {
        assert_eq!(truncated_byte(300.0), 44);
        assert_eq!(truncated_byte(3e10), 0);
        assert_eq!(truncated_byte(f32::NAN), 0);
        assert_eq!(truncated_byte(127.9), 127);
        // Halo 4: at least the BSP's minimum.
        assert_eq!((sun_byte(0.5, 0.25), sun_byte(0.5, 1.0), sun_byte(2.0, 0.0)), (127, 255, 255));
    }

    /// The SH9 projection of a dual vMF (Sapien `0x140B79B20`): the zonal
    /// factors are 1 for band 0 and fall with the lobe's spread, and a lobe
    /// pointing up lights up more than down.
    #[test]
    fn the_dual_vmf_projects_to_sh9_as_the_game_does() {
        let z = vmf_zonal(vmf_sharpness(1.0));
        assert!((z[0] - 1.0).abs() < 1e-5 && z[1] < z[0] && z[2] < z[1] && z[2] > 0.0, "{z:?}");
        // Bandwidth 0 still has a little sharpness (0.456), not none.
        assert!((vmf_sharpness(0.0) - 0.4563).abs() < 1e-3);
        // `e^{2k} − 1` at 0 is 0: bands 1 and 2 vanish.
        assert_eq!(vmf_zonal(0.0)[1..], [0.0, 0.0]);
        let terms: VmfTerms = [[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0], [0.2, 0.2, 0.2, 0.0]];
        let sh = dual_vmf_to_sh9(&terms);
        let up = sh9_evaluate([0.0, 0.0, 1.0], &sh[0]);
        let down = sh9_evaluate([0.0, 0.0, -1.0], &sh[0]);
        assert!(up > down && down > 0.0, "{up} {down}");
    }

    /// The light of plants without rays over the game's built-in sky
    /// (`0x140B7A350`): `(a7·a4 + a12 + a11²·a19)/π` a channel.
    #[test]
    fn reachs_unlit_light_is_the_sky() {
        let ambient = SkyAmbient::of(None);
        let a = MISSING_SKY;
        let red = ((a[7] * a[4] + a[12]) + a[11] * a[11] * a[19]) * 0.318_309_87;
        assert!((ambient.light[0] - red).abs() < 1e-6);
        assert_eq!(ambient.sun, 1.0);
        // Without the sun's part it is far dimmer.
        assert!(ambient.light[0] > (a[7] * a[4] + a[12]) * 0.318_309_87 * 2.0);
    }

    /// A Halo 4 lobe as linear SH: its constant part falls on every side
    /// alike, its direction adds above what it takes below.
    #[test]
    fn linear_sh_evaluates_as_the_lobe() {
        let vmf: Halo4Vmf = [[0.0, 0.0, 1.0, 0.5], [2.0, 2.0, 2.0, 1.0], [0.0; 4], [0.0, 0.0, 0.0, 1.0]];
        let sh = vmf_to_linear_sh(&vmf);
        let [up, side, down] = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]].map(|normal| sh_evaluate(&sh, normal)[0]);
        assert!(up > side && side > down && side > 0.0, "{up} {side} {down}");
        assert!((up + down - 2.0 * side).abs() < 1e-5);
    }

    /// A Halo 3 or ODST plant in a BSP without a lightmap carries its tint,
    /// read back from its sRGB bytes, as the RGBE color the shader reads:
    /// Halo 3 Sapien `0x1407F1290` jumps past the lightmap (`0x1407F13D9`)
    /// to the same RGBE tail (`frexp` at `0x1407F1C70`). The control: the
    /// tint and ground bytes read as RGBE are not the tint.
    #[test]
    fn unlit_decorators_carry_the_tint_as_rgbe() {
        use blam_tags::game::GameId;
        use blam_tags::math::color_math::srgb_to_linear;
        use blam_tags::math::floating_point_tools::decode_rgbe;

        let Some(kit) = crate::tag_files::test_kits::kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let set = tags
            .runtime::<DecoratorSetDefinition>((b"dctr", r"levels\dlc\bunkerworld\decorators\deadweed"), &())
            .unwrap_or_else(|error| panic!("{error}"));
        let relative = |got: [f32; 3], wanted: [f32; 3]| {
            let largest = wanted[0].max(wanted[1]).max(wanted[2]).max(1e-6);
            (0..3).map(|channel| (got[channel] - wanted[channel]).abs() / largest).fold(0.0f32, f32::max)
        };
        for (encoding, odst) in [(InstanceEncoding::Halo3, false), (InstanceEncoding::Odst, true)] {
            for tint in [[0.8, 0.5, 0.2], [0.05, 0.3, 0.9], [1.0, 1.0, 1.0]] {
                let plant = Plant { position: [1.0; 3], rotation: RealQuaternion::IDENTITY, scale: 1.0, mesh: 0, motion: 0, ground_tint: 200, tint };
                let bytes = pack_instance(encoding, &plant, [0.0; 3], [2.0; 3]);
                let packed = PackedPlant {
                    bytes: &bytes,
                    encoding,
                    bounds_min: [0.0; 3],
                    bounds_size: [2.0; 3],
                    set: &set,
                    do_not_desaturate: false,
                    bsp: 0,
                    cluster: 0,
                };
                let light = unlit_probe_plant(&packed, odst);
                let stored = [12, 13, 14].map(|at| srgb_to_linear(f32::from(bytes[at]) / 255.0));
                let back = decode_rgbe(light.color);
                assert!(relative(back, stored) < 0.02, "{encoding:?} {tint:?}: {back:?} for {stored:?}");
                let raw = decode_rgbe([bytes[12], bytes[13], bytes[14], bytes[15]]);
                assert!(relative(raw, stored) > 0.02, "control: {encoding:?} {tint:?}: the raw bytes are {raw:?}");
            }
        }
    }
}
