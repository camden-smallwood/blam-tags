//! Halo 4's and Halo 2 Anniversary's object lighting: an object's sample and
//! the constants a draw sets from it (`lights_prepare_for_object_static_new` M
//! `0x140FA4090`, Sapien `0x14133BE20`; `setup_object_lighting_for_pass` X
//! `0x83B03810`, Sapien `0x140C4E760`; 2-h4 §2).
//!
//! Where no active BSP has a lightmap every object has the frame's default
//! lighting. Else the first that answers counts:
//!
//! 1. the placement's `light airprobe name`: the nearest probe of that name;
//! 2. objects with a model that are lit by probes first (`model use airprobe
//!    lighting first`, `object samples lightprobes only`, and machines): the
//!    blend at any distance;
//! 3. the rays (Sapien `0x14133B230`): the lightmap below, or the light of the
//!    vehicle, scenery, machine or giant in the way. The air probes within
//!    [`BLEND_AIR_PROBE_RADIUS`] add their SH to a near surface and take the
//!    place of a far one;
//! 4. the blend at any distance (the retry with sideways rays, M
//!    `0x140FA4090`, casts the same rays again); 5. nothing: the sample stays
//!    cleared.
//!
//! Every ray, the blend and the named probe start at the middle of the object's
//! bounding sphere (Sapien `0x14133BE20`, `0x14133B230`, `0x14133B100`: object
//! +64), whatever the scenario says of big vehicles.
//!
//! `object uses only own static lightmap` is read by neither the update nor the
//! sampling. `locked precomputed probes` keeps a named air probe for an object
//! that has moved in play; here an object is lit where it stands at rest, and
//! no model of either kit has it. The names `nearest` (id 506) and the
//! scenario's own `airprobes` are used by no placement of the kits.

// Terms are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_tags::math::color_math::rgb_brightness_halo1;
use blam_tags::math::real_math::{BoundingSphere, distance, dot, length, lerp, minus, plus, plus_scaled, scaled, unit_or_unchanged, unit_or_up};
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags::{TagLoadError, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::effects::surroundings::SurroundingLight;
use crate::geometry::geometry_sampling::{LevelSampling, level_sampling_load, sampled_bsps};
use crate::geometry::geometry_sampling_halo4::{
    Halo4AirProbe, Halo4Sample, Halo4SampleOutcome, Halo4Sampling, fc0, fc1, fc2, fc3, halo4_air_probes, halo4_blend_air_probes, halo4_sample,
    halo4_sample_one_air_probe, halo4_sampling_load, remove_hemisphere_from_sh,
};
use crate::objects::object_lighting_flags::AuthoredProbe;
use crate::objects::object_placement::{ObjectIndex, ObjectType};
use crate::objects::object_states::ObjectLight;
use crate::physics::collision_bsp::CollisionTestFlags;
use crate::physics::havok_environment_halo4::LAYER_DECAL;
use crate::render::render_exposure::{effect_lighting_constants, effect_probe_color, effect_probe_intensity};
use crate::render::render_objects_static_lighting::{
    GameLighting, LightRay, LightSourceStep, LightingScene, Met, POINT_RAISE, RayPlan, Subject, Unlit, first_light, point_of, sideways_rays, turn,
};
use crate::render::render_objects_static_lighting_odst::odst_sideways_stretch;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_lightmap_halo4::{DEFAULT_LIGHTING, Halo4Vmf, MINIMUM_DIRECT_UNDER_SHADOW, Sh27};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structure_lighting_info_halo4::Halo4AnalyticLight;
use crate::structures::structures::LightmappingPolicy;
use crate::tag_files::Tags;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// The air probes that count beside a surface (`sample_air_probes(P, 30.0)` in
/// M `0x140FA4090`).
pub const BLEND_AIR_PROBE_RADIUS: f32 = 30.0;

/// The air probes that light a point in the open
/// (`c_geometry_sampler::sample_surface_or_air_probe`, X `0x82B0E6B0`).
const POINT_AIR_PROBE_RADIUS: f32 = 60.0;

/// Which rule lit an object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Halo4LightingSource {
    /// No active BSP has a lightmap: the frame's default lighting.
    DefaultLighting,
    /// Its root's, in the terms of its own definition.
    Parent,
    NamedAirProbe,
    /// `model use airprobe lighting first`, `samples lightprobes only` or a
    /// machine: the air-probe blend.
    ProbeFirst,
    /// What a ray hit, with the SH of the air probes around.
    SurfaceWithProbeSh,
    /// A ray hit, replaced whole by nearer air probes.
    SurfaceReplacedByProbes,
    /// Every ray failed: the air-probe blend at any distance.
    AirProbesAfterRays,
    /// Nothing: the sample stays cleared (black).
    None,
}

/// One object's lighting as `setup_object_lighting_for_pass` binds it.
#[derive(Debug, Clone, PartialEq)]
pub struct Halo4ObjectLight {
    pub source: Halo4LightingSource,
    /// The sample (`None` with default lighting).
    pub sample: Option<Halo4Sample>,
    /// `ps_model_vmf_lighting`: the sample's lobes, lobe colors × the
    /// authored-probe factor `A`.
    pub vmf: Halo4Vmf,
    /// `ps_model_sh_lighting` before packing: the SH × confidence (blended
    /// with the authored probe for bipeds and vehicles).
    pub sh: Sh27,
    /// `[7].xyz` = −normal, `[7].w` = confidence ≠ 1.
    pub sh_normal: [f32; 3],
    pub sh_gate: bool,
    pub confidence: f32,
    /// The sample BSP's baked sun (direction, intensity × A) and
    /// `ps_boolean_using_floating_sun`.
    pub sun: Option<([f32; 3], [f32; 3])>,
    /// The lamp that lights the object by itself, when the sample names a light
    /// other than the sun: its place and its color × intensity × A, as
    /// `setup_object_lighting_for_pass` (Sapien `0x140C4F11B`) binds them.
    pub analytic: Option<Halo4AnalyticLight>,
    /// `ps_bsp_lightmap_scale_constants.y` for objects: always 0.3.
    pub minimum_direct: f32,
    /// The four surface samples disagree. With a valid cached surface the
    /// next draw retains its surface terms (Sapien `0x140596440`).
    unstable_surface: bool,
}

impl Halo4ObjectLight {
    /// `setup_default_lighting(1)` (Halo 4 Sapien 0x140C4E690, Halo 2
    /// Anniversary 0x140C4F2B0): the default lobes and a cleared probe of
    /// confidence 0. A confidence of 1 would close the gate, and the lobes of
    /// an unsharpened surface would light nothing.
    fn default_lighting(source: Halo4LightingSource) -> Self {
        Self {
            source,
            sample: None,
            vmf: DEFAULT_LIGHTING,
            sh: [[0.0; 9]; 3],
            sh_normal: [0.0, 0.0, -1.0],
            sh_gate: true,
            confidence: 0.0,
            sun: None,
            analytic: None,
            minimum_direct: MINIMUM_DIRECT_UNDER_SHADOW,
            unstable_surface: false,
        }
    }

    /// What a draw binds from `sample`. `sun`: of its BSP, by the authored
    /// probe's factor already.
    fn of_sample(source: Halo4LightingSource, sample: Halo4Sample, authored: &Authored, sun: Option<([f32; 3], [f32; 3])>) -> Self {
        let confidence = sample.confidence();
        let mut vmf = sample.vmf;
        for color in [1, 3] {
            for channel in &mut vmf[color][..3] {
                *channel *= authored.factor;
            }
        }
        Self {
            source,
            vmf,
            sh: std::array::from_fn(|c| std::array::from_fn(|k| authored.added[c][k] + sample.sh[c][k] * confidence * authored.factor)),
            sh_normal: sample.normal.map(|axis| -axis),
            sh_gate: confidence != 1.0,
            confidence,
            sun,
            analytic: sample.analytic.filter(|light| !light.is_sun).map(|light| Halo4AnalyticLight { colour: scaled(light.colour, authored.factor), ..light }),
            minimum_direct: MINIMUM_DIRECT_UNDER_SHADOW,
            unstable_surface: false,
            sample: Some(sample),
        }
    }

    /// What the authored probe did to this light: `sample` is what it was made
    /// from.
    fn authored(&self, sample: &Halo4Sample) -> Authored {
        let colors = [1, 3].into_iter().flat_map(|row: usize| (0..3).map(move |channel: usize| (sample.vmf[row][channel], self.vmf[row][channel])));
        let (plain, bound) = colors.fold((0.0, 0.0), |most: (f32, f32), color| if color.0.abs() > most.0.abs() { color } else { most });
        let factor = if plain == 0.0 { 1.0 } else { bound / plain };
        let added = std::array::from_fn(|c| std::array::from_fn(|k| self.sh[c][k] - sample.sh[c][k] * self.confidence * factor));
        Authored { factor, added }
    }

    /// One step toward `sampled` by `share` (Sapien `0x140BD5030`): the sample
    /// moves ([`sample_toward`]), and what a draw binds is worked out from it.
    /// `None` where the two are near enough.
    pub(crate) fn toward(&self, sampled: &Self, share: f32) -> Option<Self> {
        let (Some(from), Some(to)) = (&self.sample, &sampled.sample) else {
            // Default lighting has nothing to come from.
            return (self != sampled).then(|| sampled.clone());
        };
        if sampled.unstable_surface && from.valid && !from.pure_air_probe {
            let target = Halo4Sample {
                vmf: from.vmf, normal: from.normal, surface_energy: from.surface_energy, bsp: from.bsp, ..to.clone()
            };
            let mut sample = sample_toward(from, &target, share)?;
            sample.vmf = from.vmf;
            return Some(Self::of_sample(sampled.source, sample, &self.authored(from), self.sun));
        }
        let sample = sample_toward(from, to, share)?;
        Some(Self::of_sample(sampled.source, sample, &sampled.authored(to), sampled.sun))
    }
}

/// One lobe of a sample: its direction with its share, its color with the light's
/// visibility or the bandwidth.
type Lobe = [[f32; 4]; 2];

fn xyz([x, y, z, _]: [f32; 4]) -> [f32; 3] {
    [x, y, z]
}

/// How far two lobes are apart: the square between their directions, the
/// luminance between their colors and the difference of their fourth numbers.
fn lobes_apart(a: Lobe, b: Lobe) -> f32 {
    let between = minus(xyz(a[0]), xyz(b[0]));
    dot(between, between) + colors_apart(xyz(a[1]), xyz(b[1])) + (a[0][3] - b[0][3]).abs()
}

fn colors_apart(a: [f32; 3], b: [f32; 3]) -> f32 {
    rgb_brightness_halo1(std::array::from_fn(|channel| (a[channel] - b[channel]).abs()))
}

/// A color on its way by its square root.
fn color_toward(from: [f32; 3], to: [f32; 3], share: f32) -> [f32; 3] {
    std::array::from_fn(|channel| lerp(from[channel].max(0.0).sqrt(), to[channel].max(0.0).sqrt(), share).powi(2))
}

/// A vector without useful length immediately takes the other's direction
/// (Sapien `0x140BD55F0`).
fn direction_toward(a: [f32; 3], b: [f32; 3], share: f32) -> [f32; 3] {
    const SHORT: f32 = 0.001;
    if dot(a, a) < SHORT {
        b
    } else if dot(b, b) <= SHORT {
        a
    } else {
        turn(a, b, share)
    }
}

fn lobe_toward(from: Lobe, to: Lobe, share: f32) -> Lobe {
    let [x, y, z] = direction_toward(xyz(from[0]), xyz(to[0]), share);
    let [r, g, blue] = color_toward(xyz(from[1]), xyz(to[1]), share);
    [[x, y, z, lerp(from[0][3], to[0][3], share)], [r, g, blue, lerp(from[1][3], to[1][3], share).max(0.0001)]]
}

/// One step of a shown sample toward a new one. The lobes, the probe and the
/// sun's visibility go three tenths of `share`, the light of its own the whole;
/// everything else is the new one's at once. `None` where the two are 0.05 apart
/// or less.
fn sample_toward(from: &Halo4Sample, to: &Halo4Sample, share: f32) -> Option<Halo4Sample> {
    let slow = 0.3 * share;
    let lobes = |vmf: &Halo4Vmf| -> [Lobe; 2] { [[vmf[0], vmf[1]], [vmf[2], vmf[3]]] };
    let ([mut first, mut second], [to_first, to_second]) = (lobes(&from.vmf), lobes(&to.vmf));
    // The shown lobes may stand in the other order.
    if lobes_apart(first, to_second) + lobes_apart(second, to_first) < lobes_apart(first, to_first) + lobes_apart(second, to_second) {
        (first, second) = (second, first);
    }
    // A light of another kind comes at once, and is never near.
    let lights = from.analytic.zip(to.analytic).filter(|(shown, new)| shown.is_sun == new.is_sun);
    let same_kind = lights.is_some() || (from.analytic.is_none() && to.analytic.is_none());
    let light_apart = lights.map_or(0.0, |(shown, new)| {
        let between = minus(shown.vector, new.vector);
        // Compare visibility after matching the shown lobes to the new ones.
        let shown_color = scaled(shown.colour, first[1][3]);
        let new_color = scaled(new.colour, to_first[1][3]);
        dot(between, between) + colors_apart(shown_color, new_color)
    });
    let probe_apart = from.sh.iter().flatten().zip(to.sh.iter().flatten()).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
    let seen = from.sun_visibility.zip(to.sun_visibility);
    let seen_apart = seen.map_or(0.0, |(shown, new)| 2.0 * (shown - new).abs());
    let apart = lobes_apart(first, to_first) + lobes_apart(second, to_second) + light_apart + probe_apart + seen_apart;
    if same_kind && apart <= 0.05 {
        return None;
    }

    let ([a, b], [c, d]) = (lobe_toward(first, to_first, slow), lobe_toward(second, to_second, slow));
    let analytic = match lights {
        Some((shown, new)) => {
            let vector = direction_toward(shown.vector, new.vector, share);
            Some(Halo4AnalyticLight { vector, colour: color_toward(shown.colour, new.colour, share), ..new })
        }
        None => to.analytic,
    };
    let sun_visibility = match seen {
        // A rise goes in steps of its own.
        Some((shown, new)) => Some(lerp(shown, if new <= 0.005 { 0.0 } else { new.min(shown + 0.5) }, slow)),
        None => to.sun_visibility,
    };
    Some(Halo4Sample {
        vmf: [a, b, c, d],
        analytic,
        sun_visibility,
        sh: std::array::from_fn(|channel| std::array::from_fn(|k| lerp(from.sh[channel][k], to.sh[channel][k], slow))),
        probe_peak: lerp(from.probe_peak, to.probe_peak, slow),
        surface_energy: lerp(from.surface_energy, to.surface_energy.min((1.5 * from.surface_energy).max(0.1)), slow),
        ..to.clone()
    })
}

/// The light of an object opened alone: the default lobes, a cleared probe that
/// counts for nothing and no sun ([`default_sh`]).
pub(crate) fn studio_light() -> Halo4ObjectLight {
    Halo4ObjectLight::default_lighting(Halo4LightingSource::DefaultLighting)
}

/// Read an `aulp` root, postprocessed as the game loads it.
///
/// The root's `Authored Light Probe Intensity Scale!`, `Generated Air Probe
/// Intensity Scale!` and `raw sh data` are runtime fields: the group's
/// postprocess (`authoredlightprobe.cpp`, H4 MCC Sapien `0x140C0B400`)
/// refills them from the single `Lights` element on every load, so a source
/// tag stores zeros there (`z11_valhalla`'s: scales 0, SH 0; its light 1.5
/// and 1). With exactly one element: each of its two lights adds `XMSHEvalDirection(order 3,
/// dir) × intensity × color[c]` into channel `c` of the stored SH
/// ([`authored_light_sh`]), then the two scales are the element's. Another
/// count is the game's error (`There should be one and only 1 element`): the
/// root as stored.
pub fn halo4_authored_probe_read(root: TagStruct<'_>) -> AuthoredProbe {
    let mut sh = [[0.0; 9]; 3];
    if let Some(a) = root.field("raw sh data").and_then(|f| f.as_array()) {
        for (k, e) in a.iter().enumerate().take(27) {
            sh[k / 9][k % 9] = e.read_real("sh data").unwrap_or(0.0);
        }
    }
    let mut authored_scale = root.read_real("Authored Light Probe Intensity Scale").unwrap_or(0.0);
    let mut generated_scale = root.read_real("Generated Air Probe Intensity Scale").unwrap_or(1.0);
    if let Some(lights) = root.field("Lights").and_then(|f| f.as_block())
        && lights.len() == 1
        && let Some(light) = lights.element(0)
    {
        for k in ["1", "2"] {
            let color = light.read_rgb(&format!("Direct color {k}"));
            let added = authored_light_sh(
                light.read_real(&format!("Direction {k}")).unwrap_or(0.0),
                light.read_real(&format!("Front-Back {k}")).unwrap_or(0.0),
                [color.red, color.green, color.blue],
                light.read_real(&format!("Direct intensity {k}")).unwrap_or(0.0),
            );
            for (c, channel) in added.iter().enumerate() {
                for (b, value) in channel.iter().enumerate() {
                    sh[c][b] += value;
                }
            }
        }
        authored_scale = light.read_real("Authored Light Probe Intensity Scale").unwrap_or(0.0);
        generated_scale = light.read_real("Generated Air Probe Intensity Scale").unwrap_or(0.0);
    }
    AuthoredProbe {
        authored_scale,
        generated_scale,
        sh,
        camera_space: root.read_enum_name("Is Camera-space").as_deref() == Some("On"),
        minimum_direct: root.read_real("IO Direct Lighting Minimum Percentage (When in Shadow)").unwrap_or(MINIMUM_DIRECT_UNDER_SHADOW),
    }
}

/// One authored light's SH as the `aulp` postprocess adds it (H4 MCC
/// Sapien `0x140C0B400`, `0x1404F6570`): the direction from its two angles
/// in degrees, `(cos fb, sin d · sin fb, −cos d · sin fb)`, evaluated by
/// `XMSHEvalDirection` at order 3 (`0x140071DC0`) and scaled per channel by
/// `intensity × color[c]` (`XMSHScale`; no windowing).
pub fn authored_light_sh(direction: f32, front_back: f32, color: [f32; 3], intensity: f32) -> Sh27 {
    let (d, fb) = (direction * 0.017453292, front_back * 0.017453292);
    let (x, y, z) = (fb.cos(), d.sin() * fb.sin(), -(d.cos() * fb.sin()));
    let basis = [
        0.282_094_8,
        -0.488_602_52 * y,
        0.488_602_52 * z,
        -0.488_602_52 * x,
        (x * y + x * y) * 0.546_274_24,
        z * -1.092_548_5 * y,
        z * z * 0.946_174_7 - 0.315_391_57,
        z * -1.092_548_5 * x,
        (x * x - y * y) * 0.546_274_24,
    ];
    color.map(|c| basis.map(|b| b * intensity * c))
}

/// The lights a cinematic hangs on one character (`light_rig`). The level's
/// lobes, one lobe of its own, an even fill and up to 16 lights around it.
#[derive(Debug, Clone, PartialEq)]
pub struct LightRig {
    /// Of the lobes the level gives.
    pub environment_lobe_weight: f32,
    pub fill_color: [f32; 3],
    pub fill_scale: f32,
    pub lights: Vec<RigLight>,
    pub lobe_color: [f32; 3],
    pub lobe_intensity: f32,
    /// Radians, as [`Self::lobe_phi`]; the tag has degrees.
    pub lobe_theta: f32,
    pub lobe_phi: f32,
    pub lobe_scale: f32,
    pub lobe_vs_fill_scale: f32,
}

/// One of a rig's `Directional light rigs`.
#[derive(Debug, Clone, PartialEq)]
pub struct RigLight {
    pub follows_object: bool,
    pub at_marker: bool,
    /// Radians, as [`LightRig::lobe_theta`].
    pub theta: f32,
    pub phi: f32,
    pub distance: f32,
    /// The `ligh` it is made of.
    pub light: Option<TagReference>,
}

impl LightRig {
    /// The tag after the game's step (Halo 4 Sapien `0x1406E78E0`, Halo 2
    /// Anniversary's `0x1406E5FD0`): a rig whose fill scale, lobe intensity and
    /// lobe scale are all 0 was never set and takes 1 for each.
    fn read(root: &TagStruct<'_>) -> Self {
        let [fill_scale, lobe_intensity, lobe_scale] =
            whole_when_unset(["Rig fill scale", "Rig vmf lobe intensity", "Rig vmf lobe scale"].map(|name| root.real(name)));
        let lights = root.elements("Directional light rigs");
        Self {
            environment_lobe_weight: root.real("Environment vmf lobe weight"),
            fill_color: root.rgb("Rig fill color"),
            fill_scale,
            lights: lights.iter().map(RigLight::read).collect(),
            lobe_color: root.rgb("Rig vmf lobe color"),
            lobe_intensity,
            lobe_theta: root.real("Rig vmf lobe theta").to_radians(),
            lobe_phi: root.real("Rig vmf lobe phi").to_radians(),
            lobe_scale,
            lobe_vs_fill_scale: root.real("Rig vmf lobe vs fill scale"),
        }
    }
}

fn whole_when_unset(scales: [f32; 3]) -> [f32; 3] {
    if scales == [0.0; 3] { [1.0; 3] } else { scales }
}

impl RigLight {
    fn read(row: &TagStruct<'_>) -> Self {
        Self {
            follows_object: row.has_flag("Location", "follow object"),
            at_marker: row.has_flag("Location", "position at marker"),
            theta: row.real("Theta").to_radians(),
            phi: row.real("Phi").to_radians(),
            distance: row.real("Distance from location"),
            light: row.reference("Midnight light").map(|light| TagReference { group: Some(light.group), path: light.name.to_owned() }),
        }
    }
}

impl RuntimeTag for LightRig {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        Ok(Self::read(&cx.own()?.root()))
    }

    fn heap_bytes(&self) -> usize {
        self.lights.capacity() * size_of::<RigLight>() + self.lights.iter().filter_map(|light| light.light.as_ref()).map(|light| light.path.capacity()).sum::<usize>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

// ---------------------------------------------------------------------------
// The lighter

/// A BSP's `authored light probe`, and the one its vehicles take before it.
#[derive(Debug, Clone, Copy)]
struct AuthoredProbes {
    plain: Option<AuthoredProbe>,
    vehicles: Option<AuthoredProbe>,
}

/// What a BSP's authored probe makes of a sample (`GetBlendedProbe`, M
/// `0x1408C28F0`): `Authored Light Probe Intensity Scale × raw sh data + SH ×
/// Generated Air Probe Intensity Scale`, the lobes and lights by the same
/// factor as the SH.
#[derive(Debug, Clone, Copy)]
struct Authored {
    factor: f32,
    added: Sh27,
}

impl Authored {
    const NONE: Self = Self { factor: 1.0, added: [[0.0; 9]; 3] };

    fn of(probe: &AuthoredProbe) -> Self {
        Self { factor: probe.generated_scale, added: probe.sh.map(|channel| channel.map(|term| term * probe.authored_scale)) }
    }
}

/// A light a ray found, and how far from the object's middle.
struct Found {
    sample: Halo4Sample,
    away: f32,
}

struct SurfaceChoice {
    found: Found,
    disagrees: bool,
}

/// Halo 4's and Halo 2 Anniversary's part of
/// [`ObjectLighter`](crate::render::render_objects_static_lighting::ObjectLighter).
pub(crate) struct Halo4Lighter {
    mappings: LevelSampling,
    sampling: Halo4Sampling,
    probes: Vec<Halo4AirProbe>,
    /// Of the loaded BSPs.
    authored: BTreeMap<BspIndex, AuthoredProbes>,
}

/// How the light's rays meet the level: `PhysicsRayCastInput(.., 16)`, on the
/// decal layer, for what stands before it and for the way to the sun.
const LEVEL_RAY: u32 = CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE;

fn level_hit(level: &Level, start: RealPoint3d, along: RealVector3d) -> Option<f32> {
    level.collision.test_vector_layer(level.active, start, along, CollisionTestFlags::new(LEVEL_RAY), Some(LAYER_DECAL)).map(|hit| hit.t)
}

impl Halo4Lighter {
    pub(crate) fn new(level: &Level, tags: &Tags) -> Self {
        let read = |probe: &Option<TagReference>| {
            let tag = tags.noted(tags.tag(probe.as_ref()?))?;
            Some(halo4_authored_probe_read(tag.root()))
        };
        let authored = level.bsps.iter().filter_map(|bsp| {
            let entry = level.scenario.bsps.get(usize::from(bsp.index))?;
            Some((bsp.index, AuthoredProbes { plain: read(&entry.authored_light_probe), vehicles: read(&entry.vehicle_authored_light_probe) }))
        });
        Self {
            mappings: level_sampling_load(sampled_bsps(level), tags),
            sampling: halo4_sampling_load(sampled_bsps(level), tags),
            probes: halo4_air_probes(level),
            authored: authored.collect(),
        }
    }

    /// The blend of the air probes within `radius` of `at`, and how far the
    /// nearest of all is.
    fn air_probes(&self, at: RealPoint3d, radius: f32) -> (Option<Halo4Sample>, f32) {
        halo4_blend_air_probes(&self.probes, at, radius, &self.sampling)
    }

    /// The sample of an object and the rule that gave it; `None` when nothing
    /// lit it.
    fn sampled(&self, scene: &LightingScene<'_>, subject: &Subject<'_>) -> Result<(Halo4LightingSource, Option<Halo4Sample>, bool), Unlit> {
        let (level, flags) = (scene.level, &subject.flags);
        let center = subject.center();
        if level.scenario.settings.lightmap.is_some()
            && let Some(name) = subject.placement.and_then(|placement| placement.light_airprobe.as_deref())
            && let Some(probe) = named_probe(&self.probes, name, center)
            && let Some(sample) = halo4_sample_one_air_probe(probe, center, &self.sampling)
        {
            return Ok((Halo4LightingSource::NamedAirProbe, Some(sample), false));
        }
        let probes_first = subject.has_model && (flags.air_probes_first || flags.probes_only || subject.kind == ObjectType::Machine);
        if probes_first && let (Some(sample), _) = self.air_probes(center, f32::MAX) {
            return Ok((Halo4LightingSource::ProbeFirst, Some(sample), false));
        }
        let found = first_light(scene.rules.order, |step| {
            Ok(match step {
                LightSourceStep::Ray if scene.rules.ordinary_rays(flags.search_cardinal) => {
                    self.cast(scene, subject, &plan(scene, subject).rays(scene.rules))?.map(|found| self.with_probes(subject, found))
                }
                LightSourceStep::Sideways if flags.search_cardinal => {
                    let rays = sideways_rays(scene.rules, subject.sphere.center, odst_sideways_stretch(subject.sphere.radius), 0.0);
                    self.cast(scene, subject, &rays)?.map(|found| self.with_probes(subject, found))
                }
                LightSourceStep::AirProbe => self.air_probes(center, f32::MAX).0.map(|sample| (Halo4LightingSource::AirProbesAfterRays, sample, false)),
                LightSourceStep::Ray
                | LightSourceStep::Sideways
                | LightSourceStep::Stored
                | LightSourceStep::Cluster
                | LightSourceStep::Sky
                | LightSourceStep::Default => None,
            })
        })?;
        Ok(found.map_or((Halo4LightingSource::None, None, false), |(source, sample, disagrees)| (source, Some(sample), disagrees)))
    }

    /// The first ray that samples. A biped or a crate is sampled at four spots
    /// (Sapien `0x140598BD0`): the ray's own and three a twentieth of its radius
    /// around it.
    fn cast(&self, scene: &LightingScene<'_>, subject: &Subject<'_>, rays: &[LightRay]) -> Result<Option<SurfaceChoice>, Unlit> {
        let spread = around(&subject.transform, subject.sphere.radius);
        let around = if matches!(subject.kind, ObjectType::Biped | ObjectType::Crate) { &spread[..] } else { &[] };
        for ray in rays {
            let mut found = Vec::new();
            for offset in std::iter::once([0.0; 3]).chain(around.iter().copied()) {
                found.extend(self.hit(scene, subject, &LightRay { start: plus(ray.start, offset), ..*ray })?);
            }
            if let Some(found) = brightest_unless_alike(found) {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    /// The light where `ray` ends.
    fn hit(&self, scene: &LightingScene<'_>, subject: &Subject<'_>, ray: &LightRay) -> Result<Option<Found>, Unlit> {
        let level = scene.level;
        let (start, along) = (ray.point(), ray.vector());
        let center = subject.sphere.center;
        Ok(match scene.meets(subject, ray, || level_hit(level, start, along))? {
            Met::Level => {
                let (outcome, sample) = halo4_sample(level, &self.mappings, &self.sampling, start, along);
                sample.filter(|_| !outcome.failed()).map(|sample| Found { away: distance(sample.position.to_array(), center), sample })
            }
            Met::Dark => None,
            Met::Light { light, share: _, t } => match light {
                ObjectLight::Halo4(light) => {
                    let away = distance(plus_scaled(ray.start, ray.along, t), center);
                    // The instance flag describes this ray's own hit. Here
                    // it hit an object even if that object's own ray hit an instance.
                    light.sample.clone().map(|sample| Found { sample: Halo4Sample { hit_instance: None, disallowed_instance: false, ..sample }, away })
                }
                ObjectLight::None | ObjectLight::Halo1(_) | ObjectLight::Halo2(_) | ObjectLight::Halo3(_) | ObjectLight::Reach(_) => None,
            },
        })
    }

    /// What the air probes around make of a surface's sample: one within
    /// `max(2, 2r)`, or nearer than the closest probe, keeps its lobes and takes
    /// their SH and its peak; else their sample stands in its place.
    fn with_probes(&self, subject: &Subject<'_>, choice: SurfaceChoice) -> (Halo4LightingSource, Halo4Sample, bool) {
        let SurfaceChoice { found: Found { mut sample, away }, disagrees } = choice;
        let (Some(probes), closest) = self.air_probes(subject.center(), BLEND_AIR_PROBE_RADIUS) else {
            return (Halo4LightingSource::SurfaceWithProbeSh, sample, disagrees);
        };
        if away > (2.0 * subject.sphere.radius).max(2.0) && away > closest {
            return (Halo4LightingSource::SurfaceReplacedByProbes, probes, false);
        }
        sample.sh = probes.sh;
        sample.probe_peak = probes.probe_peak;
        sample.pure_air_probe = false;
        (Halo4LightingSource::SurfaceWithProbeSh, sample, disagrees)
    }

    /// The CPU view of ordinary sun occlusion uses rays over the object's
    /// extent in place of the screen query (`0x140C53810`). BSPs with shadow
    /// geometry disabled use the separate baked-light test (`0x140594F60`).
    fn sun_seen(&self, level: &Level, subject: &Subject<'_>, sample: &Halo4Sample) -> Option<f32> {
        /// Past the far side of every level.
        const FAR: f32 = 1000.0;
        const MOST: f32 = 0.75;
        match subject.kind {
            ObjectType::Biped | ObjectType::Vehicle | ObjectType::Giant => {}
            _ => return None,
        }
        let bsp = sample.bsp?;
        let (falls, _) = self.sampling.bsp(bsp)?.lighting.sun?;
        let lightmap = level.bsp(bsp)?.lightmap.as_deref()?;
        if lightmap.flags.iter().any(|flag| flag.eq_ignore_ascii_case("disable shadow geometry")) {
            sample.hit_instance?;
            if subject.sphere.radius > 1.5 {
                return Some(1.0);
            }
            if sample.pure_air_probe || sample.vmf[1][3] == 1.0 {
                return None;
            }
            return self.baked_sun_seen(level, subject, sample, falls);
        }
        let [i, j, k] = scaled(unit_or_up(falls.map(|axis| -axis)), FAR);
        let starts = around_the_middle(subject.sphere.center, subject.sphere.radius);
        let seen = starts.iter().filter(|start| level_hit(level, point_of(**start), RealVector3d { i, j, k }).is_none()).count();
        Some((seen as f32 / starts.len() as f32).min(MOST))
    }

    /// The baked visibility sum (`0x14059577C`, `0x14059580B`): vertex and
    /// probe hits contribute their vMF visibility, and per-pixel instance
    /// hits read green from the original BSP's analytic bitmap at the hit UV.
    fn baked_sun_seen(&self, level: &Level, subject: &Subject<'_>, sample: &Halo4Sample, falls: [f32; 3]) -> Option<f32> {
        let (starts, direction) = baked_sun_rays(subject.sphere, subject.velocity, sample, falls);
        let [i, j, k] = scaled(direction, 15.0 * subject.sphere.radius);
        let ray = RealVector3d { i, j, k };
        let mut seen = sample.vmf[1][3];
        let mut hit_lightmap = false;
        let analytic = self.sampling.bsp(sample.bsp?)?.texels.analytic.as_ref().filter(|bitmap| bitmap.layers == 1);
        for start in starts {
            let (outcome, hit) = halo4_sample(level, &self.mappings, &self.sampling, point_of(start), ray);
            match outcome {
                Halo4SampleOutcome::NoHit => continue,
                Halo4SampleOutcome::Success => {}
                _ => return None,
            }
            let hit = hit?;
            let bsp = hit.bsp?;
            let index = usize::from(hit.hit_instance?);
            let instance = level.bsp(bsp)?.structure.instances.get(index)?;
            let visibility = match instance.lightmapping_policy {
                LightmappingPolicy::PerVertex | LightmappingPolicy::SingleProbe | LightmappingPolicy::PerVertexAo => hit.vmf[1][3],
                LightmappingPolicy::PerPixelShared => {
                    let binding = self.sampling.bsp(bsp)?.lighting.instances.get(index)?;
                    if !binding.has_uvs {
                        return None;
                    }
                    analytic.and_then(|bitmap| bitmap.texel_at(0, hit.lightmap_uv, false)).map_or(0.0, |texel| texel[1])
                }
                _ => return None,
            };
            seen += if visibility.abs() >= 0.0001 { 1.0 } else { visibility };
            hit_lightmap = true;
        }
        hit_lightmap.then_some(seen)
    }

    /// The BSP's authored probe for an object of `kind`: bipeds and vehicles
    /// alone have one.
    fn authored(&self, bsp: Option<BspIndex>, kind: ObjectType) -> Authored {
        let probes = bsp.and_then(|bsp| self.authored.get(&bsp));
        let probe = match kind {
            ObjectType::Biped => probes.and_then(|probes| probes.plain.as_ref()),
            ObjectType::Vehicle => probes.and_then(|probes| probes.vehicles.as_ref().or(probes.plain.as_ref())),
            _ => None,
        };
        probe.map_or(Authored::NONE, Authored::of)
    }

    /// What a draw binds from `sample` (`setup_object_lighting_for_pass`, 2-h4
    /// §2.6).
    fn light_of(&self, source: Halo4LightingSource, sample: Halo4Sample, authored: &Authored) -> Halo4ObjectLight {
        let sun = sample.bsp.and_then(|bsp| self.sampling.bsp(bsp)?.lighting.sun);
        Halo4ObjectLight::of_sample(source, sample, authored, sun.map(|(falls, color)| (falls, scaled(color, authored.factor))))
    }
}

impl GameLighting for Halo4Lighter {
    fn light(&self, scene: &LightingScene<'_>, object: ObjectIndex) -> Result<ObjectLight, Unlit> {
        let Some(subject) = scene.subject(object) else { return Ok(ObjectLight::None) };
        let bound = |light: Halo4ObjectLight| Ok(ObjectLight::Halo4(Arc::new(light)));
        if !self.sampling.any_lightmap() {
            return bound(Halo4ObjectLight::default_lighting(Halo4LightingSource::DefaultLighting));
        }
        let (source, sample, unstable_surface) = self.sampled(scene, &subject)?;
        let Some(mut sample) = sample else {
            let cleared = Halo4Sample::cleared(subject.center());
            return bound(Halo4ObjectLight { vmf: cleared.vmf, sample: Some(cleared), ..Halo4ObjectLight::default_lighting(source) });
        };
        // `DoesUseAccurateSunBehavior` (M `0x1404EFB30`), Sapien `0x1405999BB`.
        if let Some(seen) = self.sun_seen(scene.level, &subject, &sample) {
            sample.sun_visibility = Some(seen);
        }
        if !sample.pure_air_probe {
            sample.sh = remove_hemisphere_from_sh(&sample.sh, sample.normal);
        }
        let blends = scene.rules.authored_probe && !subject.flags.own_lightprobe;
        let authored = if blends { self.authored(sample.bsp, subject.kind) } else { Authored::NONE };
        let mut light = self.light_of(source, sample, &authored);
        light.unstable_surface = unstable_surface;
        bound(light)
    }

    /// Its root's light. A weapon with a light probe of its own takes the root's
    /// sample without what the authored probe adds for the one who holds it.
    fn child(&self, scene: &LightingScene<'_>, object: ObjectIndex, root_light: &ObjectLight) -> ObjectLight {
        let own_probe = scene.objects.definition_of(object).is_some_and(|definition| definition.lighting.own_lightprobe);
        match root_light {
            ObjectLight::Halo4(light) if own_probe && light.source != Halo4LightingSource::None => match light.sample.clone() {
                Some(sample) => ObjectLight::Halo4(Arc::new(self.light_of(Halo4LightingSource::Parent, sample, &Authored::NONE))),
                None => root_light.clone(),
            },
            ObjectLight::None | ObjectLight::Halo1(_) | ObjectLight::Halo2(_) | ObjectLight::Halo3(_) | ObjectLight::Reach(_) | ObjectLight::Halo4(_) => root_light.clone(),
        }
    }

    /// The light of an effect that hangs on no object
    /// (`effect_lightprobe_update_from_effect`, X `0x82A65A48`): the surface
    /// below the raised point, on anything but a full success the air probes
    /// around it. Sapien `0x14059B4B0` sends a failed surface sample to
    /// `0x140599D90`, which returns on an air-probe miss before clearing the
    /// destination, so a surface sample already there stays.
    fn point(&self, level: &Level, at: [f32; 3]) -> SurroundingLight {
        let start = point_of(plus(at, [0.0, 0.0, POINT_RAISE]));
        let (outcome, surface) = halo4_sample(level, &self.mappings, &self.sampling, start, RealVector3d { i: 0.0, j: 0.0, k: -1.0 });
        let sample = match outcome {
            Halo4SampleOutcome::Success if surface.is_some() => surface,
            _ => self.air_probes(start, POINT_AIR_PROBE_RADIUS).0.or(surface),
        };
        point_light(sample.as_ref())
    }

    /// An effect that is `lightprobe only sample airprobes` never samples the
    /// lightmap: Sapien 0x1409B8622 reads bit 11 of its flags and samples the
    /// air probes alone, in the same radius, from the same raised point
    /// (0x1409B8825 and 0x1409B890D call 0x140599D90 in place of 0x14059B4B0;
    /// Halo 2 Anniversary 0x1409B6C02 → 0x140597D40). A miss leaves the
    /// probe as it was, which for one never sampled is the default sample.
    fn air_point(&self, _level: &Level, at: [f32; 3]) -> SurroundingLight {
        let start = point_of(plus(at, [0.0, 0.0, POINT_RAISE]));
        point_light(self.air_probes(start, POINT_AIR_PROBE_RADIUS).0.as_ref())
    }
}

/// What an effect's lightprobe keeps of `sample` (none: the default sample).
fn point_light(sample: Option<&Halo4Sample>) -> SurroundingLight {
    let rows = effect_lighting_constants(sample);
    let [_, _, _, [r, g, b, _]] = rows;
    let mut probe = [[0.0; 4]; 10];
    probe[..4].copy_from_slice(&rows);
    // `s_lightmap_sample::get_intensity` (Sapien 0x140C52360) reads the
    // dual vMF, not this ambient: the two differ for a pure air-probe sample.
    let intensity = Some(effect_probe_intensity(sample));
    let color = Some(effect_probe_color(sample));
    SurroundingLight { diffuse: sample.map_or([0.0; 3], |sample| sample.albedo), ambient: [r, g, b], probe, intensity, color }
}

/// What the rays of `subject` depend on.
fn plan(scene: &LightingScene<'_>, subject: &Subject<'_>) -> RayPlan {
    RayPlan {
        kind: subject.kind,
        center: subject.sphere.center,
        radius: subject.sphere.radius,
        up: subject.up(),
        dead: subject.dead,
        flying: subject.flying,
        ceiling: scene.rules.ceiling_ray && subject.flags.always_on_ceiling,
        big_from_center: true,
        behind: 0.0,
    }
}

/// The probe a placement's `light airprobe name` resolves to (`object_new`, M
/// `0x140E5B4A0`): the nearest of that name over every BSP.
fn named_probe<'a>(probes: &'a [Halo4AirProbe], name: &str, at: RealPoint3d) -> Option<&'a Halo4AirProbe> {
    probes.iter().filter(|probe| probe.name == name).min_by(|a, b| a.position.distance_to(at).total_cmp(&b.position.distance_to(at)))
}

/// Three points a twentieth of the radius from the middle: along the object's
/// forward laid level, and a third of a turn to either side of it.
fn around(transform: &[f32; 12], radius: f32) -> [[f32; 3]; 3] {
    let [x, y, ..] = *transform;
    let level = length([x, y, 0.0]);
    // One that looks straight up or down has no level forward.
    let [x, y] = if level > 0.0001 { [x / level, y / level] } else { [1.0, 0.0] };
    [0.0f32, 120.0, 240.0].map(|turned| {
        let (sin, cos) = turned.to_radians().sin_cos();
        scaled([x * cos - y * sin, x * sin + y * cos, 0.0], 0.05 * radius)
    })
}

/// Fourteen points over an object: the corners and the middles of the sides of
/// a box half as wide as its sphere.
fn around_the_middle(center: [f32; 3], radius: f32) -> [[f32; 3]; 14] {
    let half = radius * 0.5;
    std::array::from_fn(|at| {
        let offset: [f32; 3] = match at {
            0..6 => std::array::from_fn(|axis| if axis == at / 2 { [half, -half][at % 2] } else { 0.0 }),
            corner => std::array::from_fn(|axis| if ((corner - 6) >> axis) & 1 == 0 { half } else { -half }),
        };
        plus(center, offset)
    })
}

/// The disabled-shadow-geometry ray batch (Sapien `0x140594F60`): ten
/// starts across two heights including the motion offsets, and four starts
/// projected onto the sampled plane along the dominant lobe.
fn baked_sun_rays(sphere: BoundingSphere, motion: [f32; 3], sample: &Halo4Sample, falls: [f32; 3]) -> ([[f32; 3]; 14], [f32; 3]) {
    const DOWN: [f32; 3] = [0.0, 0.0, -1.0];
    let top = plus(sphere.center, [0.0, 0.0, sphere.radius]);
    let across = unit_or_unchanged([falls[1], -falls[0], 0.0]);
    let forward = unit_or_unchanged([motion[0], motion[1], 0.0]);
    let against = dot(unit_or_unchanged([falls[0], falls[1], 0.0]), forward);
    let direction = if against < -0.5 { plus_scaled(falls, minus(DOWN, falls), -against - 0.5) } else { falls };
    let (dominant, _) = weighted_lobes(sample);
    let projection = if dominant[2].abs() < 0.0001 { DOWN } else { dominant };
    let starts = std::array::from_fn(|at| {
        if at < 10 {
            let raised = plus_scaled(top, DOWN, sphere.radius * 0.5 * (at / 5) as f32);
            match at % 5 {
                0 => plus_scaled(raised, across, -sphere.radius),
                1 => raised,
                2 => plus_scaled(raised, across, sphere.radius),
                3 => plus_scaled(raised, forward, 2.0 * sphere.radius),
                _ => plus_scaled(raised, forward, 2.0 * sphere.radius * length(motion)),
            }
        } else {
            let raised = plus_scaled(top, DOWN, sphere.radius * 0.5 * (at - 10) as f32);
            let t = (sample.position.z - raised[2]) / projection[2];
            let projected = plus_scaled(raised, projection, t);
            plus_scaled(projected, direction, -0.1)
        }
    });
    (starts, direction)
}

/// Which of the samples around an object lights it (Sapien `0x140598BD0`): the
/// first where all are alike, that is within 0.99 of its direction, 15 hundredths
/// of the strongest and a tenth of its visibility; else the strongest. The game
/// also takes the strongest where one stands on an instance with flag 13.
fn brightest_unless_alike(mut found: Vec<Found>) -> Option<SurfaceChoice> {
    let lights: Vec<([f32; 3], f32)> = found.iter().map(|found| dominant(&found.sample)).collect();
    let (direction, _) = *lights.first()?;
    let visibility = |at: usize| found[at].sample.vmf[1][3];
    // Sapien starts with the primary ray, then only unflagged alternatives
    // can displace it (0x140599770).
    let strongest = (1..lights.len()).fold(0, |best, at| {
        if !found[at].sample.disallowed_instance && lights[at].1 > lights[best].1 { at } else { best }
    });
    let maximum = lights[strongest].1;
    let alike = lights.len() == 1 || maximum <= 0.0 || lights.iter().enumerate().all(|(at, (other, strength))| {
        !found[at].sample.disallowed_instance && dot(direction, *other) >= 0.99
            && ((maximum - *strength) / maximum).abs() <= 0.15 && (visibility(at) - visibility(0)).abs() <= 0.1
    });
    Some(SurfaceChoice { found: found.swap_remove(if alike { 0 } else { strongest }), disagrees: !alike })
}

/// Where most of a sample's light comes from, and how strong it is. Sapien
/// `0x140C518D0` sums the two vMF lobes weighted by their Rec. 601 luminance,
/// which it also returns as the strength of the sample.
fn dominant(sample: &Halo4Sample) -> ([f32; 3], f32) {
    let (sum, strength) = weighted_lobes(sample);
    (unit_or_unchanged(sum), strength)
}

fn weighted_lobes(sample: &Halo4Sample) -> ([f32; 3], f32) {
    let [first_axis, first_color, second_axis, second_color] = sample.vmf;
    let (first, second) = (rgb_brightness_halo1(xyz(first_color)), rgb_brightness_halo1(xyz(second_color)));
    let sum = plus_scaled(scaled(xyz(first_axis), first), xyz(second_axis), second);
    (sum, first + second)
}

/// `ps_model_sh_lighting[8]` as `c_lighting_interface::SetLightmapSHConstants`
/// fills it (X `0x82A7EEB0` → `GetLightmapSHConstants` X `0x82AB99C8`; M
/// `0x1408C38F0` → `0x1408C2EB0`, the same packing, both read): per channel
/// c = R, G, B rows 0–2 `(−fC1·c3, −fC1·c1, fC1·c2, fC0·c0 − fC3·c6)`, rows
/// 3–5 `(fC2·c4, −fC2·c5, 3fC3·c6, −fC2·c7)`, row 6 `(fC2/2·R8, fC2/2·G8,
/// fC2/2·B8, 1)`; row 7 `(−normal, confidence ≠ 1)`, with no normal `(0, 0,
/// −1, ·)`. `sh` is the sample's SH already scaled by the confidence.
pub fn halo4_pack_sh_constants(sh: &Sh27, normal: Option<[f32; 3]>, confidence: f32) -> [[f32; 4]; 8] {
    let (c0, c1, c2, c3) = (fc0(), fc1(), fc2(), fc3());
    let mut out = [[0.0f32; 4]; 8];
    for ch in 0..3 {
        let s = &sh[ch];
        out[ch] = [-c1 * s[3], -c1 * s[1], c1 * s[2], c0 * s[0] - c3 * s[6]];
        out[3 + ch] = [c2 * s[4], -c2 * s[5], 3.0 * c3 * s[6], -c2 * s[7]];
    }
    out[6] = [0.5 * c2 * sh[0][8], 0.5 * c2 * sh[1][8], 0.5 * c2 * sh[2][8], 1.0];
    let n = normal.map_or([0.0, 0.0, -1.0], |n| [-n[0], -n[1], -n[2]]);
    out[7] = [n[0], n[1], n[2], if confidence == 1.0 { 0.0 } else { 1.0 }];
    out
}

impl Halo4ObjectLight {
    /// This light's `ps_model_sh_lighting[8]` ([`halo4_pack_sh_constants`]
    /// with the sample normal; `sh_normal` holds −normal already).
    pub fn sh_constants(&self) -> [[f32; 4]; 8] {
        let normal = self.sample.as_ref().map(|s| s.normal);
        halo4_pack_sh_constants(&self.sh, normal, self.confidence)
    }
}

// ---------------------------------------------------------------------------
// Halo 4's default lighting around an object with no level: the cleared probe,
// Light Follows Camera's turned lobes and the self-illumination scale. The lobes
// are `scenario_lightmap_halo4::DEFAULT_LIGHTING`
// (`s_dual_vmf_basis::SetDefaultLighting`, X360 0x82A3CF50, MCC
// `sub_1408E6B70`).

/// `real_rgb_lightprobe::clear` then `SetLightmapSHConstants(probe, NULL, 0)`
/// (X360 0x82A7EEB0): a cleared quadratic probe, and `[7].w` = 1 because its
/// confidence is not.
pub fn default_sh() -> Vec<[f32; 4]> {
    let mut sh = vec![[0.0; 4]; 8];
    sh[7] = [0.0, 0.0, -1.0, 1.0];
    sh
}

/// The preview camera fx's `self_illum_preferred` (+1.5) and
/// `self_illum_scale` "exposure change" (0): self-illumination, and the
/// hologram composite, hold +1.5 stops whatever the scene's exposure.
pub const SELF_ILLUM_PREFERRED: f32 = 1.5;

pub const SELF_ILLUM_CHANGE: f32 = 0.0;

/// `get_illum_render_scale` (X360 0x829A1D50): `2^(v87 - stops)`, with
/// `update` (0x83A963A0) leaving `v87 = (stops - preferred) · change +
/// preferred`. Self-illumination, and the hologram composite, follow the
/// scene's exposure only by `change`.
pub fn h4_illum_scale(stops: f32) -> f32 {
    let illum_stops = (stops - SELF_ILLUM_PREFERRED) * SELF_ILLUM_CHANGE + SELF_ILLUM_PREFERRED;
    (illum_stops - stops).exp2()
}

/// Light Follows Camera, the preview's own: the default lobes turned as one,
/// by the shortest rotation that takes straight up to halfway between up and
/// `to_camera` (unit, from the object toward the eye). The bright lobe then
/// comes from above the viewer's shoulder and the dim one from opposite it;
/// their colors and the energy stay the game's. Halo 4's lobes are both
/// vertical, so the turn about the vertical that Halo 3 and Reach use would
/// change nothing.
pub fn h4_turned_vmf(to_camera: [f32; 3]) -> [[f32; 4]; 4] {
    let up = [0.0, 0.0, 1.0];
    let half = [to_camera[0], to_camera[1], to_camera[2] + 1.0];
    let length = (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt();
    // Looking straight up from below leaves nothing to lean toward.
    if length < 1e-4 {
        return DEFAULT_LIGHTING;
    }
    let target = half.map(|axis| axis / length);
    // Rodrigues' rotation from `up` to `target`.
    let cos = target[2];
    let axis = [
        up[1] * target[2] - up[2] * target[1],
        up[2] * target[0] - up[0] * target[2],
        0.0,
    ];
    let turn = |v: [f32; 4]| -> [f32; 4] {
        let k = axis;
        let cross = [
            k[1] * v[2] - k[2] * v[1],
            k[2] * v[0] - k[0] * v[2],
            k[0] * v[1] - k[1] * v[0],
        ];
        let dot = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
        let factor = if cos > -1.0 + 1e-6 {
            1.0 / (1.0 + cos)
        } else {
            0.0
        };
        let rotated: [f32; 3] =
            std::array::from_fn(|i| v[i] * cos + cross[i] + k[i] * dot * factor);
        [rotated[0], rotated[1], rotated[2], v[3]]
    };
    let mut lobes = DEFAULT_LIGHTING;
    lobes[0] = turn(lobes[0]);
    lobes[2] = turn(lobes[2]);
    lobes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::game_rules::GameRules;
    use crate::geometry::geometry_sampling_halo4::sh_evaluate;
    use blam_tags::game::GameId;

    #[test]
    fn sample_strength_uses_the_two_vmf_lobes() {
        let mut sample = Halo4Sample::cleared(point_of([0.0; 3]));
        sample.vmf = [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0]];
        sample.analytic = Some(Halo4AnalyticLight { vector: [0.0, 0.0, 1.0], colour: [10.0; 3], is_sun: true, index: 0xFFFF, definition: None });
        let (direction, strength) = dominant(&sample);
        assert!((direction[0] + 1.0).abs() < 1e-6);
        assert_eq!([direction[1], direction[2]], [0.0; 2]);
        assert!((strength - 0.886).abs() < 1e-6);
    }

    /// One authored light's SH is `XMSHEvalDirection` along its angles ×
    /// intensity × color: front-back 0 points along +x (the band-1 x term
    /// alone, `−0.4886`), front-back 90 at direction 0 along −z; a black
    /// light adds nothing (the control).
    #[test]
    fn an_authored_light_adds_its_direction_times_its_color() {
        let sh = authored_light_sh(30.0, 0.0, [1.0, 0.5, 0.0], 2.0);
        assert!((sh[0][0] - 0.282_094_8 * 2.0).abs() < 1e-6);
        assert!((sh[0][3] + 0.488_602_52 * 2.0).abs() < 1e-5 && sh[0][1].abs() < 1e-6 && sh[0][2].abs() < 1e-6);
        assert!((sh[1][3] - sh[0][3] * 0.5).abs() < 1e-6);
        assert!(sh[2].iter().all(|v| *v == 0.0));
        let down = authored_light_sh(0.0, 90.0, [1.0; 3], 1.0);
        assert!((down[0][2] + 0.488_602_52).abs() < 1e-5, "{:?}", down[0]);
        assert!(authored_light_sh(45.0, 45.0, [0.0; 3], 10.0).iter().flatten().all(|v| *v == 0.0));
    }

    #[test]
    fn the_packed_rows_evaluate_as_the_sh() {
        let sh: Sh27 = std::array::from_fn(|c| std::array::from_fn(|k| 0.1 * (k as f32 + 1.0) * (c as f32 + 1.0) - 0.3));
        let rows = halo4_pack_sh_constants(&sh, Some([0.0, 0.0, 1.0]), 0.5);
        // The shader's sum: dot(row_c, (n, 1)) + quadratic terms + row 6.
        let n = [0.36f32, -0.48, 0.8];
        let eval = |r: &[[f32; 4]; 8], c: usize| {
            let (x, y, z) = (n[0], n[1], n[2]);
            let lin = r[c][0] * x + r[c][1] * y + r[c][2] * z + r[c][3];
            let q = r[3 + c][0] * x * y + r[3 + c][1] * y * z + r[3 + c][2] * z * z + r[3 + c][3] * z * x;
            lin + q + r[6][c] * (x * x - y * y)
        };
        let want = sh_evaluate(&sh, n);
        for c in 0..3 {
            assert!((eval(&rows, c) - want[c]).abs() < 1e-5, "channel {c}");
        }
        assert_eq!(rows[7], [0.0, 0.0, -1.0, 1.0]);
        assert_eq!(rows[6][3], 1.0);
        assert_eq!(halo4_pack_sh_constants(&sh, None, 1.0)[7], [0.0, 0.0, -1.0, 0.0]);
        // Control: rows 0–2 with x and y swapped (c1 ↔ c3) must disagree.
        let mut permuted = rows;
        for c in 0..3 {
            permuted[c].swap(0, 1);
        }
        assert!((0..3).any(|c| (eval(&permuted, c) - want[c]).abs() > 1e-3));
    }

    /// A surface's sample: one lobe from `toward` in white, a dim one from
    /// above, `visibility` of the sun.
    fn surface(toward: [f32; 3], strength: f32, visibility: f32) -> Halo4Sample {
        let [x, y, z] = toward;
        Halo4Sample {
            vmf: [[x, y, z, 0.8], [strength, strength, strength, visibility], [0.0, 0.0, 1.0, 0.5], [0.1, 0.1, 0.1, 0.3]],
            bsp: Some(2),
            valid: true,
            surface_energy: strength,
            probe_peak: 2.0 * strength,
            sun_visibility: Some(visibility),
            sh: [[0.3; 9]; 3],
            ..Halo4Sample::cleared(RealPoint3d { x: 0.0, y: 0.0, z: 0.0 })
        }
    }

    /// The rays of both games: from the middle itself, a ceiling's up, a dead
    /// biped's down the world first, a big vehicle's from near its middle.
    #[test]
    fn rays_start_at_the_middle_of_the_sphere() {
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            let rules = GameRules::of(Some(game)).objects.lighting;
            let plan = |kind| RayPlan {
                kind,
                center: [1.0, 2.0, 3.0],
                radius: 3.0,
                up: [0.0, 0.0, 1.0],
                dead: false,
                flying: false,
                ceiling: false,
                big_from_center: true,
                behind: 0.0,
            };
            assert_eq!(plan(ObjectType::Scenery).rays(&rules)[0].start, [1.0, 2.0, 3.0]);
            assert!((plan(ObjectType::Vehicle).rays(&rules)[0].start[2] - 3.3).abs() < 1e-5);
            let ceiling = RayPlan { ceiling: true, ..plan(ObjectType::Crate) }.rays(&rules);
            assert!(ceiling.len() == 1 && ceiling[0].along[2] > 0.0);
            let dead = RayPlan { dead: true, up: [1.0, 0.0, 0.0], ..plan(ObjectType::Biped) }.rays(&rules);
            assert_eq!(dead[0].along, [0.0, 0.0, -30.0]);
        }
    }

    /// Three spots around the object, a third of a turn apart and level, also
    /// where it leans.
    #[test]
    fn the_spots_around_an_object_are_level_and_even() {
        let leaning = [0.0, 0.6, 0.8, -1.0, 0.0, 0.0, 0.0, -0.8, 0.6, 5.0, 5.0, 5.0];
        let spots = around(&leaning, 2.0);
        assert!((spots[0][1] - 0.1).abs() < 1e-6 && spots[0][0].abs() < 1e-6, "{spots:?}");
        assert!(spots.iter().all(|spot| spot[2] == 0.0 && (length(*spot) - 0.1).abs() < 1e-6));
        assert!(length(spots.iter().fold([0.0; 3], |sum, spot| plus(sum, *spot))) < 1e-6);
        assert!((length(around(&[0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 2.0)[0]) - 0.1).abs() < 1e-6, "looking up");
    }

    /// The fourteen starts lie in the sphere, no two at one place.
    #[test]
    fn the_rays_to_the_sun_cover_the_object() {
        let starts = around_the_middle([4.0, 0.0, 0.0], 2.0);
        for (at, start) in starts.iter().enumerate() {
            let away = distance(*start, [4.0, 0.0, 0.0]);
            assert!((1.0..=1.75).contains(&away), "{at}: {start:?}");
            assert!(starts[..at].iter().all(|other| distance(*start, *other) > 0.5), "{at}: {start:?}");
        }
    }

    /// At the edge of a baked shadow the brightest of the four spots counts;
    /// where all are alike it is the object's own.
    #[test]
    fn the_brightest_spot_lights_a_biped_at_a_shadows_edge() {
        let up = [0.0, 0.0, 1.0];
        let picked = |samples: &[Halo4Sample]| {
            let found = samples.iter().enumerate().map(|(at, sample)| Found { sample: sample.clone(), away: at as f32 }).collect();
            brightest_unless_alike(found).map(|choice| choice.found.away)
        };
        let lit = surface(up, 1.0, 0.9);
        assert_eq!(picked(&[surface(up, 0.98, 0.9), lit.clone(), lit.clone()]), Some(0.0));
        assert_eq!(picked(&[surface(up, 0.2, 0.9), surface(up, 0.9, 0.9), lit.clone()]), Some(2.0), "darker");
        assert_eq!(picked(&[surface(up, 0.98, 0.2), lit.clone()]), Some(1.0), "in the sun's shadow");
        assert_eq!(picked(&[surface([1.0, 0.0, 0.0], 0.98, 0.9), lit]), Some(1.0), "lit from another side");
        assert_eq!(picked(&[]), None);
    }

    #[test]
    fn a_flagged_alternate_cannot_displace_the_primary_sample() {
        let up = [0.0, 0.0, 1.0];
        let mut flagged = surface(up, 2.0, 1.0);
        flagged.disallowed_instance = true;
        let choice = brightest_unless_alike(vec![
            Found { sample: surface(up, 0.99, 0.9), away: 0.0 },
            Found { sample: flagged, away: 1.0 },
            Found { sample: surface(up, 1.0, 0.9), away: 2.0 },
        ]).expect("a surface");
        assert!(choice.disagrees);
        assert_eq!(choice.found.away, 2.0);
    }

    #[test]
    fn unstable_resampling_retains_cached_surface_but_can_change_the_probe() {
        let up = [0.0, 0.0, 1.0];
        let from = surface(up, 0.2, 0.1);
        let to = Halo4Sample { sh: [[2.0; 9]; 3], bsp: Some(3), ..surface([1.0, 0.0, 0.0], 2.0, 0.9) };
        let bind = |sample| Halo4ObjectLight::of_sample(Halo4LightingSource::SurfaceWithProbeSh, sample, &Authored::NONE, None);
        let shown = bind(from.clone());
        let sampled = Halo4ObjectLight { unstable_surface: true, ..bind(to) };
        let next = shown.toward(&sampled, 0.35).and_then(|light| light.sample).expect("the air probe changes the light");
        assert_eq!((next.vmf, next.bsp, next.normal, next.surface_energy), (from.vmf, from.bsp, from.normal, from.surface_energy));
        assert!(next.sh[0][0] > from.sh[0][0]);
    }

    #[test]
    fn baked_sun_rays_include_motion_and_projected_starts() {
        let sphere = BoundingSphere { center: [0.0, 0.0, 2.0], radius: 1.0 };
        let sample = surface([0.0, 0.0, -1.0], 1.0, 0.5);
        let (starts, direction) = baked_sun_rays(sphere, [0.25, 0.0, 0.0], &sample, [0.0, 0.0, -1.0]);
        assert_eq!(direction, [0.0, 0.0, -1.0]);
        assert_eq!(starts[3], [2.0, 0.0, 3.0]);
        assert_eq!(starts[4], [0.5, 0.0, 3.0]);
        assert_eq!(starts[8], [2.0, 0.0, 2.5]);
        assert!(starts[10..].iter().all(|&start| distance(start, [0.0, 0.0, 0.1]) < 1e-6));
    }

    /// The authored probe adds its own SH and scales the level's part, the lobes
    /// and the lights; it can be told from the bound light again.
    #[test]
    fn an_authored_probe_scales_and_adds() {
        let probe = AuthoredProbe { authored_scale: 1.5, generated_scale: 0.5, sh: [[0.2; 9]; 3], camera_space: false, minimum_direct: 0.3 };
        let lamp = Halo4AnalyticLight { vector: [1.0, 2.0, 3.0], colour: [4.0, 2.0, 1.0], is_sun: false, index: 3, definition: Some(1) };
        let sample = Halo4Sample { analytic: Some(lamp), ..surface([0.0, 0.0, 1.0], 1.0, 0.9) };
        let light = Halo4ObjectLight::of_sample(Halo4LightingSource::SurfaceWithProbeSh, sample.clone(), &Authored::of(&probe), None);
        assert_eq!(light.confidence, 0.5);
        assert!((light.sh[1][4] - (0.3 + 0.3 * 0.5 * 0.5)).abs() < 1e-6, "{:?}", light.sh[1]);
        assert_eq!((light.vmf[1], light.vmf[0]), ([0.5, 0.5, 0.5, 0.9], sample.vmf[0]));
        assert_eq!(light.analytic.map(|light| light.colour), Some([2.0, 1.0, 0.5]));
        let told = light.authored(&sample);
        assert!((told.factor - 0.5).abs() < 1e-6 && (told.added[2][8] - 0.3).abs() < 1e-6, "{told:?}");
        let plain = Halo4ObjectLight::of_sample(Halo4LightingSource::SurfaceWithProbeSh, sample.clone(), &Authored::NONE, None);
        assert_eq!((plain.vmf, plain.analytic), (sample.vmf, sample.analytic), "control: without one the sample's own");
    }

    /// The shown light walks to its sample and then stands still, whichever way
    /// round its lobes are; another kind of light comes at once.
    #[test]
    fn a_light_reaches_its_sample() {
        let sun = Halo4AnalyticLight { vector: [0.0, 0.6, 0.8], colour: [2.0; 3], is_sun: true, index: 0xFFFF, definition: None };
        let bound = |sample: Halo4Sample| Halo4ObjectLight::of_sample(Halo4LightingSource::SurfaceWithProbeSh, sample, &Authored::NONE, None);
        let sampled = bound(Halo4Sample { analytic: Some(sun), ..surface([0.0, 0.6, 0.8], 1.2, 0.7) });
        let mut shown = bound(Halo4Sample { sh: [[0.0; 9]; 3], ..surface([1.0, 0.0, 0.0], 0.2, 0.0) });
        let mut steps = 0;
        while let Some(next) = shown.toward(&sampled, 0.35) {
            assert_eq!(next.sample.as_ref().and_then(|sample| sample.analytic).map(|light| light.is_sun), Some(true));
            shown = next;
            steps += 1;
            assert!(steps < 500, "it never arrives");
        }
        assert!(steps > 5, "{steps}");
        assert!((shown.vmf[1][0] - 1.2).abs() < 0.06, "{:?}", shown.vmf);
        assert!(sampled.toward(&sampled, 0.35).is_none());

        let mut swapped = sampled.clone();
        if let Some(sample) = &mut swapped.sample {
            sample.vmf = [sample.vmf[2], sample.vmf[3], sample.vmf[0], sample.vmf[1]];
        }
        let settled = swapped.toward(&sampled, 0.35);
        assert!(settled.is_none(), "the same two lobes in the other order: {settled:?}");
    }

    /// An object opened alone binds the default lobes and the cleared probe of
    /// [`default_sh`].
    #[test]
    fn a_studio_light_is_the_default_lighting() {
        let light = studio_light();
        assert_eq!(light.vmf, DEFAULT_LIGHTING);
        let (rows, cleared) = (light.sh_constants(), default_sh());
        assert_eq!(rows[..6], cleared[..6]);
        assert_eq!((rows[6][..3].to_vec(), rows[7]), (vec![0.0; 3], cleared[7]));
        assert!(light.toward(&light.clone(), 0.5).is_none());
    }

    /// Nothing lit by default loses its lobes to the gate in the last row's `w`.
    #[test]
    fn a_level_without_lightmaps_has_the_default_lobes() {
        let light = Halo4ObjectLight::default_lighting(Halo4LightingSource::DefaultLighting);
        assert_eq!((light.vmf, light.sh, light.sun), (DEFAULT_LIGHTING, [[0.0; 9]; 3], None));
        assert_eq!(light.sh_constants()[7], [0.0, 0.0, -1.0, 1.0]);
    }

    /// The game fills a rig nobody set; one number set and the others stay.
    #[test]
    fn a_rig_without_scales_takes_whole_ones() {
        assert_eq!(whole_when_unset([0.0; 3]), [1.0; 3]);
        assert_eq!(whole_when_unset([0.0, 0.4, 0.0]), [0.0, 0.4, 0.0]);
    }
}

/// The light a white surface takes from the default lobes: `VMFDiffuse` for
/// a probe with a white shadow mask, before exposure.
#[cfg(test)]
fn default_irradiance(normal: [f32; 3]) -> [f32; 3] {
    let sh7 = default_sh()[7][3];
    let linear = |lobe: [f32; 4], color: [f32; 4]| {
        let dot = 0.325_735 * (lobe[0] * normal[0] + lobe[1] * normal[1] + lobe[2] * normal[2])
            + 0.282_094_8 * lobe[3];
        let scale = (dot * sh7).clamp(0.0, 1.0);
        [color[0] * scale, color[1] * scale, color[2] * scale]
    };
    let [direct, indirect] = [
        linear(DEFAULT_LIGHTING[0], DEFAULT_LIGHTING[1]),
        linear(DEFAULT_LIGHTING[2], DEFAULT_LIGHTING[3]),
    ];
    std::array::from_fn(|channel| direct[channel] + indirect[channel])
}

#[cfg(test)]
mod default_lighting_tests {
    use super::*;
    use blam_tags::game::GameId;

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-3)
    }

    /// `lighting.md`'s figures: lit from straight above, a little from below.
    #[test]
    fn the_default_lobes_light_from_above() {
        assert!(
            close(
                default_irradiance([0.0, 0.0, 1.0]),
                [1.0618, 1.0618, 1.0618]
            ),
            "{:?}",
            default_irradiance([0.0, 0.0, 1.0])
        );
        assert!(
            close(
                default_irradiance([0.0, 0.0, -1.0]),
                [0.3170, 0.2853, 0.2853]
            ),
            "{:?}",
            default_irradiance([0.0, 0.0, -1.0])
        );
        assert!(
            close(
                default_irradiance([1.0, 0.0, 0.0]),
                [0.1410, 0.1354, 0.1354]
            ),
            "{:?}",
            default_irradiance([1.0, 0.0, 0.0])
        );
        // Not Reach's: its default probe lights the side far more.
        assert!(default_irradiance([1.0, 0.0, 0.0])[0] < 0.2);
    }

    #[test]
    fn following_the_camera_leans_the_light_toward_it_and_keeps_its_strength() {
        let length = |v: [f32; 4]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        // A camera off to +x, level with the object.
        let turned = h4_turned_vmf([1.0, 0.0, 0.0]);
        let half = std::f32::consts::FRAC_1_SQRT_2;
        assert!(
            (turned[0][0] - half).abs() < 1e-5 && (turned[0][2] - half).abs() < 1e-5,
            "{:?}",
            turned[0]
        );
        assert!((length(turned[0]) - 1.0).abs() < 1e-5);
        assert!(
            (length(turned[2]) - 0.8).abs() < 1e-5,
            "the dim lobe keeps its size"
        );
        assert!(
            turned[2][0] < 0.0 && turned[2][2] < 0.0,
            "and turns opposite: {:?}",
            turned[2]
        );
        assert_eq!(turned[1], DEFAULT_LIGHTING[1]);
        assert_eq!(turned[3], DEFAULT_LIGHTING[3]);
        // From straight above there is nothing to turn.
        let above = h4_turned_vmf([0.0, 0.0, 1.0]);
        assert!(
            above
                .iter()
                .zip(DEFAULT_LIGHTING)
                .all(|(a, b)| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-6))
        );
        // Whatever faces the camera now takes more light than it did.
        let facing = |lobes: &[[f32; 4]; 4]| 0.325_735 * lobes[0][0] + 0.282_094_8 * lobes[0][3];
        assert!(facing(&turned) > facing(&DEFAULT_LIGHTING));
    }

    /// With no exposure change, self-illumination holds its preferred stops
    /// whatever the scene's: its scale takes back what `2^stops` adds.
    #[test]
    fn self_illumination_holds_its_preferred_exposure() {
        for stops in [-2.0f32, 0.0, 1.0, 2.0] {
            let self_illum = h4_illum_scale(stops) * stops.exp2();
            assert!((self_illum - 1.5f32.exp2()).abs() < 1e-5, "{stops}: {self_illum}");
        }
        assert!(
            h4_illum_scale(2.0) < h4_illum_scale(0.0),
            "it takes back what the scene's exposure adds"
        );
    }

    /// With the Halo 4 kit: `ca_gore_valley` places its objects and its sky,
    /// and the objects take the samples of the level's lightmap: some are lit
    /// by a sample rather than the default light. The control: the same level
    /// with no lightmap lights every object by the default. (Ported from Baboon
    /// `next/level/halo4_compose.rs`, whose material and sky draw stay with the
    /// host.)
    #[test]
    fn gore_valley_places_lit_objects_and_its_sky() {
        use std::sync::Arc;

        use crate::animations::clip_poses::ObjectClips;
        use crate::objects::object_placement::{CreationOptions, ObjectOrigin};
        use crate::objects::object_states::{ObjectLight, ObjectStates};
        use crate::render::render_objects_static_lighting::ObjectLighter;
        use crate::scenario::scenario_zone_state::{LevelInputs, LoadedLevel};
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::Halo4) else { return };
        let tags = kit.tags();
        let scenario = "levels\\multi\\ca_gore_valley\\ca_gore_valley";
        let inputs = LevelInputs { scenario, selection: None, creation: CreationOptions::default(), previous: None, threads: 4 };
        let loaded = LoadedLevel::load(&tags, &inputs).unwrap_or_else(|error| panic!("{scenario}: {error}"));
        let objects = &loaded.objects;
        let skies = objects.iter().filter(|(_, object)| matches!(object.origin, ObjectOrigin::Sky { .. })).count();
        let sampled = |lighter: &ObjectLighter| -> usize {
            let mut states = ObjectStates::new(Arc::clone(objects), &ObjectClips::new(&tags));
            lighter.light_all(&mut states);
            objects
                .iter()
                .filter(|(index, object)| object.parent.is_none() && matches!(&states.row(*index).light, ObjectLight::Halo4(light) if light.sample.is_some()))
                .count()
        };
        let lit = sampled(&loaded.lighter);
        eprintln!("ca_gore_valley: {} objects, {skies} skies, {lit} roots lit by a sample", objects.objects.len());
        assert!(!objects.objects.is_empty(), "no object placed");
        assert!(skies > 0, "the sky did not place");
        assert!(lit > 0, "every object took the default light: the samples did not reach the objects");
        // A sky has no light of its own: it draws with the default lobes, which
        // the game's lighting update leaves it (Sapien 0x140BD6120).
        let mut states = ObjectStates::new(Arc::clone(objects), &ObjectClips::new(&tags));
        loaded.lighter.light_all(&mut states);
        for (index, _) in objects.iter().filter(|(_, object)| matches!(object.origin, ObjectOrigin::Sky { .. })) {
            assert!(matches!(states.row(index).light, ObjectLight::None));
        }
        let mut dark = loaded.level.clone();
        for bsp in &mut dark.bsps {
            Arc::make_mut(bsp).lightmap = None;
        }
        let unlit = ObjectLighter::new(&dark, Arc::clone(&dark.collision), &tags);
        assert_eq!(sampled(&unlit), 0, "the control: no lightmap, every object default");
    }
}
