//! Reach object lighting at rest: each created object's dual-vMF sample and
//! analytical light (`lights_prepare_for_object_static_new`, X `0x82BD0740`,
//! M `0x140E589E0`; stored probes `sample_object_lighting_from_probes`, X
//! `0x82B42198`; rays `lights_distant_lighting_at_point_new`, X `0x82BD1760`;
//! 2-reach §2). Package R-E.
//!
//! Ares `objects/object_lights.cpp` (Halo 3) gives the shape; Reach's rule
//! differs: the sample is dual vMF (16 terms + an analytical light index),
//! airprobes are named per placement (`all` = blend the nearest), stored
//! probes are looked up by object id in the Lbsp's `scenery probes` and
//! `device machine probes` (element 0 only), and the ray table is Reach's
//! (2-reach §2.4). A static preview needs only the converged sample (§2.5):
//! nothing has moved, so a stored or named probe always applies.

use std::collections::HashMap;

use blam_tags::TagStruct;
use blam_tags::tag_files::tag_fields::TagFieldType;
use blam_tags::math::{RealPoint3d, RealVector3d};

use crate::geometry::geometry_sampling::{LevelSampling, object_struct, read_tag};
use crate::geometry::geometry_sampling_reach::{ReachSampleOutcome, ReachSampling, reach_sample, reach_sample_air_probes, reach_sky_lighting_at_point};
use crate::objects::object_placement::{CreatedObject, ObjectType};
use crate::render::render_objects_static_lighting::{LightmapShadowMode, RAYCAST_SIDEWAYS, casts_lightmap_shadow, object_lighting_inputs_load};
use blam_tags::math::matrix_math::euler_basis;
use crate::scenario::scenario::Placement;
use crate::scenario::scenario_constants::BspMask;
use crate::scenario::scenario_lightmap_reach::{VmfTerms, reach_probe};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::{BackendTags, TagRef};
use blam_tags::math::real_math::scaled;
use blam_tags::math::real_math::unit_or_unchanged;
use crate::render::render_exposure::{DEFAULT_DUAL_VMF, DEFAULT_LIGHT_COLOR, DEFAULT_LIGHT_DIRECTION};
use crate::scenario::scenario_level_assembly_reach::ReachLevelAssembly;
use crate::scenario::scenario_lightmap_reach::construct_analytical_light_from_dualvmf;

/// What a definition says about its lighting, flags read by option name
/// (MCC numbering, 2-reach §2.3: definition bit 1 cardinal, bit 9 ceiling;
/// model flags `model use sky lighting`, `model use airprobe lighting
/// first`, `locked precomputed probes`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReachDefinitionLighting {
    pub use_sky_lighting: bool,
    pub use_airprobe_lighting_first: bool,
    pub locked_precomputed_probes: bool,
    pub search_cardinal_on_failure: bool,
    pub always_on_ceiling: bool,
    /// A vehicle whose type is in mask 0x2924 (2-reach §2.4) `[inferred: the
    /// type is the index of its first non-empty `physics types` block]`.
    pub flying: bool,
}

/// What Reach object lighting reads beyond the level and the samplers.
#[derive(Debug, Clone, Default)]
pub struct ReachObjectLightingInputs {
    /// Per placement.
    pub definitions: Vec<Option<ReachDefinitionLighting>>,
    /// Per placement: `object data/light airprobe name`.
    pub airprobe_names: Vec<Option<String>>,
    pub big_vehicle_use_center_point: bool,
    pub warnings: Vec<String>,
}

/// Which rule lit an object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReachLightingSource {
    /// Its ultimate parent's (`object_update_cached_render_lighting`, X
    /// `0x827504C0`).
    Parent,
    Sky,
    /// One named airprobe.
    NamedAirProbe,
    /// The nearest-airprobe blend.
    AirProbes,
    SceneryProbe,
    MachineProbe,
    Ray,
    /// Nothing at all: no sky, no lightmap.
    Default,
}

/// One object's sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachObjectLight {
    pub terms: VmfTerms,
    pub analytical_light_index: i32,
    pub source: ReachLightingSource,
    /// The bounce light `(direction, colour)` of a ray hit
    /// ([`reach_bounce_light`]); `None` for every other source, whose
    /// record's bounce is zero.
    pub bounce: Option<([f32; 3], [f32; 3])>,
}

/// `render_bounce_light_intensity` (Reach MCC haloreach.dll `0x180B42DA4`,
/// Sapien `0x1421BC680`): 10.
pub const RENDER_BOUNCE_LIGHT_INTENSITY: f32 = 10.0;

/// The bounce light of a structure hit (`c_geometry_sampler::sample`, Reach
/// MCC haloreach.dll `0x18020C3B8` at `0x18020C99D`, Sapien `0x14052A320`):
/// only when an albedo channel is above 0, `(−n, 10 · albedo · max(0,
/// n·terms[0].xyz) · terms[1].rgb / π)`, `n` the test's surface normal
/// ([`crate::geometry::geometry_sampling_reach::ReachSample::surface_normal`]).
/// The game adds `max(0, n·record[+96]) · terms[0].w · record[+108]`, the
/// record's second light, which the sampler leaves zero.
pub fn reach_bounce_light(terms: &VmfTerms, surface_normal: [f32; 3], albedo: [f32; 3]) -> Option<([f32; 3], [f32; 3])> {
    if !albedo.iter().any(|&a| a > 0.0) {
        return None;
    }
    let n = surface_normal;
    let t = (n[0] * terms[0][0] + n[1] * terms[0][1] + n[2] * terms[0][2]).max(0.0);
    let colour = std::array::from_fn(|c| RENDER_BOUNCE_LIGHT_INTENSITY * albedo[c] * t * terms[1][c] / std::f32::consts::PI);
    Some((n.map(|v| -v), colour))
}

fn flag_names(s: &TagStruct<'_>, field: &str) -> Vec<String> {
    s.read_flag_names(field).unwrap_or_default().into_iter().map(|(_, n)| n).collect()
}

fn definition_lighting(p: &BackendTags, definition: &TagRef, warnings: &mut Vec<String>) -> Option<ReachDefinitionLighting> {
    let tag = read_tag(p, definition, warnings)?;
    let root = tag.root();
    let object = object_struct(root, 0)?;
    let flags = flag_names(&object, "flags");
    let has = |n: &str| flags.iter().any(|f| f.starts_with(n));
    let mut out = ReachDefinitionLighting {
        search_cardinal_on_failure: has("search cardinal direction lightmaps on failure"),
        always_on_ceiling: has("object is always on the ceiling"),
        ..ReachDefinitionLighting::default()
    };
    if definition.group == "vehicle" {
        let types = root.field("physics types").and_then(|f| f.as_struct());
        let t = types.and_then(|s| s.fields().filter(|f| f.field_type() == TagFieldType::Block).position(|f| f.as_block().is_some_and(|b| !b.is_empty())));
        out.flying = t.is_some_and(|t| t < 32 && (1u32 << t) & 0x2924 != 0);
    }
    let model = tag_ref_field(&object, "model");
    drop(tag);
    if let Some(model) = model.and_then(|m| read_tag(p, &m, warnings)) {
        let flags = flag_names(&model.root(), "flags");
        let has = |n: &str| flags.iter().any(|f| f.starts_with(n));
        out.use_sky_lighting = has("model use sky lighting");
        // Stored as `model use airprobe lighting first{model use airprobe
        // lighting}` in the current layout, the alias in older ones.
        out.use_airprobe_lighting_first = has("model use airprobe lighting");
        out.locked_precomputed_probes = has("locked precomputed probes");
    }
    Some(out)
}

/// The inputs: the airprobe names and the scenario flag through E-G's
/// loader (which also reads Halo 3's definition flags; a second pass reads
/// Reach's by their Reach names), each definition read once.
pub fn reach_object_lighting_inputs_load(p: &BackendTags, level: &Level) -> ReachObjectLightingInputs {
    let shared = object_lighting_inputs_load(p, level);
    let mut warnings = shared.warnings;
    let m = &level.scenario;
    let mut cache: HashMap<(String, String), Option<ReachDefinitionLighting>> = HashMap::new();
    let mut definitions = vec![None; m.placements.len()];
    for o in &level.objects {
        let Some(def) = m.placements.get(o.placement as usize).and_then(|pl| pl.definition.as_ref()) else { continue };
        let key = (def.group.clone(), def.path.to_ascii_lowercase());
        definitions[o.placement as usize] = *cache.entry(key).or_insert_with(|| definition_lighting(p, def, &mut warnings));
    }
    ReachObjectLightingInputs { definitions, airprobe_names: shared.airprobe_names, big_vehicle_use_center_point: shared.big_vehicle_use_center_point, warnings }
}

/// The rays of `lights_distant_lighting_at_point_new` (X `0x82BD1760`;
/// 2-reach §2.4), each `(start offset, vector)` from the object origin,
/// `r = max(radius, 0.05)`, `R = max(r, 0.4)`.
pub fn reach_object_rays(kind: ObjectType, d: &ReachDefinitionLighting, up: [f32; 3], radius: f32, big_vehicle_center: bool) -> Vec<([f32; 3], [f32; 3])> {
    let r = radius.max(0.05);
    let big_r = r.max(0.4);
    let (down, z) = ([0.0, 0.0, -1.0], [0.0, 0.0, 1.0]);
    let neg_up = scaled(up, -1.0);
    if d.search_cardinal_on_failure {
        return RAYCAST_SIDEWAYS.iter().map(|v| ([0.0; 3], scaled(*v, r))).collect();
    }
    if d.always_on_ceiling {
        return vec![(scaled(down, 0.1 * r), scaled(z, 3.0 * big_r))];
    }
    if d.flying {
        return vec![([0.0; 3], scaled(down, 2.0 * big_r)), ([0.0; 3], scaled(z, 2.0 * big_r))];
    }
    if matches!(kind, ObjectType::Scenery | ObjectType::Biped) {
        return vec![([0.0; 3], scaled(neg_up, 3.0 * big_r)), (scaled(up, r), scaled(neg_up, 4.0 * big_r)), (scaled(z, r), scaled(down, 10.0 * big_r))];
    }
    let lift = if kind == ObjectType::Vehicle && r > 2.0 && big_vehicle_center { 0.1 * r } else { r };
    vec![(scaled(z, lift), scaled(down, 10.0 * big_r))]
}

/// The object's lighting (2-reach §2.3, first match wins).
pub fn reach_object_lighting(
    level: &Level,
    mappings: &LevelSampling,
    sampling: &ReachSampling,
    inputs: &ReachObjectLightingInputs,
    object: &CreatedObject,
) -> ReachObjectLight {
    reach_object_lighting_at_depth(level, mappings, sampling, inputs, object, 0)
}

fn light(terms: VmfTerms, analytical_light_index: i32, source: ReachLightingSource) -> ReachObjectLight {
    ReachObjectLight { terms, analytical_light_index, source, bounce: None }
}

fn sky_or_default(level: &Level, sampling: &ReachSampling, at: RealPoint3d) -> ReachObjectLight {
    match reach_sky_lighting_at_point(level, sampling, at) {
        Some((t, a)) => light(t, a, ReachLightingSource::Sky),
        None => light([[0.0; 4]; 4], 0, ReachLightingSource::Default),
    }
}

/// The created object of the placement a parent reference names.
fn parent_object<'l>(level: &'l Level, p: &Placement) -> Option<&'l CreatedObject> {
    let name = p.parent.as_ref()?.name;
    let placement = level.scenario.object_names.get(usize::from(name))?.placement?;
    level.objects.iter().find(|o| o.placement == placement)
}

fn reach_object_lighting_at_depth(
    level: &Level,
    mappings: &LevelSampling,
    sampling: &ReachSampling,
    inputs: &ReachObjectLightingInputs,
    object: &CreatedObject,
    depth: u32,
) -> ReachObjectLight {
    let Some(p) = level.scenario.placements.get(object.placement as usize) else { return light([[0.0; 4]; 4], 0, ReachLightingSource::Default) };
    let at = p.position;
    // A child takes its ultimate parent's sample (X `0x827504C0`).
    if depth < 8
        && let Some(parent) = parent_object(level, p)
    {
        let l = reach_object_lighting_at_depth(level, mappings, sampling, inputs, parent, depth + 1);
        return ReachObjectLight { source: ReachLightingSource::Parent, ..l };
    }
    let d = inputs.definitions.get(object.placement as usize).copied().flatten().unwrap_or_default();
    // 1. `model use sky lighting`.
    if d.use_sky_lighting {
        return sky_or_default(level, sampling, at);
    }
    // 2. A named airprobe: `all` (MCC string id 384, 3-reach §8) blends the
    //    nearest; another name takes the nearest Lbsp airprobe of that name
    //    over every BSP. (The scenario's own `airprobes` fallback, ref
    //    0xFE, holds no light data in loose tags and is not ported.)
    if let Some(name) = inputs.airprobe_names.get(object.placement as usize).cloned().flatten() {
        if name == "all" {
            if let Some((t, a)) = reach_sample_air_probes(level, object.bsps, at) {
                return light(t, a, ReachLightingSource::AirProbes);
            }
        } else {
            let named = level
                .bsps
                .iter()
                .filter_map(|b| b.lightmap.as_ref())
                .flat_map(|l| l.airprobes.iter())
                .filter(|a| a.name == name)
                .filter_map(|a| Some((a.position.distance_to(at), a.probe.as_ref().and_then(reach_probe)?)))
                .min_by(|x, y| x.0.total_cmp(&y.0));
            if let Some((_, (t, a))) = named {
                return light(t, a, ReachLightingSource::NamedAirProbe);
            }
        }
    }
    // 3. `model use airprobe lighting first`.
    if d.use_airprobe_lighting_first
        && let Some((t, a)) = reach_sample_air_probes(level, object.bsps, at)
    {
        return light(t, a, ReachLightingSource::AirProbes);
    }
    // 4–5. The stored scenery or machine probe of the object's BSP, by
    //      object id.
    let lightmaps = level.bsps.iter().filter(|b| object.bsps.contains(b.index)).filter_map(|b| b.lightmap.as_ref());
    match p.kind {
        ObjectType::Scenery => {
            for lm in lightmaps {
                if let Some((t, a)) = lm.scenery_probes.iter().find(|s| s.unique_id as u32 == p.unique_id).and_then(|s| s.probe.as_ref()).and_then(reach_probe) {
                    return light(t, a, ReachLightingSource::SceneryProbe);
                }
            }
        }
        ObjectType::Machine => {
            for lm in lightmaps {
                if let Some((t, a)) = lm.machine_probes.iter().find(|s| s.unique_id as u32 == p.unique_id).and_then(|s| s.positioned.first()).and_then(|(_, pr)| reach_probe(pr)) {
                    return light(t, a, ReachLightingSource::MachineProbe);
                }
            }
        }
        _ => {}
    }
    // 6. Rays into the structure lightmap; then the airprobe blend; then
    //    the sky.
    let up = euler_basis(p.rotation)[2];
    let radius = p.bounds.map_or(0.0, |(_, r)| r * p.scale_or_one());
    for (offset, v) in reach_object_rays(p.kind, &d, up, radius, inputs.big_vehicle_use_center_point) {
        let start = RealPoint3d { x: at.x + offset[0], y: at.y + offset[1], z: at.z + offset[2] };
        let (outcome, s) = reach_sample(level, mappings, sampling, start, RealVector3d { i: v[0], j: v[1], k: v[2] });
        if let (ReachSampleOutcome::Success | ReachSampleOutcome::NoLightmapForBsp, Some(s)) = (outcome, s) {
            // The bounce is made on the structure-hit path only.
            let bounce = if outcome == ReachSampleOutcome::Success { reach_bounce_light(&s.terms, s.surface_normal, s.albedo) } else { None };
            return ReachObjectLight { bounce, ..light(s.terms, s.analytical_light_index, ReachLightingSource::Ray) };
        }
    }
    if let Some((t, a)) = reach_sample_air_probes(level, level_bsps(level, object), at) {
        return light(t, a, ReachLightingSource::AirProbes);
    }
    sky_or_default(level, sampling, at)
}

fn level_bsps(level: &Level, object: &CreatedObject) -> BspMask {
    if object.bsps.is_empty() { level.active } else { object.bsps }
}

// ------------------------------------------------- the pass's lighting

/// What `setup_object_lighting_for_pass` (the 360's 0x826DD650) gives an
/// object's static lighting pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachObjectLighting {
    pub dual_vmf: [[f32; 4]; 4],
    pub direction: [f32; 3],
    pub intensity: [f32; 3],
    /// A level object's chocolate mountain inputs, applied per draw (they
    /// follow the view's exposure and the object's distance); `None` for
    /// everything else (the preview, the sky, the structure's instances,
    /// which the game never adjusts).
    pub mountain: Option<ReachObjectMountain>,
    /// `k_ps_bounce_light_direction` and `k_ps_bounce_light_intensity` as a
    /// draw sets them (`0x180292B0C`); `None` binds zero.
    pub bounce: Option<([f32; 4], [f32; 3])>,
    /// The scenario sky whose cloud gel this light reads (a sky light's
    /// `(u8)id % count`, `crate::render::lighting_interface_reach::gel_sky`); `None` reads
    /// no gel (white).
    pub gel_sky: Option<u8>,
}

/// What a Reach level object's draw adjusts its light by
/// ([`reach_mountain`](crate::render::chocolate_mountain_definitions_reach::reach_mountain)).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachObjectMountain {
    /// The drawn object's type's element (`REACH_NONE` without one).
    pub data: crate::render::chocolate_mountain_definitions::MountainData,
    /// The record's analytical light colour (record +76: the light's own,
    /// zero for none).
    pub analytical: [f32; 3],
    /// The record's bounce `(direction, colour)` (zero but for a ray hit).
    pub bounce_direction: [f32; 3],
    pub bounce: [f32; 3],
    /// The view's weather sun scale the bounce intensity takes.
    pub weather: f32,
}

fn sum(color: [f32; 3]) -> f32 {
    color[0] + color[1] + color[2]
}

/// `s_lightmap_sample::construct_analytical_light_from_dualvmf` (MCC
/// 0x140828CD0, the 360's 0x827402C8): the light moved toward the vMF's
/// lobes by how little of the light it carries, and that share.
fn analytical_light_from_dual_vmf(
    vmf: &[[f32; 4]; 4],
    direction: [f32; 3],
    color: [f32; 3],
) -> ([f32; 3], [f32; 3], f32) {
    let mask = vmf[0][3];
    let [first, second] = [vmf[1], vmf[3]].map(|lobe| sum([lobe[0], lobe[1], lobe[2]]));
    let total = (first + second).max(0.00001);
    let (first, second) = (first / total, second / total);
    let carried = sum(color) * mask;
    let mut share = mask;
    if total + carried > 0.0001 && carried / (total + carried) <= mask {
        share = carried / (total + carried);
    }
    let lobes = unit_or_unchanged(std::array::from_fn(|axis| {
        vmf[0][axis] * first + vmf[2][axis] * second
    }));
    let toward = unit_or_unchanged(std::array::from_fn(|axis| {
        direction[axis] * share + lobes[axis] * (1.0 - share)
    }));
    let color = std::array::from_fn(|channel| {
        (vmf[1][channel] * first + vmf[3][channel] * second) * (1.0 - share)
            + color[channel] * share
    });
    (toward, color, share)
}

/// Turn a direction about the vertical.
fn turned(direction: [f32; 3], angle: f32) -> [f32; 3] {
    let (sin, cos) = angle.sin_cos();
    [
        cos * direction[0] - sin * direction[1],
        sin * direction[0] + cos * direction[1],
        direction[2],
    ]
}

/// The default sample's lighting, its lobes and light turned about the
/// vertical by `angle`: the preview's own, for a light that follows the camera.
pub fn reach_default_object_lighting(angle: f32) -> ReachObjectLighting {
    let mut sample = DEFAULT_DUAL_VMF;
    for lobe in [0, 2] {
        let [x, y, z] = turned([sample[lobe][0], sample[lobe][1], sample[lobe][2]], angle);
        sample[lobe][..3].copy_from_slice(&[x, y, z]);
    }
    let (direction, intensity, share) = analytical_light_from_dual_vmf(
        &sample,
        turned(DEFAULT_LIGHT_DIRECTION, angle),
        DEFAULT_LIGHT_COLOR,
    );
    // The light now carries its share; the vMF's own mask is full, and the
    // second lobe's says how much the analytical light holds.
    sample[0][3] = 1.0;
    sample[2][3] = share;
    ReachObjectLighting {
        dual_vmf: sample,
        direction,
        intensity,
        mountain: None,
        bounce: None,
        gel_sky: None,
    }
}

/// `s_lightmap_sample::calculate_shadow_direction` of the default sample,
/// turned about the vertical by `angle`: away from the brightness-weighted
/// sum of the light and both lobes, taken before the light is folded in.
pub fn reach_shadow_direction_at(angle: f32) -> [f32; 3] {
    let brightness = |color: [f32; 3]| 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2];
    let lobe = |row: usize| {
        turned(
            [
                DEFAULT_DUAL_VMF[row][0],
                DEFAULT_DUAL_VMF[row][1],
                DEFAULT_DUAL_VMF[row][2],
            ],
            angle,
        )
    };
    let color = |row: usize| {
        [
            DEFAULT_DUAL_VMF[row][0],
            DEFAULT_DUAL_VMF[row][1],
            DEFAULT_DUAL_VMF[row][2],
        ]
    };
    let light = turned(DEFAULT_LIGHT_DIRECTION, angle);
    let (first, second) = (lobe(0), lobe(2));
    let weights = [
        DEFAULT_DUAL_VMF[0][3] * brightness(DEFAULT_LIGHT_COLOR),
        brightness(color(1)),
        brightness(color(3)),
    ];
    let sum: [f32; 3] = std::array::from_fn(|axis| {
        light[axis] * weights[0] + first[axis] * weights[1] + second[axis] * weights[2]
    });
    unit_or_unchanged(sum).map(|value| -value)
}

/// Which way, about the vertical, the default light comes from.
pub fn light_heading() -> f32 {
    DEFAULT_LIGHT_DIRECTION[1].atan2(DEFAULT_LIGHT_DIRECTION[0])
}

/// The light a Reach pass reads from R-E's terms and analytical light: the
/// analytical light blended toward the vMF lobes
/// (`construct_analytical_light_from_dualvmf`, M `0x140828CD0`), its share
/// written in the second lobe's w (`terms[11]`) and the vMF's own mask full,
/// as [`reach_default_object_lighting`] hands them to the pass. A
/// light that names no analytical light blends toward black (the share is
/// then 0 unless the vMF is dark).
pub fn reach_pass_light(terms: &VmfTerms, analytical: Option<([f32; 3], [f32; 3])>) -> ReachObjectLighting {
    let (direction, colour) = analytical.unwrap_or(([0.0, 0.0, 1.0], [0.0; 3]));
    let (share, direction, intensity) = construct_analytical_light_from_dualvmf(terms, direction, colour);
    let mut dual_vmf = *terms;
    dual_vmf[0][3] = 1.0;
    dual_vmf[2][3] = share;
    ReachObjectLighting { dual_vmf, direction, intensity, mountain: None, bounce: None, gel_sky: None }
}

/// A level instance's analytical light as the structure path sets it
/// (`c_lighting_interface::set_lightmap_analytical_light_constants`, MCC
/// `0x14087DB80`, called from
/// `update_cluster_instance_stream_and_determine_lighting_attributes` with
/// scale 1): the record's light as it is, its colour times the scale times
/// the view's weather sun scale (view `+0x114`, `1 − Σw(1 − s)/Σw` over the
/// weather settings: 1 with none, the preview's dry view), its direction the
/// light's own; NOT the object rule's blend toward the vMF lobes
/// ([`reach_pass_light`]). Index 0 (`light` `None`) binds the zero intensity
/// the game writes (`(0, 0, 0, 9876)`). The sky light's (0xFFBEEF00) cloud
/// gel terms only place the gel. `base`'s dual vMF is kept: these draws read
/// their lightmap's, not these constants. `weather_sun_scale` is the view's
/// `dim_point_light`; an omni uber light's "direction" is its position
/// (`convert_uber_light_to_analytical_light`).
pub fn level_analytical_light(base: &ReachObjectLighting, light: Option<([f32; 3], [f32; 3])>, weather_sun_scale: f32) -> ReachObjectLighting {
    match light {
        Some((direction, colour)) => ReachObjectLighting { dual_vmf: base.dual_vmf, direction, intensity: colour.map(|c| c * weather_sun_scale), mountain: None, bounce: None, gel_sky: None },
        None => ReachObjectLighting { dual_vmf: base.dual_vmf, direction: base.direction, intensity: [0.0; 3], mountain: None, bounce: None, gel_sky: None },
    }
}

/// `light`'s pass light, its analytical light resolved through the
/// assembly (`analytical_light`: the sky's sun or an `stli` uber light).
pub fn object_pass_light(assembly: &ReachLevelAssembly, light: &ReachObjectLight) -> ReachObjectLighting {
    let analytical = assembly.analytical_light(light.analytical_light_index).map(|a| (a.vector, a.colour));
    reach_pass_light(&light.terms, analytical)
}

/// Per placed object (by [`LevelObjects::objects`](crate::objects::object_placement::LevelObjects::objects) index, which is each
/// object's `light`), the light of its ultimate parent's creation
/// (`assembly.object_lights` by `Level::objects` index); the default sample
/// where R-E has none. Each carries the chocolate mountain inputs of its own
/// type (`mountain`'s element, else `MountainData::REACH_NONE`: the game
/// adjusts every object, a level with no tag included) with its root's
/// record's analytical colour and bounce, weather 1
/// ([`set_object_weather`] sets the view's).
pub fn level_object_lights(
    objects: &crate::objects::object_placement::LevelObjects,
    assembly: &ReachLevelAssembly,
    mountain: Option<&crate::render::chocolate_mountain_definitions::ChocolateMountain>,
) -> Vec<ReachObjectLighting> {
    use crate::render::chocolate_mountain_definitions::MountainData;
    let fallback = reach_default_object_lighting(0.0);
    objects
        .objects
        .iter()
        .map(|object| {
            let root = objects.objects.get(object.root as usize).map_or(object.created, |root| root.created);
            let record = assembly.object_lights.get(root as usize);
            let light = record.map_or(fallback, |light| object_pass_light(assembly, light));
            let analytical = record.and_then(|r| assembly.analytical_light(r.analytical_light_index)).map_or([0.0; 3], |a| a.colour);
            let (bounce_direction, bounce) = record.and_then(|r| r.bounce).unwrap_or(([0.0, 0.0, 1.0], [0.0; 3]));
            let data = mountain.and_then(|m| m.for_type(blam_tags::game::GameId::HaloReach, object.kind)).unwrap_or(MountainData::REACH_NONE);
            let gel_sky = record.and_then(|r| crate::render::lighting_interface_reach::gel_sky(r.analytical_light_index, assembly.skies.len()));
            ReachObjectLighting { mountain: Some(ReachObjectMountain { data, analytical, bounce_direction, bounce, weather: 1.0 }), gel_sky, ..light }
        })
        .collect()
}

/// Every object light's bounce weather scale (the view's
/// `dim_point_light`, `0x180292B0C`'s `dword_1829F55A4`).
pub fn set_object_weather(lights: &mut [ReachObjectLighting], weather: f32) {
    for light in lights {
        if let Some(m) = light.mountain.as_mut() {
            m.weather = weather;
        }
    }
}

/// `light` as a draw of its object sets it from a view of render exposure
/// `render_exposure` at LOD distance `distance`
/// (haloreach.dll `0x180291FF8`): the chocolate mountain's adjustment
/// (`reach_mountain`), the vMF colours × its scale, the bounce constants
/// `(dir, 1/max(dir.z, 0.001))` and `scale × weather × colour`. A light
/// without mountain inputs is returned as it is.
pub fn reach_object_draw_light(light: &ReachObjectLighting, distance: f32, render_exposure: f32) -> ReachObjectLighting {
    use crate::render::chocolate_mountain_definitions_reach::{reach_mountain, reach_scaled_vmf};
    let Some(m) = light.mountain else { return *light };
    let r = reach_mountain(m.data, distance, render_exposure, light.dual_vmf, m.analytical, m.bounce);
    let [x, y, z] = m.bounce_direction;
    let bounce = ([x, y, z, 1.0 / z.max(0.001)], r.bounce.map(|c| c * r.scale * m.weather));
    ReachObjectLighting { dual_vmf: reach_scaled_vmf(r.dual_vmf, r.scale), bounce: Some(bounce), ..*light }
}

/// Reach's `render_object_has_lightmap_shadow` (inlined in haloreach.dll
/// `0x18046F9C4` at `0x18046FA76`; `recheck-2026-12-14/ida_reach_shadow_cast.md`):
/// Halo 3's rule ([`casts_lightmap_shadow`]) but for `default`, which casts
/// for bipeds and vehicles only (`type <= 1`), not weapons. `never` casts
/// nothing; `always` and `blur` take one branch, every type but equipment,
/// projectiles and sound scenery. Roots only: the caller tests the parent.
pub fn reach_casts_lightmap_shadow(kind: ObjectType, mode: LightmapShadowMode, does_not_cast_shadow: bool) -> bool {
    match mode {
        LightmapShadowMode::Default => !does_not_cast_shadow && matches!(kind, ObjectType::Biped | ObjectType::Vehicle),
        _ => casts_lightmap_shadow(kind, mode, does_not_cast_shadow),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_exposure::{DEFAULT_DUAL_VMF, DEFAULT_LIGHT_COLOR, DEFAULT_LIGHT_DIRECTION, probe_lightmap_tint, probe_particle_light};

    /// The bounce: `10 · albedo · max(0, n·d) · colour / π` along `−n`; none
    /// for a black albedo (the control), zero for a lobe below the surface.
    #[test]
    fn the_bounce_follows_the_hit_albedo_and_dominant_lobe() {
        let mut terms = [[0.0; 4]; 4];
        terms[0] = [0.0, 0.0, 1.0, 1.0];
        terms[1] = [1.0, 2.0, 3.0, 0.5];
        let (dir, colour) = reach_bounce_light(&terms, [0.0, 0.0, 1.0], [0.5, 0.5, 0.25]).expect("a lit albedo bounces");
        assert_eq!(dir, [-0.0, -0.0, -1.0]);
        let k = 10.0 / std::f32::consts::PI;
        assert!((colour[0] - 0.5 * k).abs() < 1e-5 && (colour[1] - 1.0 * k).abs() < 1e-5 && (colour[2] - 0.75 * k).abs() < 1e-5, "{colour:?}");
        assert_eq!(reach_bounce_light(&terms, [0.0, 0.0, 1.0], [0.0; 3]), None, "control: black albedo");
        let (_, below) = reach_bounce_light(&terms, [0.0, 0.0, -1.0], [1.0; 3]).unwrap();
        assert_eq!(below, [0.0; 3], "the lobe behind the surface gives none");
    }

    #[test]
    fn the_ray_table_follows_the_object_kind() {
        let d = ReachDefinitionLighting::default();
        let up = [0.0, 0.0, 1.0];
        // Scenery: three rays, the last world-down 10R from up·r.
        let rays = reach_object_rays(ObjectType::Scenery, &d, up, 1.0, false);
        assert_eq!(rays.len(), 3);
        assert_eq!(rays[2], ([0.0, 0.0, 1.0], [0.0, 0.0, -10.0]));
        // A crate: one ray; R = max(r, 0.4) with r floored at 0.05.
        let rays = reach_object_rays(ObjectType::Crate, &d, up, 0.0, false);
        assert_eq!(rays, vec![([0.0, 0.0, 0.05], [0.0, 0.0, -4.0])]);
        // A big vehicle under the scenario flag starts at 0.1r.
        let rays = reach_object_rays(ObjectType::Vehicle, &d, up, 3.0, true);
        assert_eq!(rays[0].0, [0.0, 0.0, 0.3]);
        // Ceiling objects cast one ray up; flying ones down and up 2R.
        let ceiling = ReachDefinitionLighting { always_on_ceiling: true, ..d };
        assert_eq!(reach_object_rays(ObjectType::Scenery, &ceiling, up, 1.0, false), vec![([0.0, 0.0, -0.1], [0.0, 0.0, 3.0])]);
        let flying = ReachDefinitionLighting { flying: true, ..d };
        assert_eq!(reach_object_rays(ObjectType::Vehicle, &flying, up, 1.0, false).len(), 2);
        let cardinal = ReachDefinitionLighting { search_cardinal_on_failure: true, ..d };
        assert_eq!(reach_object_rays(ObjectType::Scenery, &cardinal, up, 1.0, false).len(), 9);
    }

    // The default sample's lighting, as a pass reads it.

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-4)
    }

    #[test]
    fn the_default_light_takes_most_of_the_vmf_and_turns_toward_its_lobes() {
        let lighting = reach_default_object_lighting(0.0);
        assert!(
            (lighting.dual_vmf[2][3] - 0.680047).abs() < 1e-5,
            "{}",
            lighting.dual_vmf[2][3]
        );
        assert_eq!(lighting.dual_vmf[0][3], 1.0);
        assert!(
            close(lighting.direction, [-0.104348, -0.590215, 0.800473]),
            "{:?}",
            lighting.direction
        );
        assert!(
            close(lighting.intensity, [3.696396, 3.145597, 3.052588]),
            "{:?}",
            lighting.intensity
        );
        assert!(
            !close(lighting.direction, DEFAULT_LIGHT_DIRECTION),
            "the lobes move it"
        );
    }

    #[test]
    fn the_default_shadow_falls_away_from_the_samples_light() {
        let direction = reach_shadow_direction_at(0.0);
        assert!(
            close(direction, [0.106611, 0.603164, -0.790460]),
            "{direction:?}"
        );
        assert!(
            !close(reach_shadow_direction_at(1.0), direction),
            "it turns with the light"
        );
    }

    #[test]
    fn a_light_brighter_than_the_mask_allows_takes_only_the_mask() {
        let mut vmf = DEFAULT_DUAL_VMF;
        vmf[0][3] = 0.25;
        let (_, _, share) =
            analytical_light_from_dual_vmf(&vmf, DEFAULT_LIGHT_DIRECTION, DEFAULT_LIGHT_COLOR);
        assert_eq!(share, 0.25);
        let (direction, color, share) =
            analytical_light_from_dual_vmf(&DEFAULT_DUAL_VMF, [0.0, 0.0, 1.0], [0.0; 3]);
        assert_eq!(share, 0.0, "no light, none of the share");
        assert!(close(
            color,
            std::array::from_fn(|at| {
                let total = sum([1.754306, 1.543852, 2.033247]) + sum([0.289907, 0.122187, 0.0]);
                (DEFAULT_DUAL_VMF[1][at] * sum([1.754306, 1.543852, 2.033247])
                    + DEFAULT_DUAL_VMF[3][at] * sum([0.289907, 0.122187, 0.0]))
                    / total
            })
        ));
        assert!(direction[2] > 0.0);
    }

    #[test]
    fn turning_moves_the_lobes_and_the_light_together_and_keeps_the_sky() {
        let still = reach_default_object_lighting(0.0);
        let turned = reach_default_object_lighting(std::f32::consts::FRAC_PI_2);
        assert!((still.direction[2] - turned.direction[2]).abs() < 1e-5);
        assert!(
            close(
                turned.direction,
                [-still.direction[1], still.direction[0], still.direction[2]]
            ),
            "{:?}",
            turned.direction
        );
        assert!(close(turned.intensity, still.intensity));
        assert_eq!(turned.dual_vmf[1], still.dual_vmf[1]);
    }

    /// The numbers the default sample works out to by hand.
    #[test]
    fn a_lit_particle_takes_the_default_samples_bright_dark_and_ambient() {
        let light = probe_particle_light();
        assert!(
            close(light.direction, DEFAULT_LIGHT_DIRECTION),
            "{:?}",
            light.direction
        );
        assert!(
            close(light.bright, [1.739811, 1.439954, 1.336653]),
            "{:?}",
            light.bright
        );
        assert!(
            close(light.dark, [0.486346, 0.385685, 0.456724]),
            "{:?}",
            light.dark
        );
        assert!(
            close(light.ambient, [1.066938, 0.893373, 0.896688]),
            "{:?}",
            light.ambient
        );
        let objects = reach_default_object_lighting(0.0).direction;
        assert!(
            !close(light.direction, objects),
            "the light as sampled, not as objects get it"
        );
    }

    /// e = 23/255: red, over one, holds at one under it, and the rest come back
    /// as they were.
    #[test]
    fn a_lightmap_tint_keeps_its_exponent_in_255ths_and_its_colour_under_one() {
        let tint = probe_lightmap_tint();
        assert!(close(tint, [1.064515, 0.893373, 0.896688]), "{tint:?}");
        assert!(
            tint[0] < probe_particle_light().ambient[0],
            "clamped before the exponent comes back"
        );
    }

    /// F17 R-MAT: a lightmapped level instance takes its record's light as
    /// `set_lightmap_analytical_light_constants` sets it (the light's own
    /// direction, its colour × 1), and index 0 binds zero intensity. Control:
    /// the object rule (`reach_pass_light`) blends the same sun toward the
    /// sky's vMF lobe, so its direction and colour differ.
    #[test]
    fn level_instances_take_their_records_analytical_light() {
        let terms: VmfTerms = [[0.0, 0.0, 1.0, 1.0], [1.2, 1.6, 1.9, 1.0], [0.0, 0.0, 1.0, 0.0], [0.1, 0.1, 0.1, 0.0]];
        let sun = ([0.47768, -0.56928, 0.66913], [3.0, 2.8235, 2.5294]);
        let sky = reach_pass_light(&terms, Some(sun));
        let lit = level_analytical_light(&sky, Some(sun), 1.0);
        assert_eq!((lit.direction, lit.intensity), sun, "the light as it is");
        assert_eq!(lit.dual_vmf, sky.dual_vmf);
        assert_eq!(level_analytical_light(&sky, Some(sun), 0.5).intensity, sun.1.map(|c| c * 0.5), "the weather's sun scale");
        let none = level_analytical_light(&sky, None, 1.0);
        assert_eq!(none.intensity, [0.0; 3], "index 0: no analytical light");
        assert!(sky.direction != sun.0 && sky.intensity != sun.1, "control: the object rule blends toward the lobe: {sky:?}");
    }

    /// The pass light keeps the terms' lobes, fills the mask, and writes the
    /// analytical share in the second lobe's w; a bright sun takes a larger
    /// share than none (the control: with no analytical light the share is
    /// 0 and the light is the vMF's own mean).
    #[test]
    fn the_pass_light_blends_the_sun_toward_the_lobes() {
        let terms: VmfTerms = [[0.0, 0.0, 1.0, 0.5], [0.2, 0.2, 0.2, 1.0], [0.0, 1.0, 0.0, 0.0], [0.1, 0.1, 0.1, 0.0]];
        let sun = reach_pass_light(&terms, Some(([1.0, 0.0, 0.0], [4.0, 4.0, 4.0])));
        assert_eq!(sun.dual_vmf[1], terms[1]);
        assert_eq!(sun.dual_vmf[0][3], 1.0);
        assert!(sun.dual_vmf[2][3] > 0.0 && sun.dual_vmf[2][3] <= 0.5, "the share, at most the mask");
        let none = reach_pass_light(&terms, None);
        assert_eq!(none.dual_vmf[2][3], 0.0);
        assert!(sun.direction[0] > none.direction[0], "the sun pulls the light toward +x");
    }

    /// `default` casts for bipeds and vehicles only; the control: Halo 3's
    /// rule casts a weapon's. `blur` is `always` (haloreach.dll
    /// `0x18046FAD0`: one branch), and neither casts sound scenery.
    #[test]
    fn default_casts_for_units_only() {
        use LightmapShadowMode as M;
        assert!(reach_casts_lightmap_shadow(ObjectType::Biped, M::Default, false));
        assert!(reach_casts_lightmap_shadow(ObjectType::Vehicle, M::Default, false));
        assert!(!reach_casts_lightmap_shadow(ObjectType::Weapon, M::Default, false));
        assert!(casts_lightmap_shadow(ObjectType::Weapon, M::Default, false), "Halo 3's rule: the control");
        assert!(reach_casts_lightmap_shadow(ObjectType::Scenery, M::Always, false));
        assert!(reach_casts_lightmap_shadow(ObjectType::Biped, M::Blur, false));
        assert!(!reach_casts_lightmap_shadow(ObjectType::SoundScenery, M::Always, false));
        assert!(!reach_casts_lightmap_shadow(ObjectType::SoundScenery, M::Blur, false));
        assert!(!reach_casts_lightmap_shadow(ObjectType::Equipment, M::Always, false));
        assert!(!reach_casts_lightmap_shadow(ObjectType::Biped, M::Default, true));
        assert!(!reach_casts_lightmap_shadow(ObjectType::Scenery, M::Always, true));
        assert!(!reach_casts_lightmap_shadow(ObjectType::Biped, M::Never, false));
    }
}
