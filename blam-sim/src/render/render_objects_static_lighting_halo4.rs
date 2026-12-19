//! Halo 4 object lighting at rest: each created object's sample and the
//! constants a draw sets from it (`lights_prepare_for_object_static_new` M
//! `0x140FA4090`, decompiled this round; `setup_object_lighting_for_pass` X
//! `0x83B03810`; 2-h4 §2). Package H4-A.
//!
//! A still object is sampled once, at first visibility, with no temporal
//! blend (`object_refresh_lighting` M `0x1408A7D10`, 2-h4 §2.2): the rule
//! below runs once per object.

// Terms are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;

use blam_tags::TagStruct;
use blam_tags::tag_files::tag_fields::TagFieldType;
use blam_tags::math::{RealPoint3d, RealVector3d};

use crate::geometry::geometry_sampling::{LevelSampling, object_struct, read_tag};
use crate::geometry::geometry_sampling_halo4::{
    fc0, fc1, fc2, fc3, Halo4AirProbe, Halo4Sample, Halo4Sampling, halo4_air_probes, halo4_blend_air_probes, halo4_sample, halo4_sample_one_air_probe, remove_hemisphere_from_sh,
};
use crate::objects::object_placement::{CreatedObject, ObjectType};
use crate::render::render_objects_static_lighting::{LightmapShadowMode, object_lighting_inputs_load};
use blam_tags::math::matrix_math::euler_basis;
use crate::render::render_objects_static_lighting_reach::{ReachDefinitionLighting, reach_object_rays};
use crate::scenario::scenario::Placement;
use crate::scenario::scenario_lightmap_halo4::{DEFAULT_LIGHTING, Halo4Vmf, MINIMUM_DIRECT_UNDER_SHADOW, SUN_ANALYTICAL_LIGHT, Sh27};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structure_lighting_info_halo4::Halo4AnalyticLight;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

/// The air-probe radius of step 5 (`sample_air_probes(P, 30.0)` in M
/// `0x140FA4090`; 2-h4 §2.3 says FLT_MAX: the decompile reads 30).
pub const BLEND_AIR_PROBE_RADIUS: f32 = 30.0;

/// What a definition says about its lighting (MCC bits, 2-h4 §2.3).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Halo4DefinitionLighting {
    /// `model.flags` bit 3 `model use airprobe lighting first`.
    pub model_airprobe_first: bool,
    /// `model.flags` bit 4 `locked precomputed probes`.
    pub locked_precomputed_probes: bool,
    /// The definition names a model.
    pub has_model: bool,
    /// `object.flags` bit 3 `object samples lightprobes only`.
    pub samples_lightprobes_only: bool,
    /// bit 4 `object uses only own static lightmap`.
    pub uses_only_own_static_lightmap: bool,
    /// bit 5 `search cardinal direction lightmaps on failure`.
    pub search_cardinal: bool,
    /// bit 15 `object is always on the ceiling`.
    pub always_on_ceiling: bool,
    /// bit 16 `sample enviroment lighting only ignore object lighting`.
    pub environment_only: bool,
    /// A vehicle of a flying type (mask 0x2924) `[inferred: the type is
    /// the first non-empty physics types block, as Reach's port]`.
    pub flying: bool,
    /// Halo 2 Anniversary multiplayer: a weapon whose render model has a
    /// `material` flagged `allways own lightprobe (weapons only)` (bit 2).
    /// The game sets the visible object's bit 0x400 for it (MCC Sapien
    /// `sub_140B4BE50`: weapons only, over the parts the object draws), and
    /// `setup_object_lighting_for_pass` (Sapien `0x140C4F380`) then drops
    /// the biped (self or ultimate parent) and vehicle conditions that blend
    /// in the BSP's authored light probe. No Halo 4 definition has the bit.
    pub own_lightprobe: bool,
}

/// What object lighting reads beyond the level and the sampler.
#[derive(Debug, Clone, Default)]
pub struct Halo4ObjectLightingInputs {
    /// Per placement.
    pub definitions: Vec<Option<Halo4DefinitionLighting>>,
    /// Per placement: `light airprobe name`.
    pub airprobe_names: Vec<Option<String>>,
    pub warnings: Vec<String>,
}

/// Which rule lit an object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Halo4LightingSource {
    /// No active BSP has a lightmap: the frame's default lighting.
    DefaultLighting,
    /// Its lighting parent's.
    Parent,
    /// A sky object: never sampled, the cleared sample.
    Sky,
    NamedAirProbe,
    /// `model use airprobe lighting first`, `samples lightprobes only` or a
    /// machine: the air-probe blend.
    ProbeFirst,
    /// A ray's surface sample with the air probes' SH.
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
    /// `ps_model_vmf_lighting`: the sample's lobes, lobe colours × the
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
    /// The analytic light when the sample names one other than the sun.
    pub analytic: Option<Halo4AnalyticLight>,
    /// `ps_bsp_lightmap_scale_constants.y` for objects: always 0.3.
    pub minimum_direct: f32,
}

impl Halo4ObjectLight {
    fn default_lighting(source: Halo4LightingSource) -> Self {
        Halo4ObjectLight {
            source,
            sample: None,
            vmf: DEFAULT_LIGHTING,
            sh: [[0.0; 9]; 3],
            sh_normal: [0.0, 0.0, -1.0],
            sh_gate: false,
            confidence: 1.0,
            sun: None,
            analytic: None,
            minimum_direct: MINIMUM_DIRECT_UNDER_SHADOW,
        }
    }
}

/// A BSP entry's `authored light probe` (`aulp`): `GetBlendedProbe` (M
/// `0x1408C28F0`) blends `Authored Light Probe Intensity Scale × raw sh data
/// + SH × Generated Air Probe Intensity Scale` for bipeds and vehicles.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4AuthoredProbe {
    pub authored_scale: f32,
    pub generated_scale: f32,
    pub sh: Sh27,
    /// `Is Camera-space`: the raw SH is rotated into camera space (not
    /// applied in a still view without a camera; flagged).
    pub camera_space: bool,
    /// `SetPerBspLightmapConstants` (Halo 4 MCC `0x14088B120`, H2AMP
    /// Sapien `0x140C39140`) reads `aulp +132` for the minimum direct
    /// light under an object shadow.
    pub minimum_direct: f32,
}

/// Read an `aulp` root, postprocessed as the game loads it.
///
/// The root's `Authored Light Probe Intensity Scale!`, `Generated Air Probe
/// Intensity Scale!` and `raw sh data` are runtime fields: the group's
/// postprocess (`authoredlightprobe.cpp`, H4 MCC Sapien `0x140C0B400`)
/// refills them from the single `Lights` element on every load, so a source
/// tag stores zeros there (`z11_valhalla`'s: scales 0, SH 0; its light 1.5
/// and 1). Read as stored, every biped's and vehicle's probe colour was × 0
/// (F18: the Mantis, Ghost, Mongoose and Warthog black). With exactly one
/// element: each of its two lights adds `XMSHEvalDirection(order 3,
/// dir) × intensity × colour[c]` into channel `c` of the stored SH
/// ([`authored_light_sh`]), then the two scales are the element's. Another
/// count is the game's error (`There should be one and only 1 element`): the
/// root as stored.
pub fn halo4_authored_probe_read(root: TagStruct<'_>) -> Halo4AuthoredProbe {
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
            let colour = light.read_rgb(&format!("Direct color {k}"));
            let added = authored_light_sh(
                light.read_real(&format!("Direction {k}")).unwrap_or(0.0),
                light.read_real(&format!("Front-Back {k}")).unwrap_or(0.0),
                [colour.red, colour.green, colour.blue],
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
    Halo4AuthoredProbe {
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
/// `intensity × colour[c]` (`XMSHScale`; no windowing).
pub fn authored_light_sh(direction: f32, front_back: f32, colour: [f32; 3], intensity: f32) -> Sh27 {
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
    colour.map(|c| basis.map(|b| b * intensity * c))
}

fn flag_names(s: &TagStruct<'_>, field: &str) -> Vec<String> {
    s.read_flag_names(field).unwrap_or_default().into_iter().map(|(_, n)| n.to_ascii_lowercase()).collect()
}

fn definition_lighting(p: &BackendTags, definition: &TagReference, warnings: &mut Vec<String>) -> Option<Halo4DefinitionLighting> {
    let tag = read_tag(p, definition, warnings)?;
    let root = tag.root();
    let object = object_struct(root, 0)?;
    let flags = flag_names(&object, "flags");
    let has = |n: &str| flags.iter().any(|f| f.starts_with(n));
    let mut out = Halo4DefinitionLighting {
        samples_lightprobes_only: has("object samples lightprobes only"),
        uses_only_own_static_lightmap: has("object uses only own static lightmap"),
        search_cardinal: has("search cardinal direction lightmaps on failure"),
        always_on_ceiling: has("object is always on the ceiling"),
        environment_only: has("sample enviroment lighting only"),
        ..Halo4DefinitionLighting::default()
    };
    if definition.group == Some(u32::from_be_bytes(*b"vehi")) {
        let types = root.field("physics types").and_then(|f| f.as_struct());
        let t = types.and_then(|s| s.fields().filter(|f| f.field_type() == TagFieldType::Block).position(|f| f.as_block().is_some_and(|b| !b.is_empty())));
        out.flying = t.is_some_and(|t| t < 32 && (1u32 << t) & 0x2924 != 0);
    }
    let model = tag_ref_field(&object, "model");
    drop(tag);
    out.has_model = model.is_some();
    if let Some(model) = model.and_then(|m| read_tag(p, &m, warnings)) {
        let flags = flag_names(&model.root(), "flags");
        let has = |n: &str| flags.iter().any(|f| f.starts_with(n));
        out.model_airprobe_first = has("model use airprobe lighting");
        out.locked_precomputed_probes = has("locked precomputed probes");
        if definition.group == Some(u32::from_be_bytes(*b"weap")) {
            let render = tag_ref_field(&model.root(), "render model");
            drop(model);
            out.own_lightprobe = render.is_some_and(|r| render_model_has_own_lightprobe(p, &r, warnings));
        }
    }
    Some(out)
}

/// Whether a render model's `materials` name a `material` flagged `allways
/// own lightprobe (weapons only)` (H2AMP's bit 2; the game reads it over the
/// parts the object draws, here over every material the model lists).
fn render_model_has_own_lightprobe(p: &BackendTags, render: &TagReference, warnings: &mut Vec<String>) -> bool {
    let Some(tag) = read_tag(p, render, warnings) else { return false };
    let materials: Vec<TagReference> = tag
        .root()
        .field("materials")
        .and_then(|f| f.as_block())
        .map(|block| block.iter().filter_map(|m| tag_ref_field(&m, "render method")).filter(|r| r.group == Some(u32::from_be_bytes(*b"mat "))).collect())
        .unwrap_or_default();
    drop(tag);
    materials.iter().any(|m| material_has_own_lightprobe(p, m, warnings))
}

/// A `material`'s `allways own lightprobe (weapons only)` (H2AMP bit 2).
fn material_has_own_lightprobe(p: &BackendTags, material: &TagReference, warnings: &mut Vec<String>) -> bool {
    read_tag(p, material, warnings).is_some_and(|t| flag_names(&t.root(), "flags").iter().any(|f| f.starts_with("allways own lightprobe")))
}

/// The inputs, each definition read once.
pub fn halo4_object_lighting_inputs_load(p: &BackendTags, level: &Level) -> Halo4ObjectLightingInputs {
    let shared = object_lighting_inputs_load(p, level);
    let mut warnings = shared.warnings;
    let m = &level.scenario;
    let mut cache: HashMap<(Option<u32>, String), Option<Halo4DefinitionLighting>> = HashMap::new();
    let mut definitions = vec![None; m.placements.len()];
    for o in &level.objects {
        let Some(def) = m.placements.get(o.placement as usize).and_then(|pl| pl.definition.as_ref()) else { continue };
        let key = (def.group, def.path.to_ascii_lowercase());
        definitions[o.placement as usize] = *cache.entry(key).or_insert_with(|| definition_lighting(p, def, &mut warnings));
    }
    Halo4ObjectLightingInputs { definitions, airprobe_names: shared.airprobe_names, warnings }
}

/// The created object of the placement a parent reference names.
fn parent_object<'l>(level: &'l Level, p: &Placement) -> Option<&'l CreatedObject> {
    let name = p.parent.as_ref()?.name;
    let placement = level.scenario.object_names.get(usize::from(name))?.placement?;
    level.objects.iter().find(|o| o.placement == placement)
}

/// The probe a placement's `light airprobe name` resolves to (`object_new`
/// → M `0x140E5B4A0`): the nearest `Lbsp.airprobes` element of that name
/// over every BSP. (The reserved id 506 "nearest", and the scenario
/// `airprobes` fallback resolved by name, are not ported: no kit placement
/// sets a name, 2-h4 §2.4.)
fn named_probe<'a>(probes: &'a [Halo4AirProbe], name: &str, at: RealPoint3d) -> Option<&'a Halo4AirProbe> {
    probes.iter().filter(|a| a.name == name).min_by(|x, y| x.position.distance_to(at).total_cmp(&y.position.distance_to(at)))
}

/// Everything the per-object rule shares.
pub struct Halo4ObjectLightingContext<'a> {
    pub level: &'a Level,
    pub mappings: &'a LevelSampling,
    pub sampling: &'a Halo4Sampling,
    pub inputs: &'a Halo4ObjectLightingInputs,
    pub probes: Vec<Halo4AirProbe>,
    /// Per scenario BSP: its `authored light probe` and `vehicle authored
    /// light probe`.
    pub authored: Vec<(Option<Halo4AuthoredProbe>, Option<Halo4AuthoredProbe>)>,
}

impl<'a> Halo4ObjectLightingContext<'a> {
    pub fn new(
        level: &'a Level,
        mappings: &'a LevelSampling,
        sampling: &'a Halo4Sampling,
        inputs: &'a Halo4ObjectLightingInputs,
        authored: Vec<(Option<Halo4AuthoredProbe>, Option<Halo4AuthoredProbe>)>,
    ) -> Self {
        Halo4ObjectLightingContext { level, mappings, sampling, inputs, probes: halo4_air_probes(level), authored }
    }
}

/// The sample rule of `lights_prepare_for_object_static_new` (M
/// `0x140FA4090`) for one placement at rest; `None` when nothing lit it.
///
/// 1. a named air probe (success ends the rule);
/// 2. probe-first objects (`model use airprobe lighting first`, `object
///    samples lightprobes only` or a machine, with a model): the blend at
///    any distance (success ends the rule);
/// 3. the rays of `lights_distant_lighting_at_point_new` (the 360 table,
///    shared with Reach's port); every ray failing → the blend at any
///    distance (the cardinal retry of M `0x140FA4090` re-runs the same rays
///    in a still view and is folded in);
/// 4. on a hit, `sample_air_probes(P, 30)`: a surface nearer than `max(2,
///    2r)` or than the closest probe keeps its lobes and takes the probes'
///    SH and peak; else the probes' sample replaces it;
/// 5. a pure air-probe sample lit by the sun on a vehicle: sun visibility 1
///    (`DoesUseAccurateSunBehavior`, M `0x1404EFB30`; bipeds' unit field
///    +1180 is not decoded);
/// 6. a surface sample: `RemoveHemisphereFromSHTerms(SH, normal)`.
///
/// The surface distance is taken from the object origin to the hit
/// `[inferred: lights_distant's out-parameter not read]`.
pub fn halo4_object_sample(ctx: &Halo4ObjectLightingContext<'_>, object: &CreatedObject) -> (Halo4LightingSource, Option<Halo4Sample>) {
    let level = ctx.level;
    let Some(p) = level.scenario.placements.get(object.placement as usize) else { return (Halo4LightingSource::None, None) };
    let at = p.position;
    let d = ctx.inputs.definitions.get(object.placement as usize).copied().flatten().unwrap_or_default();
    let finish = |source: Halo4LightingSource, mut s: Halo4Sample| -> (Halo4LightingSource, Option<Halo4Sample>) {
        if !s.pure_air_probe {
            s.sh = remove_hemisphere_from_sh(&s.sh, s.normal);
        }
        (source, Some(s))
    };
    // 1.
    if level.scenario.lightmap.is_some()
        && let Some(name) = ctx.inputs.airprobe_names.get(object.placement as usize).cloned().flatten()
        && let Some(probe) = named_probe(&ctx.probes, &name, at)
        && let Some(s) = halo4_sample_one_air_probe(probe, at, ctx.sampling)
    {
        return finish(Halo4LightingSource::NamedAirProbe, s);
    }
    // 2.
    let probe_first = d.has_model && (d.model_airprobe_first || d.samples_lightprobes_only || p.kind == ObjectType::Machine);
    if probe_first && let (Some(s), _) = halo4_blend_air_probes(&ctx.probes, at, f32::MAX, ctx.sampling) {
        return finish(Halo4LightingSource::ProbeFirst, s);
    }
    // 3.
    let up = euler_basis(p.rotation)[2];
    let radius = p.bounds.map_or(0.0, |(_, r)| r * p.scale_or_one());
    let rays = reach_object_rays(
        p.kind,
        &ReachDefinitionLighting {
            search_cardinal_on_failure: d.search_cardinal,
            always_on_ceiling: d.always_on_ceiling,
            flying: d.flying,
            ..ReachDefinitionLighting::default()
        },
        up,
        radius,
        true,
    );
    let mut surface = None;
    for (offset, v) in rays {
        let start = RealPoint3d { x: at.x + offset[0], y: at.y + offset[1], z: at.z + offset[2] };
        let (outcome, s) = halo4_sample(level, ctx.mappings, ctx.sampling, start, RealVector3d { i: v[0], j: v[1], k: v[2] });
        if !outcome.failed()
            && let Some(s) = s
        {
            surface = Some(s);
            break;
        }
    }
    let Some(mut s) = surface else {
        return match halo4_blend_air_probes(&ctx.probes, at, f32::MAX, ctx.sampling) {
            (Some(s), _) => finish(Halo4LightingSource::AirProbesAfterRays, s),
            _ => (Halo4LightingSource::None, None),
        };
    };
    // 4.
    let mut source = Halo4LightingSource::SurfaceWithProbeSh;
    if let (Some(probe), closest) = halo4_blend_air_probes(&ctx.probes, at, BLEND_AIR_PROBE_RADIUS, ctx.sampling) {
        let hit_distance = s.position.distance_to(at);
        if hit_distance <= (2.0 * radius).max(2.0) || hit_distance <= closest {
            s.sh = probe.sh;
            s.probe_peak = probe.probe_peak;
            s.pure_air_probe = false;
        } else {
            s = probe;
            source = Halo4LightingSource::SurfaceReplacedByProbes;
        }
    }
    // 5.
    if s.pure_air_probe && p.kind == ObjectType::Vehicle && s.analytical_light_index() == SUN_ANALYTICAL_LIGHT {
        s.sun_visibility = Some(1.0);
    }
    finish(source, s)
}

/// The object's lighting: a lighting parent's when it has one, the cleared
/// sample for a sky, the frame defaults when no active BSP has a lightmap,
/// else [`halo4_object_sample`] turned into the constants of
/// `setup_object_lighting_for_pass` (2-h4 §2.6). `sky` says the placement
/// is a scenario sky object.
pub fn halo4_object_lighting(ctx: &Halo4ObjectLightingContext<'_>, object: &CreatedObject, sky: bool) -> Halo4ObjectLight {
    halo4_object_lighting_at_depth(ctx, object, sky, 0, false)
}

/// `own_probe`: a child with [`Halo4DefinitionLighting::own_lightprobe`]
/// takes its parent's sample without the authored probe's blend.
fn halo4_object_lighting_at_depth(ctx: &Halo4ObjectLightingContext<'_>, object: &CreatedObject, sky: bool, depth: u32, own_probe: bool) -> Halo4ObjectLight {
    if !ctx.sampling.any_lightmap() {
        return Halo4ObjectLight::default_lighting(Halo4LightingSource::DefaultLighting);
    }
    let Some(p) = ctx.level.scenario.placements.get(object.placement as usize) else { return Halo4ObjectLight::default_lighting(Halo4LightingSource::None) };
    if depth < 8
        && let Some(parent) = parent_object(ctx.level, p)
    {
        let own = own_probe || ctx.inputs.definitions.get(object.placement as usize).copied().flatten().is_some_and(|d| d.own_lightprobe);
        let l = halo4_object_lighting_at_depth(ctx, parent, false, depth + 1, own);
        return Halo4ObjectLight { source: Halo4LightingSource::Parent, ..l };
    }
    let (source, sample) = if sky { (Halo4LightingSource::Sky, Some(Halo4Sample::cleared(p.position))) } else { halo4_object_sample(ctx, object) };
    let Some(s) = sample else {
        let cleared = Halo4Sample::cleared(p.position);
        return Halo4ObjectLight {
            vmf: cleared.vmf,
            sample: Some(cleared),
            ..Halo4ObjectLight::default_lighting(source)
        };
    };
    let c = s.confidence();
    let mut sh = s.sh.map(|ch| ch.map(|v| v * c));
    let mut a = 1.0;
    let own = own_probe || ctx.inputs.definitions.get(object.placement as usize).copied().flatten().is_some_and(|d| d.own_lightprobe);
    let unit_like = matches!(p.kind, ObjectType::Biped | ObjectType::Vehicle) && !own;
    if unit_like && let Some(bsp) = s.bsp {
        let pair = ctx.authored.get(usize::from(bsp));
        let probe = pair.and_then(|(plain, vehicle)| if p.kind == ObjectType::Vehicle { (*vehicle).or(*plain) } else { *plain });
        if let Some(probe) = probe {
            a = probe.generated_scale;
            for ch in 0..3 {
                for k in 0..9 {
                    sh[ch][k] = probe.authored_scale * probe.sh[ch][k] + sh[ch][k] * probe.generated_scale;
                }
            }
        }
    }
    let mut vmf = s.vmf;
    for k in 0..3 {
        vmf[1][k] *= a;
        vmf[3][k] *= a;
    }
    let sun = s.bsp.and_then(|b| ctx.sampling.bsp(b)?.lighting.sun).map(|(dir, i)| (dir, i.map(|v| v * a)));
    let analytic = s.analytic.filter(|l| !l.is_sun).map(|mut l| {
        l.colour = l.colour.map(|v| v * a);
        l
    });
    Halo4ObjectLight {
        source,
        vmf,
        sh,
        sh_normal: [-s.normal[0], -s.normal[1], -s.normal[2]],
        sh_gate: c != 1.0,
        confidence: c,
        sun,
        analytic,
        minimum_direct: MINIMUM_DIRECT_UNDER_SHADOW,
        sample: Some(s),
    }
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
// Which objects cast a shadow

/// `RenderObjectGetShadowTypeFromObjectDefinition`'s result, the game's
/// `ObjectShadowType` (H4 X360 debug 0x83ABF928): which of the dynamic and
/// lightmap shadows an object casts — `render_object_has_dynamic_shadow` is
/// types 1 and 2, `render_object_has_lightmap_shadow` types 2, 3 and 4.
/// [`Self::LightmapBlob`] (type 4) is the blob shadow
/// (`render_object_has_blob_shadow`), drawn in its own resolution-throttled
/// pass; a BSP flagged "make all shadows blob" treats every object so.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowType {
    None = 0,
    Dynamic = 1,
    DynamicAndLightmap = 2,
    /// No `lightmap shadow mode` gives it with no cinematic or object flags.
    Lightmap = 3,
    LightmapBlob = 4,
}

impl ShadowType {
    /// Types 2, 3 and 4: the third-person (lightmap) shadow.
    pub fn has_lightmap(self) -> bool {
        matches!(self, Self::DynamicAndLightmap | Self::Lightmap | Self::LightmapBlob)
    }

    /// Types 1 and 2: the dynamic shadow.
    pub fn has_dynamic(self) -> bool {
        matches!(self, Self::Dynamic | Self::DynamicAndLightmap)
    }
}

/// `RenderObjectGetShadowTypeFromObjectDefinition` (X360 `0x83ABF928`; MCC
/// sapien `0x140BD48B0`, its object-index twin `0x140BD4780`; the older
/// `0x1408A64A0` cite does not resolve in sapien and is likely tag_test's)
/// with no cinematic and no object flags, which matches the game case by
/// case (`ida_q_halo4.md` §1): by object type,
/// `default` gives bipeds and vehicles both shadows, weapons and crates the
/// blob, machines the dynamic one; `always` and `blur` both shadows for
/// every type but equipment, projectiles and sound scenery (the type
/// bits 3, 5 and 10, `ida_q_halo4.md` §1); `never` and `does not cast shadow` none. No mode gives type 3.
/// Not modelled: the object data flag 14 (`0x4000`), which also gives
/// none, and the cinematic override (under a cinematic, object flag 19
/// gives 2, or 1 when `CinematicGetDisableLightmapShadows`).
/// Halo 3's rule is [`casts_lightmap_shadow`](crate::render::render_objects_static_lighting::casts_lightmap_shadow).
pub fn halo4_shadow_type(kind: ObjectType, mode: LightmapShadowMode, does_not_cast_shadow: bool) -> ShadowType {
    if does_not_cast_shadow {
        return ShadowType::None;
    }
    match mode {
        LightmapShadowMode::Default => match kind {
            ObjectType::Biped | ObjectType::Vehicle => ShadowType::DynamicAndLightmap,
            ObjectType::Weapon | ObjectType::Crate => ShadowType::LightmapBlob,
            ObjectType::Machine => ShadowType::Dynamic,
            _ => ShadowType::None,
        },
        LightmapShadowMode::Always | LightmapShadowMode::Blur if !matches!(kind, ObjectType::Equipment | ObjectType::Projectile | ObjectType::SoundScenery) => ShadowType::DynamicAndLightmap,
        _ => ShadowType::None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::geometry_sampling_halo4::sh_evaluate;

    /// One authored light's SH is `XMSHEvalDirection` along its angles ×
    /// intensity × colour: front-back 0 points along +x (the band-1 x term
    /// alone, `−0.4886`), front-back 90 at direction 0 along −z; a black
    /// light adds nothing (the control).
    #[test]
    fn an_authored_light_adds_its_direction_times_its_colour() {
        let sh = authored_light_sh(30.0, 0.0, [1.0, 0.5, 0.0], 2.0);
        assert!((sh[0][0] - 0.282_094_8 * 2.0).abs() < 1e-6);
        assert!((sh[0][3] + 0.488_602_52 * 2.0).abs() < 1e-5 && sh[0][1].abs() < 1e-6 && sh[0][2].abs() < 1e-6);
        assert!((sh[1][3] - sh[0][3] * 0.5).abs() < 1e-6);
        assert!(sh[2].iter().all(|v| *v == 0.0));
        let down = authored_light_sh(0.0, 90.0, [1.0; 3], 1.0);
        assert!((down[0][2] + 0.488_602_52).abs() < 1e-5, "{:?}", down[0]);
        assert!(authored_light_sh(45.0, 45.0, [0.0; 3], 10.0).iter().flatten().all(|v| *v == 0.0));
    }

    /// H2AMP's one material with `allways own lightprobe (weapons only)`
    /// reads as set; a sibling skin (the control) does not.
    #[test]
    fn the_own_lightprobe_flag_reads_from_the_material() {
        use crate::scenario::scenario_ai_shapes::tests::kit;
        use blam_tags::game::GameId;
        let Some(k) = kit(GameId::Halo2Amp) else {
            eprintln!("BLAM_TEST_H2AEK unset, skipped");
            return;
        };
        let at = |name: &str| TagReference { group: Some(u32::from_be_bytes(*b"mat ")), path: format!("objects\\weapons\\h2a_rocket_launcher\\materials\\{name}\\{name}") };
        let mut warnings = Vec::new();
        assert!(material_has_own_lightprobe(&k, &at("h2a_rocket_launcher_chromablue"), &mut warnings), "{warnings:?}");
        assert!(!material_has_own_lightprobe(&k, &at("h2a_rocket_launcher_blacktiger"), &mut warnings), "control");
        assert!(warnings.is_empty(), "{warnings:?}");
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

    /// The type table: bipeds and vehicles cast, weapons and crates take
    /// the blob, machines only a dynamic shadow; `always` anything but
    /// equipment and sound scenery. The controls: `never`, `does not cast
    /// shadow`, scenery by default, and Halo 3's rule, which casts no crate.
    #[test]
    fn crates_cast_the_blob_shadow_halo_3_never_drew() {
        use LightmapShadowMode as M;
        assert_eq!(halo4_shadow_type(ObjectType::Biped, M::Default, false), ShadowType::DynamicAndLightmap);
        assert_eq!(halo4_shadow_type(ObjectType::Crate, M::Default, false), ShadowType::LightmapBlob);
        assert_eq!(halo4_shadow_type(ObjectType::Weapon, M::Default, false), ShadowType::LightmapBlob);
        assert_eq!(halo4_shadow_type(ObjectType::Machine, M::Default, false), ShadowType::Dynamic);
        assert_eq!(halo4_shadow_type(ObjectType::Scenery, M::Always, false), ShadowType::DynamicAndLightmap);
        assert_eq!(halo4_shadow_type(ObjectType::Equipment, M::Always, false), ShadowType::None);
        assert_eq!(halo4_shadow_type(ObjectType::SoundScenery, M::Blur, false), ShadowType::None);
        assert_eq!(halo4_shadow_type(ObjectType::Biped, M::Never, false), ShadowType::None);
        assert_eq!(halo4_shadow_type(ObjectType::Vehicle, M::Default, true), ShadowType::None);
        assert_eq!(halo4_shadow_type(ObjectType::Scenery, M::Default, false), ShadowType::None);
        assert!(!ShadowType::Dynamic.has_lightmap() && ShadowType::Dynamic.has_dynamic());
        assert!(ShadowType::DynamicAndLightmap.has_lightmap() && ShadowType::DynamicAndLightmap.has_dynamic());
        assert!(ShadowType::Lightmap.has_lightmap() && !ShadowType::Lightmap.has_dynamic());
        assert!(ShadowType::LightmapBlob.has_lightmap() && !ShadowType::LightmapBlob.has_dynamic());
        assert!(!ShadowType::None.has_lightmap() && !ShadowType::None.has_dynamic());
        let halo3 = crate::render::render_objects_static_lighting::casts_lightmap_shadow(ObjectType::Crate, M::Default, false);
        assert!(!halo3, "the control: Halo 3 casts no crate");
    }
}

// Halo 4's default lighting around an object with no level (from Baboon's
// h4/lighting): the cleared probe, Light Follows Camera's turned lobes and the
// self-illumination scale. The lobes are `scenario_lightmap_halo4::
// DEFAULT_LIGHTING` (`s_dual_vmf_basis::SetDefaultLighting`, X360 0x82A3CF50,
// MCC `sub_1408E6B70`).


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
/// their colours and the energy stay the game's. Halo 4's lobes are both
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
    use crate::render::camera_fx_settings_halo4::h4_exposure;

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
    /// whatever the scene's: `illum · e` is `2^1.5 / 1.4938` at any stops.
    #[test]
    fn self_illumination_holds_its_preferred_exposure() {
        let held = 1.5f32.exp2() * h4_exposure(0.0);
        for stops in [-2.0, 0.0, 1.0, 2.0] {
            let self_illum = h4_illum_scale(stops) * h4_exposure(stops);
            assert!((self_illum - held).abs() < 1e-5, "{stops}: {self_illum}");
        }
        assert!(
            h4_illum_scale(2.0) < h4_illum_scale(0.0),
            "it takes back what the scene's exposure adds"
        );
    }
}
