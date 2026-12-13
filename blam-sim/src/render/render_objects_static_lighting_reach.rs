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
use blam_tags::fields::TagFieldType;
use blam_tags::math::{RealPoint3d, RealVector3d};

use crate::geometry::geometry_sampling::{LevelSampling, object_struct, read_tag};
use crate::geometry::geometry_sampling_reach::{ReachSampleOutcome, ReachSampling, reach_sample, reach_sample_air_probes, reach_sky_lighting_at_point};
use crate::objects::object_placement::{CreatedObject, ObjectType};
use crate::render::render_objects_static_lighting::{RAYCAST_SIDEWAYS, euler_basis, object_lighting_inputs_load};
use crate::scenario::scenario::Placement;
use crate::scenario::scenario_constants::BspMask;
use crate::scenario::scenario_lightmap_reach::{VmfTerms, reach_probe};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::{TagProvider, TagRef};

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

fn definition_lighting(p: &mut dyn TagProvider, definition: &TagRef, warnings: &mut Vec<String>) -> Option<ReachDefinitionLighting> {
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
pub fn reach_object_lighting_inputs_load(p: &mut dyn TagProvider, level: &Level) -> ReachObjectLightingInputs {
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

fn scale(v: [f32; 3], k: f32) -> [f32; 3] {
    [v[0] * k, v[1] * k, v[2] * k]
}

/// The rays of `lights_distant_lighting_at_point_new` (X `0x82BD1760`;
/// 2-reach §2.4), each `(start offset, vector)` from the object origin,
/// `r = max(radius, 0.05)`, `R = max(r, 0.4)`.
pub fn reach_object_rays(kind: ObjectType, d: &ReachDefinitionLighting, up: [f32; 3], radius: f32, big_vehicle_center: bool) -> Vec<([f32; 3], [f32; 3])> {
    let r = radius.max(0.05);
    let big_r = r.max(0.4);
    let (down, z) = ([0.0, 0.0, -1.0], [0.0, 0.0, 1.0]);
    let neg_up = scale(up, -1.0);
    if d.search_cardinal_on_failure {
        return RAYCAST_SIDEWAYS.iter().map(|v| ([0.0; 3], scale(*v, r))).collect();
    }
    if d.always_on_ceiling {
        return vec![(scale(down, 0.1 * r), scale(z, 3.0 * big_r))];
    }
    if d.flying {
        return vec![([0.0; 3], scale(down, 2.0 * big_r)), ([0.0; 3], scale(z, 2.0 * big_r))];
    }
    if matches!(kind, ObjectType::Scenery | ObjectType::Biped) {
        return vec![([0.0; 3], scale(neg_up, 3.0 * big_r)), (scale(up, r), scale(neg_up, 4.0 * big_r)), (scale(z, r), scale(down, 10.0 * big_r))];
    }
    let lift = if kind == ObjectType::Vehicle && r > 2.0 && big_vehicle_center { 0.1 * r } else { r };
    vec![(scale(z, lift), scale(down, 10.0 * big_r))]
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
