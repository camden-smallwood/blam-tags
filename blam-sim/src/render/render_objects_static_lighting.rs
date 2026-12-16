//! Object lighting in a level: one lighting state per root object, chosen by
//! a fixed order (Ares `render/render_objects_static_lighting.cpp`
//! `object_update_cached_render_lighting` `:821`, G `0x18028B678` ✓; the
//! order is `lights_prepare_for_object_static_new`, Ares
//! `objects/object_lights.cpp:178`, G `0x1803AE77C` ✓). Package E-G.
//!
//! The first hit wins (2-h3 §2.1):
//!
//! 1. model flag `model use sky lighting` → the sky probe;
//! 2. model flag `model use airprobe lighting` → the air probe blend;
//! 3. the placement's `light airprobe name` → that air probe (`all` → the
//!    blend);
//! 4. the object's stored probe: scenery → the `Lbsp`'s `scenery probes`,
//!    machine → its `device machine probes[i].probes[0]` (MCC reads the
//!    per-BSP tag, G `0x1803AE77C`, `0x18022B708`);
//! 5. rays onto the structure and one lightmap texel
//!    ([`crate::geometry::geometry_sampling::sample`]);
//! 6. the air probe blend; 7. the sky probe;
//! 8. otherwise the default sample, with no dominant light.
//!
//! A static preview takes the first sample only: an object that does not
//! move never refreshes, and the first sample snaps (`object_refresh_lighting`
//! Ares `:1313`).
//!
//! A ray meets the placed scenery, machines and giants first when the
//! caller hands their collision ([`ObjectLightingInputs::objects`]) and takes
//! the met object's lighting when that object was lit first: the game lights
//! objects as it collects them from each cluster's object list, which is
//! head-inserted, so in reverse creation order ([`objects_lighting_sampled`]).
//!
//! Not modelled: the met object's `radiance transfer interior` volume samples
//! (pelican, phantom, scarab), cinematic lighting, first-person objects, flying bipeds and creatures
//! (their movement state is run-time), the object header flag that skips the
//! stored probe (taken as clear).

// SH terms are indexed by channel and term.
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::tag_files::tag_fields::TagFieldType;
use blam_tags::math::{RealEulerAngles3d, RealPoint3d, RealVector3d};

use crate::geometry::geometry_sampling::{
    LevelSampling, SampleOutcome, Sh9Light, default_sky_lightprobe, geometry_test_flags, level_airprobes, object_struct, read_tag, sample,
    sample_air_probes,
};
use crate::objects::object_placement::{CreatedObject, ObjectKinds, ObjectType};
use crate::physics::collisions::{LeafLocator, ObjectColliders, ObjectHit};
use crate::scenario::scenario::{Placement, PlacementSource};
use crate::scenario::scenario_constants::BspMask;
use crate::scenario::scenario_lightmap::ObjectProbe;
use crate::scenario::scenario_zone_sets::BspSelection;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::{BackendTags, TagRef};
use crate::math::real_math::scaled as scale;

/// What an object's definition says about its lighting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DefinitionLighting {
    /// Model flag bit 3, `model use sky lighting`.
    pub use_sky_lighting: bool,
    /// Model flag bit 5, `model use airprobe lighting`.
    pub use_airprobe_lighting: bool,
    /// Object flag `search cardinal direction lightmaps on failure`
    /// (`_object_searches_lightmaps_on_failure_bit`).
    pub search_cardinal_on_failure: bool,
    /// A vehicle whose physics type is in mask 0x94 (human plane, alien
    /// fighter, vtol: `vehicle_get_type`, Ares `object_lights.cpp:338`).
    pub flying: bool,
}

/// Which rule lit an object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightingSource {
    /// A copy of its ultimate parent's.
    Parent,
    Sky,
    AirProbes,
    NamedAirProbe,
    SceneryProbe,
    MachineProbe,
    Ray,
    /// Nothing succeeded: the default sample.
    Default,
}

/// Which rules [`object_lighting`] may use: all by default; a gate turns the
/// stored ones off to see what the rays give.
#[derive(Debug, Clone, Copy)]
pub struct ObjectLightingOptions {
    pub stored_probes: bool,
    pub air_probes: bool,
}

impl Default for ObjectLightingOptions {
    fn default() -> Self {
        ObjectLightingOptions { stored_probes: true, air_probes: true }
    }
}

/// What object lighting reads beyond the [`Level`] and its
/// [`LevelSampling`]: per placement its definition's flags and its `light
/// airprobe name`; the scenario's `big vehicle use center point for light
/// sampling` flag.
#[derive(Debug, Clone, Default)]
pub struct ObjectLightingInputs {
    /// Per [`crate::scenario::scenario::ScenarioModel::placements`] index.
    pub definitions: Vec<Option<DefinitionLighting>>,
    /// Per placement index.
    pub airprobe_names: Vec<Option<String>>,
    pub big_vehicle_use_center_point: bool,
    pub options: ObjectLightingOptions,
    /// The placed objects' collision, which the rays meet (`sample` with
    /// `ignore_all_objects` false); `None` tests the structure alone.
    pub objects: Option<Arc<dyn ObjectColliders>>,
    pub warnings: Vec<String>,
}

/// The scenario block that holds a type's placements, in the scenario and in
/// its resources (`scenario_*_resource`).
fn block_names(kind: ObjectType) -> Option<(&'static str, &'static str)> {
    Some(match kind {
        ObjectType::Scenery => ("scenery", "scenerys"),
        ObjectType::Biped => ("bipeds", "bipeds"),
        ObjectType::Vehicle => ("vehicles", "vehicles"),
        ObjectType::Equipment => ("equipment", "equipments"),
        ObjectType::Weapon => ("weapons", "weapons"),
        ObjectType::Machine => ("machines", "machines"),
        ObjectType::Terminal => ("terminals", "terminals"),
        ObjectType::Control => ("controls", "controls"),
        ObjectType::SoundScenery => ("sound scenery", "sound_scenerys"),
        ObjectType::Crate => ("crates", "crates"),
        ObjectType::Creature => ("creatures", "creatures"),
        ObjectType::Giant => ("giants", "giants"),
        ObjectType::EffectScenery => ("effect scenery", "effect_scenerys"),
        ObjectType::ArgDevice => ("arg devices", "arg devices"),
        _ => return None,
    })
}

/// A definition's lighting flags: its object struct's flags, its model's
/// flags and, for a vehicle, its physics type.
fn definition_lighting(p: &BackendTags, definition: &TagRef, warnings: &mut Vec<String>) -> Option<DefinitionLighting> {
    let tag = read_tag(p, definition, warnings)?;
    let root = tag.root();
    let object = object_struct(root, 0)?;
    let names = |s: &TagStruct<'_>, field: &str| s.read_flag_names(field).unwrap_or_default().into_iter().map(|(_, n)| n).collect::<Vec<_>>();
    let search_cardinal_on_failure = names(&object, "flags").iter().any(|n| n == "search cardinal direction lightmaps on failure");
    let flying = definition.group == "vehicle" && vehicle_physics_type(&root).is_some_and(|t| t < 32 && (1u32 << t) & 0x94 != 0);
    let model = tag_ref_field(&object, "model");
    drop(tag);
    let mut out = DefinitionLighting { search_cardinal_on_failure, flying, ..DefinitionLighting::default() };
    if let Some(model) = model.and_then(|m| read_tag(p, &m, warnings)) {
        let flags = names(&model.root(), "flags");
        out.use_sky_lighting = flags.iter().any(|n| n == "model use sky lighting");
        out.use_airprobe_lighting = flags.iter().any(|n| n == "model use airprobe lighting");
    }
    Some(out)
}

/// The index of a vehicle's first non-empty `physics types` block, in the
/// order of `e_vehicle_type` (tank, jeep, plane, alien scout, alien fighter,
/// turret, mantis, vtol, chopper, guardian).
fn vehicle_physics_type(root: &TagStruct<'_>) -> Option<u32> {
    let types = root.field("physics types").and_then(|f| f.as_struct())?;
    types.fields().filter(|f| f.field_type() == TagFieldType::Block).position(|f| f.as_block().is_some_and(|b| !b.is_empty())).map(|i| i as u32)
}

/// Each placement's `object data/light airprobe name`, read from the tag its
/// placement came from.
fn airprobe_names(p: &BackendTags, level: &Level, warnings: &mut Vec<String>) -> Vec<Option<String>> {
    let m = &level.scenario;
    let mut out = vec![None; m.placements.len()];
    // Placements by the tag they came from.
    let mut by_source: Vec<(PlacementSource, Vec<usize>)> = Vec::new();
    for (i, pl) in m.placements.iter().enumerate() {
        match by_source.iter_mut().find(|(s, _)| *s == pl.source) {
            Some((_, v)) => v.push(i),
            None => by_source.push((pl.source, vec![i])),
        }
    }
    for (source, indices) in by_source {
        let (r, resource) = match source {
            PlacementSource::Scenario => (TagRef { group: "scenario".into(), path: m.path.clone() }, false),
            PlacementSource::Merged(k) => match m.merges.sources.get(k as usize) {
                Some(s) => (TagRef { group: s.group.clone(), path: s.path.clone() }, s.group != "scenario"),
                None => continue,
            },
        };
        let Some(tag) = read_tag(p, &r, warnings) else { continue };
        let root = tag.root();
        for i in indices {
            let pl = &m.placements[i];
            let Some((scenario_block, resource_block)) = block_names(pl.kind) else { continue };
            let block = if resource { resource_block } else { scenario_block };
            out[i] = root
                .field(block)
                .and_then(|f| f.as_block())
                .and_then(|b| b.element(pl.block_index as usize))
                .and_then(|e| e.field_path("object data").and_then(|f| f.as_struct()).and_then(|o| o.read_string_id("light airprobe name")));
        }
    }
    out
}

/// Everything [`object_lighting`] reads beyond the level and its sampling,
/// each definition read once.
pub fn object_lighting_inputs_load(p: &BackendTags, level: &Level) -> ObjectLightingInputs {
    let mut warnings = Vec::new();
    let m = &level.scenario;
    let mut cache: HashMap<(String, String), Option<DefinitionLighting>> = HashMap::new();
    let mut definitions = vec![None; m.placements.len()];
    for o in &level.objects {
        let Some(def) = m.placements.get(o.placement as usize).and_then(|pl| pl.definition.as_ref()) else { continue };
        let key = (def.group.clone(), def.path.to_ascii_lowercase());
        let lighting = *cache.entry(key).or_insert_with(|| definition_lighting(p, def, &mut warnings));
        definitions[o.placement as usize] = lighting;
    }
    let names = airprobe_names(p, level, &mut warnings);
    let big_vehicle_use_center_point = read_tag(p, &TagRef { group: "scenario".into(), path: m.path.clone() }, &mut warnings)
        .and_then(|t| t.root().read_flag_names("flags"))
        .is_some_and(|f| f.iter().any(|(_, n)| n.contains("big vehicle use center point")));
    ObjectLightingInputs {
        definitions,
        airprobe_names: names,
        big_vehicle_use_center_point,
        options: ObjectLightingOptions::default(),
        objects: None,
        warnings,
    }
}

/// Forward, left and up from yaw, pitch and roll (H3 G `0x1800A1540`).
pub fn euler_basis(rotation: RealEulerAngles3d) -> [[f32; 3]; 3] {
    let (sy, cy) = rotation.yaw.sin_cos();
    let (sp, cp) = rotation.pitch.sin_cos();
    let (sr, cr) = rotation.roll.sin_cos();
    [
        [cy * cp, sy * cr - sp * sr * cy, sp * cr * cy + sy * sr],
        [-sy * cp, sp * sr * sy + cy * cr, cy * sr - sp * cr * sy],
        [-sp, -cp * sr, cp * cr],
    ]
}

/// An object's bounding sphere in the world (`object_get_bounding_sphere`):
/// the definition's `bounding offset` through the rotation and scale, its
/// radius × scale; the position and 0 without bounds.
pub fn bounding_sphere(position: RealPoint3d, rotation: RealEulerAngles3d, scale: f32, bounds: Option<(RealPoint3d, f32)>) -> (RealPoint3d, f32) {
    let Some((offset, radius)) = bounds else { return (position, 0.0) };
    let [forward, left, up] = euler_basis(rotation);
    let pos = [position.x, position.y, position.z];
    let at = |k: usize| pos[k] + scale * (offset.x * forward[k] + offset.y * left[k] + offset.z * up[k]);
    (RealPoint3d { x: at(0), y: at(1), z: at(2) }, radius * scale)
}

/// A placement's bounding sphere, from the bounds the level load read.
pub fn placement_bounding_sphere(p: &Placement) -> (RealPoint3d, f32) {
    bounding_sphere(p.position, p.rotation, p.scale_or_one(), p.bounds)
}

/// The sideways rays (`lightmap_sample_raycast_sideways`, Ares
/// `object_lights.cpp:162`, G `0x180F41DD0`).
pub const RAYCAST_SIDEWAYS: [[f32; 3]; 9] = [
    [-10.0, 0.0, -5.0],
    [10.0, 0.0, -5.0],
    [0.0, -10.0, -5.0],
    [0.0, 10.0, -5.0],
    [0.0, 0.0, -40.0],
    [-10.0, 0.0, 5.0],
    [10.0, 0.0, 5.0],
    [0.0, -10.0, 5.0],
    [0.0, 10.0, 5.0],
];

/// How the rays went (`_distant_lighting_result_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DistantResult {
    Success,
    Failure,
    HitButFailure,
}

/// The rays of `lights_distant_lighting_at_point_new` (Ares `:455`, G
/// `0x1803AEC3C` ✓), each `(start offset, vector)` from the bounding centre:
/// sideways from `c − 0.001·v`; flying down and up 2R; a dead biped down 10R,
/// −up 3R, −up 4R; scenery or biped −up 3R, −up 4R, down 10R; anything else
/// down 10R from `+Z·r` (`+Z·0.1r` for a big vehicle under the scenario
/// flag).
fn ray_set(kind: ObjectType, dead: bool, up: [f32; 3], flying: bool, sideways: bool, radius: f32, big_vehicle_center: bool) -> Vec<([f32; 3], [f32; 3])> {
    if sideways {
        return RAYCAST_SIDEWAYS.iter().map(|v| (scale(*v, -0.001), *v)).collect();
    }
    let r = radius.max(0.05);
    let big_r = r.max(0.4);
    let (down, z) = ([0.0, 0.0, -1.0], [0.0, 0.0, 1.0]);
    let neg_up = scale(up, -1.0);
    if flying {
        vec![([0.0; 3], scale(down, big_r * 2.0)), ([0.0; 3], scale(z, big_r * 2.0))]
    } else if kind == ObjectType::Biped && dead {
        let v1 = scale(neg_up, big_r * 3.0);
        vec![(scale(z, r), scale(down, big_r * 10.0)), (scale(v1, -0.01), v1), (scale(up, r), scale(neg_up, big_r * 4.0))]
    } else if matches!(kind, ObjectType::Scenery | ObjectType::Biped) {
        let v0 = scale(neg_up, big_r * 3.0);
        vec![(scale(v0, -0.01), v0), (scale(up, r), scale(neg_up, big_r * 4.0)), (scale(z, r), scale(down, big_r * 10.0))]
    } else {
        let lift = if kind == ObjectType::Vehicle && r > 2.0 && big_vehicle_center { r * 0.1 } else { r };
        vec![(scale(z, lift), scale(down, big_r * 10.0))]
    }
}

/// The objects a light ray meets: `geometry_test_vector` ORs objects,
/// scenery, machines and giants (`| 0x2181`, halo3.dll 0x180228A76) into its
/// test when `sample` is asked not to ignore every object, as
/// `lights_distant_lighting_at_point_new` asks (0x1803AF1D7).
pub const LIGHT_RAY_OBJECTS: ObjectKinds =
    ObjectKinds::of(ObjectType::Scenery).union(ObjectKinds::of(ObjectType::Machine)).union(ObjectKinds::of(ObjectType::Giant));

/// Which other objects' lighting a sample may copy: `lit(j)` is object `j`'s
/// lighting when it is valid (lit before this one), else `None`.
pub type LitObjects<'a> = &'a dyn Fn(u32) -> Option<Sh9Light>;

/// The object of [`ObjectLightingInputs::objects`] a ray meets before the
/// structure and instances, passing through `this` (`collision_test_vector`
/// keeps the nearest of all).
fn object_before_structure(level: &Level, sampling: &LevelSampling, inputs: &ObjectLightingInputs, this: Option<u32>, start: RealPoint3d, v: RealVector3d) -> Option<ObjectHit> {
    let objects = inputs.objects.as_ref()?;
    let hit = objects.test_vector_ignoring([start.x, start.y, start.z], [v.i, v.j, v.k], LIGHT_RAY_OBJECTS, this)?;
    let structure = level.collision.test_vector(level.active, start, v, geometry_test_flags(sampling));
    structure.is_none_or(|s| hit.t < s.t).then_some(hit)
}

/// The rays in order until one samples (`lights_distant_lighting_at_point_new`).
/// A ray that meets an object first takes that object's lighting when it is
/// valid (`c_geometry_sampler::sample` 0x18022BD70 copies its cached
/// lighting); else the hit fails (`geometry_test_collision_result`,
/// hit_object_but_failed → a hit but failure).
fn distant_lighting(level: &Level, sampling: &LevelSampling, inputs: &ObjectLightingInputs, this: Option<u32>, lit: LitObjects<'_>, center: RealPoint3d, rays: &[([f32; 3], [f32; 3])]) -> (DistantResult, Sh9Light, [f32; 3]) {
    let mut hit_anything = false;
    for &(offset, v) in rays {
        let start = RealPoint3d { x: center.x + offset[0], y: center.y + offset[1], z: center.z + offset[2] };
        let v = RealVector3d { i: v[0], j: v[1], k: v[2] };
        if let Some(hit) = object_before_structure(level, sampling, inputs, this, start, v) {
            match lit(hit.object) {
                // The sample's diffuse is not written on this path.
                Some(light) => return (DistantResult::Success, light, DEFAULT_SAMPLE_DIFFUSE),
                None => {
                    hit_anything = true;
                    continue;
                }
            }
        }
        let (outcome, s) = sample(level, sampling, start, v, true, true);
        match outcome {
            SampleOutcome::Success => return (DistantResult::Success, s.light, s.diffuse),
            SampleOutcome::HitButFailure => hit_anything = true,
            _ => {}
        }
    }
    (if hit_anything { DistantResult::HitButFailure } else { DistantResult::Failure }, Sh9Light::default_sample(), DEFAULT_SAMPLE_DIFFUSE)
}

/// `c_geometry_sampler::m_default_lightprobe_sample`'s `m_diffuse` (Ares
/// `geometry_sampling.cpp:220`): 0.
pub const DEFAULT_SAMPLE_DIFFUSE: [f32; 3] = [0.0; 3];

/// A stored or air probe's sample diffuse: `convert_probe_to_lighting_sample`
/// (Ares `object_lights.cpp:639`) and `sample_air_probes` /
/// `sample_one_air_probe` (`geometry_sampling.cpp:1415`, `:1488`) zero it.
pub const PROBE_SAMPLE_DIFFUSE: [f32; 3] = [0.0; 3];

/// The sky probe of the sky visible from the object's cluster, its dominant
/// light derived; else, when the level has a sky, the default sky probe with
/// contrast 10 (`lights_sky_lighing_at_point_new`, Ares `:688`, G
/// `0x1803AF450` ✓).
/// With the sample's diffuse (`lights_sky_lighing_at_point_new`, Ares
/// `object_lights.cpp:732`, `:758`): 0 for the visible sky's render-model
/// probe, 1 for the default sky probe.
fn sky_lighting(level: &Level, sampling: &LevelSampling, center: RealPoint3d) -> Option<(Sh9Light, [f32; 3])> {
    if let Some(cluster) = level.collision.cluster_at(level.active, center)
        && let Some(sky) = level.portals.visible_sky(cluster).and_then(|s| usize::try_from(s).ok())
        && let Some(probe) = sampling.skies.get(sky).and_then(|s| s.probe)
    {
        return Some((Sh9Light::from_sh(probe), [0.0; 3]));
    }
    (!level.scenario.skies.is_empty()).then(|| (Sh9Light { contrast: 10.0, ..default_sky_lightprobe(sampling) }, [1.0; 3]))
}

/// The zone set's BSPs, for the air probes.
fn zone_set_bsps(level: &Level) -> BspMask {
    match level.selection {
        BspSelection::ZoneSet(z) => level.scenario.zone_sets.get(z as usize).map_or(level.active, |s| s.bsps),
        BspSelection::SingleBsp(_) => level.active,
    }
}

/// Whether a stored probe is this placement's: unique id, type and, when
/// both are set, origin BSP (`object_new`, Ares `objects.cpp:2340`; ODST's
/// match `0x140ACE210` takes the origin BSP when the source is `structure`).
fn probe_matches(probe: &ObjectProbe, p: &Placement, type_name: &str) -> bool {
    probe.unique_id as u32 == p.unique_id
        && probe.object_type.as_deref().is_none_or(|t| t == type_name)
        && match (probe.origin_bsp, p.origin_bsp) {
            (Some(a), Some(b)) => a == u16::from(b),
            _ => true,
        }
}

/// The object's lighting and the rule that gave it.
pub fn object_lighting_traced(level: &Level, sampling: &LevelSampling, inputs: &ObjectLightingInputs, object: &CreatedObject) -> (Sh9Light, LightingSource) {
    let (light, source, _) = object_lighting_at_depth(level, sampling, inputs, object, &|_| None, 0);
    (light, source)
}

/// [`object_lighting_traced`] with the sample's diffuse (`s_geometry_sample::
/// m_diffuse`), which an effect on the object hands its particles with
/// `tint from diffuse texture` (`effect_lightprobe_get_diffuse_tint`): the
/// parent's for a child, 0 for the stored and air probes, the visible sky's
/// probe and the default sample, 1 for the default sky probe, and the hit's
/// albedo for a ray (Ares `object_lights.cpp`, `geometry_sampling.cpp`).
pub fn object_lighting_sampled(level: &Level, sampling: &LevelSampling, inputs: &ObjectLightingInputs, object: &CreatedObject) -> (Sh9Light, LightingSource, [f32; 3]) {
    object_lighting_at_depth(level, sampling, inputs, object, &|_| None, 0)
}

/// [`object_lighting_sampled`] when the objects `lit` gives were lit first:
/// a ray that meets one of them takes its lighting; one met that `lit`
/// leaves out has none yet and fails the ray.
pub fn object_lighting_sampled_after(level: &Level, sampling: &LevelSampling, inputs: &ObjectLightingInputs, object: &CreatedObject, lit: LitObjects<'_>) -> (Sh9Light, LightingSource, [f32; 3]) {
    object_lighting_at_depth(level, sampling, inputs, object, lit, 0)
}

/// Every object of `level`, [`object_lighting_sampled_after`] the objects
/// lit before it, in the game's order: objects are lit as they are collected
/// from each cluster's object list (Ares `visibility_collection_objects.cpp`
/// `:143` → `object_update_cached_render_lighting`), and those lists are
/// head-inserted (`reference_list_add`, Ares `reference_lists.cpp:126`), so
/// the last created comes first. A static object keeps its first sample.
/// Per [`Level::objects`] index.
pub fn objects_lighting_sampled(level: &Level, sampling: &LevelSampling, inputs: &ObjectLightingInputs) -> Vec<(Sh9Light, LightingSource, [f32; 3])> {
    let count = level.objects.len();
    let mut out: Vec<Option<(Sh9Light, LightingSource, [f32; 3])>> = vec![None; count];
    for index in (0..count).rev() {
        let lit = |j: u32| out.get(j as usize).copied().flatten().map(|(light, _, _)| light);
        let sampled = object_lighting_at_depth(level, sampling, inputs, &level.objects[index], &lit, 0);
        out[index] = Some(sampled);
    }
    out.into_iter().map(|l| l.unwrap_or((Sh9Light::default_sample(), LightingSource::Default, DEFAULT_SAMPLE_DIFFUSE))).collect()
}

/// The object's lighting (`object_update_cached_render_lighting`, first
/// sample): a child copies its ultimate parent's; otherwise the order of
/// `lights_prepare_for_object_static_new`; a sample that never succeeds is
/// the default sample.
pub fn object_lighting(level: &Level, sampling: &LevelSampling, inputs: &ObjectLightingInputs, object: &CreatedObject) -> Sh9Light {
    object_lighting_traced(level, sampling, inputs, object).0
}

fn object_lighting_at_depth(level: &Level, sampling: &LevelSampling, inputs: &ObjectLightingInputs, object: &CreatedObject, lit: LitObjects<'_>, depth: u32) -> (Sh9Light, LightingSource, [f32; 3]) {
    let m = &level.scenario;
    let Some(p) = m.placements.get(object.placement as usize) else { return (Sh9Light::default_sample(), LightingSource::Default, DEFAULT_SAMPLE_DIFFUSE) };
    // A child copies its ultimate parent's lighting (G `0x18028B678`).
    if let Some(parent) = &p.parent
        && depth < 8
        && let Some(po) = level.objects.iter().find(|o| m.placements.get(o.placement as usize).is_some_and(|q| q.name == Some(parent.name)))
    {
        let (light, _, diffuse) = object_lighting_at_depth(level, sampling, inputs, po, lit, depth + 1);
        return (light, LightingSource::Parent, diffuse);
    }
    let def = inputs.definitions.get(object.placement as usize).copied().flatten().unwrap_or_default();
    let (center, radius) = placement_bounding_sphere(p);
    let has_lightmap = m.lightmap.is_some();
    let zone = zone_set_bsps(level);

    // 1. Sky lighting.
    if def.use_sky_lighting {
        return match sky_lighting(level, sampling, center) {
            Some((l, diffuse)) => (l, LightingSource::Sky, diffuse),
            None => (Sh9Light::default_sample(), LightingSource::Default, DEFAULT_SAMPLE_DIFFUSE),
        };
    }
    // 2. Air probe lighting.
    if def.use_airprobe_lighting
        && let Some(l) = sample_air_probes(level, zone, center)
    {
        return (l, LightingSource::AirProbes, PROBE_SAMPLE_DIFFUSE);
    }
    // 3. The placement's named air probe.
    let mut matched_airprobe = false;
    if inputs.options.air_probes
        && has_lightmap
        && let Some(name) = inputs.airprobe_names.get(object.placement as usize).and_then(Option::as_ref)
    {
        if name == "all" {
            matched_airprobe = true;
            if let Some(l) = sample_air_probes(level, zone, center) {
                return (l, LightingSource::AirProbes, PROBE_SAMPLE_DIFFUSE);
            }
        } else if let Some(probe) = named_airprobe(level, p, name) {
            return (probe, LightingSource::NamedAirProbe, PROBE_SAMPLE_DIFFUSE);
        }
    }
    // 4. The stored probe, when no air probe was matched.
    if inputs.options.stored_probes
        && has_lightmap
        && !matched_airprobe
        && let Some((l, source)) = stored_probe(level, p, center)
    {
        return (l, source, PROBE_SAMPLE_DIFFUSE);
    }
    // 5. Rays.
    let sideways = def.search_cardinal_on_failure;
    let up = euler_basis(p.rotation)[2];
    let rays = ray_set(p.kind, p.flags.dead, up, def.flying, sideways, radius, inputs.big_vehicle_use_center_point);
    // The ray passes through the object itself (`ignore_object_index`).
    let this = level.objects.iter().position(|o| o.placement == object.placement).and_then(|i| u32::try_from(i).ok());
    let (mut result, mut light, mut diffuse) = distant_lighting(level, sampling, inputs, this, lit, center, &rays);
    if result != DistantResult::Success && !def.flying && sideways {
        (result, light, diffuse) = distant_lighting(level, sampling, inputs, this, lit, center, &rays);
    }
    if result == DistantResult::Success {
        return (light, LightingSource::Ray, diffuse);
    }
    // 6, 7. The air probes, then the sky (no earlier valid lighting: the
    // first sample).
    if inputs.options.air_probes
        && let Some(l) = sample_air_probes(level, zone, center)
    {
        return (l, LightingSource::AirProbes, PROBE_SAMPLE_DIFFUSE);
    }
    match sky_lighting(level, sampling, center) {
        Some((l, diffuse)) => (l, LightingSource::Sky, diffuse),
        None => (Sh9Light::default_sample(), LightingSource::Default, DEFAULT_SAMPLE_DIFFUSE),
    }
}

/// The BSP an object is in, for its `Lbsp`: the one holding its position,
/// else its first BSP.
fn object_bsp(level: &Level, p: &Placement, center: RealPoint3d) -> Option<u8> {
    level.collision.leaf_at(level.active, center).map(|(b, _)| b).or(p.origin_bsp).or_else(|| level.active.iter().next())
}

/// A named air probe: in the object's BSP's `Lbsp`, else in any BSP's
/// (`object_new`, 2-h3 §2.1); its own dominant light, contrast 10
/// (`sample_one_air_probe`, Ares `:1465`).
fn named_airprobe(level: &Level, p: &Placement, name: &str) -> Option<Sh9Light> {
    let (center, _) = placement_bounding_sphere(p);
    let own = object_bsp(level, p, center);
    let mut in_own = level.bsps.iter().filter(|b| Some(b.index) == own).filter_map(|b| b.lightmap.as_ref()).flat_map(|l| l.airprobes.iter());
    let found = in_own.find(|a| a.name == name).or_else(|| level_airprobes(level).find(|a| a.name == name))?;
    found.probe.as_ref().and_then(Sh9Light::from_stored_probe)
}

/// The object's stored probe in its BSP's `Lbsp` (Ares `:254–330`; MCC the
/// per-BSP tag): scenery → `scenery probes`, machine → the first probe of its
/// `device machine probes` entry.
fn stored_probe(level: &Level, p: &Placement, center: RealPoint3d) -> Option<(Sh9Light, LightingSource)> {
    let bsp = object_bsp(level, p, center)?;
    let lightmap = level.bsps.iter().find(|b| b.index == bsp)?.lightmap.as_ref()?;
    match p.kind {
        ObjectType::Scenery => {
            let probe = lightmap.scenery_probes.iter().find(|s| probe_matches(s, p, "scenery"))?;
            Some((Sh9Light::from_stored_probe(probe.probe.as_ref()?)?, LightingSource::SceneryProbe))
        }
        ObjectType::Machine => {
            let probe = lightmap.machine_probes.iter().find(|s| probe_matches(s, p, "machine"))?;
            let (_, first) = probe.positioned.first()?;
            Some((Sh9Light::from_stored_probe(first)?, LightingSource::MachineProbe))
        }
        _ => None,
    }
}

/// The object's stored probe, for a gate: what rule 4 would give it.
pub fn stored_object_probe(level: &Level, object: &CreatedObject) -> Option<Sh9Light> {
    let p = level.scenario.placements.get(object.placement as usize)?;
    let (center, _) = placement_bounding_sphere(p);
    stored_probe(level, p, center).map(|(l, _)| l)
}

/// The rays rule 5 casts for an object, as `(start, whole vector)` in order,
/// for a gate to see what each one hits.
pub fn object_light_rays(level: &Level, inputs: &ObjectLightingInputs, object: &CreatedObject) -> Vec<(RealPoint3d, RealVector3d)> {
    let Some(p) = level.scenario.placements.get(object.placement as usize) else { return Vec::new() };
    let def = inputs.definitions.get(object.placement as usize).copied().flatten().unwrap_or_default();
    let (center, radius) = placement_bounding_sphere(p);
    let up = euler_basis(p.rotation)[2];
    ray_set(p.kind, p.flags.dead, up, def.flying, def.search_cardinal_on_failure, radius, inputs.big_vehicle_use_center_point)
        .into_iter()
        .map(|(o, v)| (RealPoint3d { x: center.x + o[0], y: center.y + o[1], z: center.z + o[2] }, RealVector3d { i: v[0], j: v[1], k: v[2] }))
        .collect()
}

/// The ten lighting constants of one draw, `p/v_lighting_constant_0..9`
/// (`calculate_and_set_ravi_constants_internal`, Ares
/// `render/lighting_interface.cpp:292`, G `0x180298CC4` ✓): 0 = `(r0, g0, b0,
/// 0)`; 1–3 = `(c3, c1, −c2, 0)` for c = r, g, b; 4–6 = `(−c4, c5, c7, 0)`;
/// 7–9 = `(−c8, c8, −√3·c6, √3·c6)`; each × `scale`.
pub fn ravi_constants(l: &Sh9Light, scale: f32) -> [[f32; 4]; 10] {
    let [r, g, b] = &l.sh.0;
    let s3 = 3f32.sqrt();
    let mut out = [[0.0f32; 4]; 10];
    out[0] = [r[0], g[0], b[0], 0.0];
    for (k, c) in [r, g, b].into_iter().enumerate() {
        out[1 + k] = [c[3], c[1], -c[2], 0.0];
        out[4 + k] = [-c[4], c[5], c[7], 0.0];
        out[7 + k] = [-c[8], c[8], -s3 * c[6], s3 * c[6]];
    }
    out.map(|v| v.map(|x| x * scale))
}

// ---------------------------------------------------------------------------
// A placed object's light and lightmap shadow

/// `lightmap shadow mode` (`lightmap_shadow_mode_enum`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LightmapShadowMode {
    #[default]
    Default,
    Never,
    Always,
    Blur,
}

impl LightmapShadowMode {
    /// The definition's `lightmap shadow mode`.
    pub fn read(object: &TagStruct<'_>) -> Self {
        match object.read_enum_option("lightmap shadow mode").as_deref() {
            Some("never") => Self::Never,
            Some("always") => Self::Always,
            Some("blur") => Self::Blur,
            _ => Self::Default,
        }
    }
}

/// `render_object_has_lightmap_shadow` (Ares
/// `render_objects_static_lighting.cpp:645`, G `0x18028B22C`): a root
/// object without the shadowless datum flag nor the definition's `does not
/// cast shadow`; `default` casts for bipeds, vehicles and weapons, `never`
/// never, `always` and `blur` for every type but equipment, projectiles and
/// sound scenery.
pub fn casts_lightmap_shadow(kind: ObjectType, mode: LightmapShadowMode, does_not_cast_shadow: bool) -> bool {
    if does_not_cast_shadow {
        return false;
    }
    match mode {
        LightmapShadowMode::Default => matches!(kind, ObjectType::Biped | ObjectType::Vehicle | ObjectType::Weapon),
        LightmapShadowMode::Never => false,
        // Projectiles are never placed, so no type here names one.
        LightmapShadowMode::Always | LightmapShadowMode::Blur => {
            !matches!(kind, ObjectType::Equipment | ObjectType::SoundScenery)
        }
    }
}

/// One object's lighting, as its draws read it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo3ObjectLight {
    pub sample: Sh9Light,
    /// `p/v_lighting_constant_0..9` at scale 1; a draw under the chocolate
    /// mountain takes [`Self::constants_at`].
    pub constants: [[f32; 4]; 10],
    /// The drawn object's type's `min luminance` in the level's chocolate
    /// mountain (`chocolate_mountain::chocolate_mountain_load`); 0 (off)
    /// without one. The object's own type, its ultimate parent's light (H3
    /// Sapien `0x140815750`).
    pub mountain_min_luminance: f32,
    /// The direction the shadow falls: `normalize(−dominant)`, `(0, 0, −1)`
    /// under 0.01, then `k = min(−|k|, −0.1)` (`object_refresh_lighting`,
    /// Ares `render_objects_static_lighting.cpp:1313`, G `0x18028C2C4`).
    pub shadow_direction: [f32; 3],
}

impl Halo3ObjectLight {
    pub fn new(sample: Sh9Light) -> Self {
        let d = sample.dominant_direction;
        let mut shadow = if crate::math::bounds::length(d) < 0.01 { [0.0, 0.0, -1.0] } else { crate::math::bounds::normalize(d.map(|v| -v)) };
        shadow[2] = (-shadow[2].abs()).min(-0.1);
        Self { sample, constants: ravi_constants(&sample, 1.0), shadow_direction: shadow, mountain_min_luminance: 0.0 }
    }

    /// The ravi constants a draw sets from a view of render exposure `e`
    /// (`m_render_exposure`): scaled by the chocolate mountain
    /// (`chocolate_mountain::halo3_lighting_scale`) when this light's
    /// minimum is above 0, else [`Self::constants`].
    pub fn constants_at(&self, render_exposure: f32) -> [[f32; 4]; 10] {
        use crate::render::chocolate_mountain_definitions::{halo3_lighting_scale, halo3_mountain_scale};
        let scale = halo3_lighting_scale(halo3_mountain_scale(self.mountain_min_luminance, render_exposure), &self.sample);
        if scale == 1.0 { self.constants } else { ravi_constants(&self.sample, scale) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ravi_constants_pack_the_probe() {
        use crate::geometry::lightprobe_definitions::Sh9Rgb;
        let mut probe = [[0.0f32; 9]; 3];
        for (c, channel) in probe.iter_mut().enumerate() {
            for (t, v) in channel.iter_mut().enumerate() {
                *v = (c * 10 + t) as f32;
            }
        }
        let k = ravi_constants(&Sh9Light { sh: Sh9Rgb(probe), ..Sh9Light::default() }, 1.0);
        assert_eq!(k[0], [0.0, 10.0, 20.0, 0.0]);
        assert_eq!(k[1], [3.0, 1.0, -2.0, 0.0]);
        assert_eq!(k[3], [23.0, 21.0, -22.0, 0.0]);
        assert_eq!(k[4], [-4.0, 5.0, 7.0, 0.0]);
        assert!((k[7][3] - 6.0 * 3f32.sqrt()).abs() < 1e-5);
    }

    /// Reach places by the same basis: `matrix4x3_rotation_from_angles` in
    /// Reach MCC `reach_tag_test.exe` (0x1401BB470: `(matrix, yaw, pitch,
    /// roll)`, scale 1 at +0, forward +4, left +16, up +28, position 0),
    /// written out as the decompiled stores, agrees with `euler_basis` on
    /// forge_halo's `forge_falls_close01_falls` placement (yaw −0.806, pitch
    /// 0.160, roll −0.164). The control: the yaw and roll swapped (another
    /// Euler order) disagrees.
    #[test]
    fn reach_places_by_the_same_basis() {
        let reach = |yaw: f32, pitch: f32, roll: f32| -> [[f32; 3]; 3] {
            let (v5, v6) = (roll.cos(), roll.sin());
            let (v7, v8) = (pitch.cos(), pitch.sin());
            let (v9, v10) = (yaw.cos(), yaw.sin());
            [
                [v9 * v7, v10 * v5 - v8 * v6 * v9, v8 * v5 * v9 + v10 * v6],
                [-(v10 * v7), v8 * v6 * v10 + v9 * v5, v9 * v6 - v8 * v5 * v10],
                [-v8, -(v7 * v6), v7 * v5],
            ]
        };
        let (yaw, pitch, roll) = (-0.806_445_7, 0.159_634_52, -0.164_299_32);
        let ours = euler_basis(RealEulerAngles3d { yaw, pitch, roll });
        let near = |a: [[f32; 3]; 3], b: [[f32; 3]; 3]| a.iter().flatten().zip(b.iter().flatten()).all(|(x, y)| (x - y).abs() < 1e-6);
        assert!(near(ours, reach(yaw, pitch, roll)), "{ours:?}");
        assert!(!near(ours, reach(roll, pitch, yaw)), "control: another order disagrees");
    }

    #[test]
    fn a_yawed_placement_turns_its_bounding_offset() {
        let position = RealPoint3d { x: 10.0, y: 0.0, z: 0.0 };
        let rotation = RealEulerAngles3d { yaw: std::f32::consts::FRAC_PI_2, pitch: 0.0, roll: 0.0 };
        let (c, r) = bounding_sphere(position, rotation, 2.0, Some((RealPoint3d { x: 1.0, y: 0.0, z: 0.5 }, 3.0)));
        assert!((c.x - 10.0).abs() < 1e-5 && (c.y - 2.0).abs() < 1e-5 && (c.z - 1.0).abs() < 1e-5, "{c:?}");
        assert_eq!(r, 6.0);
        // The disagreeing case: no bounds read is the position, radius 0.
        assert_eq!(bounding_sphere(position, rotation, 2.0, None), (position, 0.0));
    }

    #[test]
    fn scenery_rays_go_down_the_object_first() {
        let up = [0.0, 0.0, 1.0];
        let rays = ray_set(ObjectType::Scenery, false, up, false, false, 1.0, false);
        assert_eq!(rays.len(), 3);
        assert_eq!(rays[0].1, [0.0, 0.0, -3.0]);
        assert_eq!(rays[2].1, [0.0, 0.0, -10.0]);
        // Anything else casts one ray from above.
        assert_eq!(ray_set(ObjectType::Weapon, false, up, false, false, 1.0, false), vec![([0.0, 0.0, 1.0], [0.0, 0.0, -10.0])]);
        assert_eq!(ray_set(ObjectType::Weapon, false, up, false, true, 1.0, false).len(), 9);
    }

    #[test]
    fn the_constants_follow_the_engine_packing() {
        let mut l = Sh9Light::default();
        for t in 0..9 {
            l.sh.0[0][t] = t as f32;
        }
        let c = ravi_constants(&l, 2.0);
        assert_eq!(c[0], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(c[1], [6.0, 2.0, -4.0, 0.0]);
        assert_eq!(c[4], [-8.0, 10.0, 14.0, 0.0]);
        assert_eq!(c[7][0], -16.0);
    }
}

// The default probe of an object with no level around it, turned to follow the camera, its dominant light and the
// lighting constants the passes read (from Baboon's `gen3/probe.rs`). `sh_eval_direction` here is the same basis as
// `geometry_sampling::sh_eval_direction` with rounded constants (they differ in the last bits): kept apart until the
// two are settled against the game.

use crate::geometry::geometry_definitions::second_order_rotation;

/// `c_geometry_sampler::m_default_lightprobe_sample`, the first nine terms of
/// each channel: the light of an object with no level around it.
pub const DEFAULT_PROBE: [[f32; 9]; 3] = [
    [
        1.89376, -1.44314, 0.19557, 0.51599, -0.30808, -0.04173, -0.46665, 0.29195, 0.10501,
    ],
    [
        2.13512, -1.79217, 0.15439, 0.51479, -0.27409, 0.07048, -0.62705, 0.25751, -0.01816,
    ],
    [
        2.25851, -2.07371, 0.05633, 0.44103, -0.19508, 0.23114, -0.7642, 0.18839, -0.22193,
    ],
];

#[allow(unused_imports)]
use crate::render::render_exposure::H3_RENDER_EXPOSURE;

/// `setup_default_lighting`'s light straight down, in white.
pub const DOMINANT_DIRECTION: [f32; 4] = [0.0, 0.0, -1.0, 1.0];

pub const DOMINANT_INTENSITY: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

/// `calculate_and_set_ravi_constants_internal`.
pub fn lighting_constants(probe: &[[f32; 9]; 3]) -> [[f32; 4]; 10] {
    let [r, g, b] = probe;
    let root = 3f32.sqrt();
    [
        [r[0], g[0], b[0], 0.0],
        [r[3], r[1], -r[2], 0.0],
        [g[3], g[1], -g[2], 0.0],
        [b[3], b[1], -b[2], 0.0],
        [-r[4], r[5], r[7], 0.0],
        [-g[4], g[5], g[7], 0.0],
        [-b[4], b[5], b[7], 0.0],
        [-r[8], r[8], -(r[6] * root), r[6] * root],
        [-g[8], g[8], -(g[6] * root), g[6] * root],
        [-b[8], b[8], -(b[6] * root), b[6] * root],
    ]
}

/// `calculate_dominant_light_from_lightprobe`: the probe's first order, by
/// luminance, and how much of the probe lies along it.
pub fn dominant_light(
    probe: &[[f32; 9]; 3],
) -> ([f32; 4], [f32; 4], f32) {
    let [r, g, b] = probe;
    let weighted = |at: usize| 0.212_656 * r[at] + 0.715_158 * g[at] + 0.072_185_6 * b[at];
    let toward = [-weighted(3), -weighted(1), weighted(2)];
    let length = toward
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt()
        .max(1e-6);
    let [x, y, z] = toward.map(|value| value / length);
    let eval = sh_eval_direction([x, y, z]);
    let denominator = eval
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .max(0.0001);
    let intensity = probe.map(|channel| {
        let sum: f32 = eval.iter().zip(&channel).map(|(a, b)| a * b).sum();
        sum.max(0.0) / denominator
    });
    // How much of the green the one light leaves unexplained.
    let (error, most) = eval
        .iter()
        .zip(&probe[1])
        .fold((0.0, 0.0), |(error, most), (a, b)| {
            let difference = intensity[1] * a - b;
            (error + difference * difference, most + b * b * 2.0)
        });
    let contrast = if most > 0.0001 {
        (1.0 - error / most).powi(4) * 10.0
    } else {
        10.0
    };
    (
        [x, y, z, 1.0],
        [intensity[0], intensity[1], intensity[2], 1.0],
        contrast,
    )
}

/// `sh_eval_direction`: the probe's nine terms toward the unit `direction`,
/// in the probe's order.
pub fn sh_eval_direction([x, y, z]: [f32; 3]) -> [f32; 9] {
    let (first, second) = (0.488_603, 0.546_274);
    let root = 3f32.sqrt();
    [
        0.282_095,
        -first * y,
        first * z,
        -first * x,
        second * 2.0 * x * y,
        -second * 2.0 * y * z,
        second * (3.0 * z * z - 1.0) / root,
        -second * 2.0 * x * z,
        second * (x * x - y * y),
    ]
}

pub fn gen3_shadow_alpha(contrast: f32) -> f32 {
    (contrast.clamp(2.0, 8.0) - 2.0) / 6.0
}

/// The default probe turned about the vertical by `angle`, the sky staying up.
pub fn turned_probe(angle: f32) -> [[f32; 9]; 3] {
    let (sin, cos) = angle.sin_cos();
    let second = second_order_rotation([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]]);
    DEFAULT_PROBE.map(|mut channel| {
        let (x, y) = (channel[3], channel[1]);
        (channel[3], channel[1]) = (cos * x - sin * y, sin * x + cos * y);
        let stored: [f32; 5] = std::array::from_fn(|at| channel[4 + at]);
        for (value, row) in channel[4..].iter_mut().zip(&second) {
            *value = row.iter().zip(&stored).map(|(a, b)| a * b).sum();
        }
        channel
    })
}

/// Which way, about the vertical, the default probe is brightest.
pub fn probe_heading() -> f32 {
    let mean = |at: usize| DEFAULT_PROBE.iter().map(|channel| channel[at]).sum::<f32>() / 3.0;
    (-mean(1)).atan2(-mean(3))
}
