//! ODST object lighting: Halo 3's order (E-G's
//! [`crate::render::render_objects_static_lighting`]) with ODST's one
//! difference in the rays. Package O-E.
//!
//! `lights_prepare_for_object_static_new` (ODST `atlas_tag_test`
//! `0x140B8F5D0`; Ares `objects/object_lights.cpp:178`) was read against
//! Ares: the same order (sky, air probes, named air probe, stored probe from
//! the object's `Lbsp`, rays, air probe blend, sky), the same sideways flag
//! (object flag or the definition's `search cardinal direction lightmaps on
//! failure`) and the same retry with that flag. The difference is in
//! `lights_distant_lighting_at_point_new` (ODST `0x140B8EBA0`; Ares `:455`):
//!
//! - Ares casts the nine `lightmap_sample_raycast_sideways` vectors as
//!   stored (`(±10, 0, ∓5)` …, `(0, 0, −40)`);
//! - ODST multiplies each by the object's bounding radius (object `+40`),
//!   floored: `r ≤ 0.05 → 0.05` (the table at `0x14138D7D0` holds Ares's
//!   nine vectors; the loop scales them with `_mm_mul_ps` by the radius
//!   splat). The start offset stays `−0.001 ×` the (scaled) vector.
//!
//! Every other ray set (flying, dead biped, scenery or biped, anything else)
//! is Ares's, read from the same function with ODST's type numbers (scenery
//! 7, biped 0, vehicle 1). So this file reuses E-G's helpers and replaces
//! only the sideways set.

use blam_tags::math::{RealPoint3d, RealVector3d};

use crate::geometry::geometry_sampling::{LevelSampling, SampleOutcome, Sh9Light, default_sky_lightprobe, level_airprobes, sample, sample_air_probes};
use crate::objects::object_placement::{CreatedObject, ObjectType};
use crate::physics::collisions::LeafLocator;
use crate::render::render_objects_static_lighting::{
    DEFAULT_SAMPLE_DIFFUSE, LightingSource, ObjectLightingInputs, PROBE_SAMPLE_DIFFUSE, RAYCAST_SIDEWAYS, object_light_rays, placement_bounding_sphere, stored_object_probe,
};
use crate::scenario::scenario::Placement;
use crate::scenario::scenario_constants::BspMask;
use crate::scenario::scenario_zone_sets::BspSelection;
use crate::scenario::scenario_zone_state::Level;

/// ODST's sideways rays for an object of bounding radius `radius`, as
/// `(start offset, vector)`: each Ares vector × `radius` (0.05 when the
/// radius is 0.05 or less), started at `−0.001 ×` the scaled vector
/// (`0x140B8EBA0`).
pub fn odst_sideways_rays(radius: f32) -> [([f32; 3], [f32; 3]); 9] {
    let k = if radius <= 0.05 { 0.05 } else { radius };
    RAYCAST_SIDEWAYS.map(|v| {
        let s = [v[0] * k, v[1] * k, v[2] * k];
        ([s[0] * -0.001, s[1] * -0.001, s[2] * -0.001], s)
    })
}

/// The rays ODST casts for an object, as `(start, whole vector)` in order:
/// the sideways set scaled by the radius when the object searches sideways,
/// else Halo 3's set ([`object_light_rays`]).
pub fn odst_object_light_rays(level: &Level, inputs: &ObjectLightingInputs, object: &CreatedObject) -> Vec<(RealPoint3d, RealVector3d)> {
    let Some(p) = level.scenario.placements.get(object.placement as usize) else { return Vec::new() };
    let def = inputs.definitions.get(object.placement as usize).copied().flatten().unwrap_or_default();
    if !def.search_cardinal_on_failure {
        return object_light_rays(level, inputs, object);
    }
    let (center, radius) = placement_bounding_sphere(p);
    odst_sideways_rays(radius)
        .into_iter()
        .map(|(o, v)| (RealPoint3d { x: center.x + o[0], y: center.y + o[1], z: center.z + o[2] }, RealVector3d { i: v[0], j: v[1], k: v[2] }))
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DistantResult {
    Success,
    Failure,
    HitButFailure,
}

/// The rays in order until one samples.
fn distant_lighting(level: &Level, sampling: &LevelSampling, rays: &[(RealPoint3d, RealVector3d)]) -> (DistantResult, Sh9Light, [f32; 3]) {
    let mut hit_anything = false;
    for &(start, v) in rays {
        let (outcome, s) = sample(level, sampling, start, v, true, true);
        match outcome {
            SampleOutcome::Success => return (DistantResult::Success, s.light, s.diffuse),
            SampleOutcome::HitButFailure => hit_anything = true,
            _ => {}
        }
    }
    (if hit_anything { DistantResult::HitButFailure } else { DistantResult::Failure }, Sh9Light::default_sample(), DEFAULT_SAMPLE_DIFFUSE)
}

/// `lights_sky_lighing_at_point_new` (ODST `0x140B8FC70` = Ares `:688`).
/// With the sample's diffuse, as Halo 3's (`render_objects_static_lighting`).
fn sky_lighting(level: &Level, sampling: &LevelSampling, center: RealPoint3d) -> Option<(Sh9Light, [f32; 3])> {
    if let Some(cluster) = level.collision.cluster_at(level.active, center)
        && let Some(sky) = level.portals.visible_sky(cluster).and_then(|s| usize::try_from(s).ok())
        && let Some(probe) = sampling.skies.get(sky).and_then(|s| s.probe)
    {
        return Some((Sh9Light::from_sh(probe), [0.0; 3]));
    }
    (!level.scenario.skies.is_empty()).then(|| (Sh9Light { contrast: 10.0, ..default_sky_lightprobe(sampling) }, [1.0; 3]))
}

fn zone_set_bsps(level: &Level) -> BspMask {
    match level.selection {
        BspSelection::ZoneSet(z) => level.scenario.zone_sets.get(z as usize).map_or(level.active, |s| s.bsps),
        BspSelection::SingleBsp(_) => level.active,
    }
}

/// A named air probe: the object's BSP's `Lbsp` first, then every BSP's
/// (ODST's index assignment `0x140ACE210`; the scenario-level fallback,
/// BSP byte 254, resolves to an `Lbsp` probe of the same name in the zone
/// set, `0x1406DD230`, which the second search covers).
fn named_airprobe(level: &Level, p: &Placement, name: &str) -> Option<Sh9Light> {
    let (center, _) = placement_bounding_sphere(p);
    let own = level.collision.leaf_at(level.active, center).map(|(b, _)| b).or(p.origin_bsp).or_else(|| level.active.iter().next());
    let mut in_own = level.bsps.iter().filter(|b| Some(b.index) == own).filter_map(|b| b.lightmap.as_ref()).flat_map(|l| l.airprobes.iter());
    let found = in_own.find(|a| a.name == name).or_else(|| level_airprobes(level).find(|a| a.name == name))?;
    found.probe.as_ref().and_then(Sh9Light::from_stored_probe)
}

/// The object's lighting under ODST's rules and the rule that gave it.
pub fn odst_object_lighting_traced(level: &Level, sampling: &LevelSampling, inputs: &ObjectLightingInputs, object: &CreatedObject) -> (Sh9Light, LightingSource) {
    let (light, source, _) = lighting_at_depth(level, sampling, inputs, object, 0);
    (light, source)
}

/// [`odst_object_lighting_traced`] with the sample's diffuse, by Halo 3's
/// rules ([`crate::render::render_objects_static_lighting::object_lighting_sampled`]).
pub fn odst_object_lighting_sampled(level: &Level, sampling: &LevelSampling, inputs: &ObjectLightingInputs, object: &CreatedObject) -> (Sh9Light, LightingSource, [f32; 3]) {
    lighting_at_depth(level, sampling, inputs, object, 0)
}

fn lighting_at_depth(level: &Level, sampling: &LevelSampling, inputs: &ObjectLightingInputs, object: &CreatedObject, depth: u32) -> (Sh9Light, LightingSource, [f32; 3]) {
    let m = &level.scenario;
    let Some(p) = m.placements.get(object.placement as usize) else { return (Sh9Light::default_sample(), LightingSource::Default, DEFAULT_SAMPLE_DIFFUSE) };
    if let Some(parent) = &p.parent
        && depth < 8
        && let Some(po) = level.objects.iter().find(|o| m.placements.get(o.placement as usize).is_some_and(|q| q.name == Some(parent.name)))
    {
        let (light, _, diffuse) = lighting_at_depth(level, sampling, inputs, po, depth + 1);
        return (light, LightingSource::Parent, diffuse);
    }
    let def = inputs.definitions.get(object.placement as usize).copied().flatten().unwrap_or_default();
    let (center, _) = placement_bounding_sphere(p);
    let has_lightmap = m.lightmap.is_some();
    let zone = zone_set_bsps(level);

    if def.use_sky_lighting {
        return match sky_lighting(level, sampling, center) {
            Some((l, diffuse)) => (l, LightingSource::Sky, diffuse),
            None => (Sh9Light::default_sample(), LightingSource::Default, DEFAULT_SAMPLE_DIFFUSE),
        };
    }
    if def.use_airprobe_lighting
        && let Some(l) = sample_air_probes(level, zone, center)
    {
        return (l, LightingSource::AirProbes, PROBE_SAMPLE_DIFFUSE);
    }
    let mut matched_airprobe = false;
    if inputs.options.air_probes
        && has_lightmap
        && let Some(name) = inputs.airprobe_names.get(object.placement as usize).and_then(Option::as_ref)
    {
        // ODST's "all" is index 65,530 (Halo 3 30,000): the same rule.
        if name == "all" {
            matched_airprobe = true;
            if let Some(l) = sample_air_probes(level, zone, center) {
                return (l, LightingSource::AirProbes, PROBE_SAMPLE_DIFFUSE);
            }
        } else if let Some(probe) = named_airprobe(level, p, name) {
            return (probe, LightingSource::NamedAirProbe, PROBE_SAMPLE_DIFFUSE);
        }
    }
    if inputs.options.stored_probes
        && has_lightmap
        && !matched_airprobe
        && let Some(l) = stored_object_probe(level, object)
    {
        let source = if p.kind == ObjectType::Machine { LightingSource::MachineProbe } else { LightingSource::SceneryProbe };
        return (l, source, PROBE_SAMPLE_DIFFUSE);
    }
    // The rays. The engine retries with the sideways flag when the object
    // is not flying and the flag is already set: the same rays again, so
    // the same result, and the retry is not repeated here.
    let rays = odst_object_light_rays(level, inputs, object);
    let (result, light, diffuse) = distant_lighting(level, sampling, &rays);
    if result == DistantResult::Success {
        return (light, LightingSource::Ray, diffuse);
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sideways_rays_scale_with_the_radius() {
        let close = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5);
        let r = odst_sideways_rays(2.0);
        assert!(close(r[0].1, [-20.0, 0.0, -10.0]), "{:?}", r[0].1);
        assert!(close(r[4].1, [0.0, 0.0, -80.0]), "{:?}", r[4].1);
        // f32 arithmetic gives -0.0 and 0.080000006 here.
        assert!(close(r[4].0, [0.0, 0.0, 0.08]), "{:?}", r[4].0);
        // The floor: anything at or below 0.05 casts 0.05 × the table.
        assert_eq!(odst_sideways_rays(0.0)[4].1, odst_sideways_rays(0.05)[4].1);
        assert!((odst_sideways_rays(0.01)[4].1[2] + 2.0).abs() < 1e-6);
        // The disagreeing case: Halo 3's fixed table is ODST's only at r = 1.
        assert_ne!(odst_sideways_rays(2.0)[0].1, RAYCAST_SIDEWAYS[0]);
        assert_eq!(odst_sideways_rays(1.0)[0].1, RAYCAST_SIDEWAYS[0]);
    }
}
