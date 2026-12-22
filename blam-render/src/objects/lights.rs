//! Ares `objects/lights` `render_debug_light`: a scenario light volume's
//! three vectors, its gel (a frustum light's near, falloff and cutoff
//! quadrilaterals and edges), its bounding sphere and its projection on
//! structure, and the probe points (cubemaps as boxes, reference points as
//! crosses joined to their cubemap, airprobes as 0.5 wu spheres, Ares
//! `geometry_sampling.cpp:1306`, Halo 2's SH lighting points as crosses).
//! What is drawn is read by `blam_sim::scenario::scenario_lights`; the
//! toggles are the host's.

use blam_sim::scenario::scenario_lights::{LightMarker, LightShape, LightingData, ProbeKind, ProbeMarker, frustum_quad};
use blam_sim::scenario::scenario_subjects::SubjectRef;
use blam_tags::math::real_math::{Aabb, minus as sub, plus as add, scaled as scale};

use crate::render::render_debug::{CIRCLE_SEGMENTS, OverlayLines};
use crate::render::render_debug_commands::{LabelRole, MARKER_HALF, OverlayOut, glyph_sphere};
use crate::render::render_picking::{AnalyticSubject, MarkerShape};

// ---------------------------------------------------------------------------
// Colors (sRGB; Ares `render_debug_light` / `geometry_sampling` where it
// names one)

/// The light's forward vector and its gel (Ares primary: yellow).
pub const LIGHT_COLOR: [u8; 4] = [255, 230, 0, 255];
/// The light's up vector and a frustum's falloff quadrilateral (orange).
pub const LIGHT_UP_COLOR: [u8; 4] = [255, 140, 0, 255];
/// The light's right vector (purple).
pub const LIGHT_RIGHT_COLOR: [u8; 4] = [170, 60, 255, 255];
/// The bounding sphere (Ares draws the light's LOD sphere green).
pub const LIGHT_SPHERE_COLOR: [u8; 4] = [60, 220, 60, 255];
pub const PROJECTION_COLOR: [u8; 4] = [255, 120, 40, 255];
pub const CUBEMAP_COLOR: [u8; 4] = [80, 200, 255, 255];
pub const REFERENCE_POINT_COLOR: [u8; 4] = [40, 140, 220, 255];
/// Ares `global_real_argb_aqua`.
pub const AIRPROBE_COLOR: [u8; 4] = [0, 255, 255, 255];
pub const SH_POINT_COLOR: [u8; 4] = [255, 80, 200, 255];

/// Length of the forward vector at a light's origin (wu).
pub const MARKER_FORWARD: f32 = 0.5;
/// Length of its up and right vectors.
pub const MARKER_SIDE: f32 = 0.25;
/// The marker's lines: forward, up, right.
pub const MARKER_LINES: usize = 3;
/// Segments per great circle of a sphere.
pub const SPHERE_SEGMENTS: usize = CIRCLE_SEGMENTS;
/// Ares draws airprobes as 0.5 wu spheres.
pub const AIRPROBE_RADIUS: f32 = 0.5;
/// Half the edge of a cubemap's box.
pub const CUBEMAP_HALF: f32 = 0.25;
pub const POINT_HALF: f32 = 0.15;

/// A closed loop through `points`.
pub fn polyline_loop(lines: &mut OverlayLines, points: &[[f32; 3]], color: [u8; 4]) {
    for (k, &a) in points.iter().enumerate() {
        lines.line(a, points[(k + 1) % points.len()], color);
    }
}

/// A world-axis box of half edge `half` round `c`.
pub fn small_box(lines: &mut OverlayLines, c: [f32; 3], half: f32, color: [u8; 4]) {
    lines.aabb(&Aabb { min: sub(c, [half; 3]), max: add(c, [half; 3]) }, color);
}

// ---------------------------------------------------------------------------
// Drawing

/// What one kind draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    /// Each light's three vectors, its name, its pick handle.
    Markers,
    /// Sapien's gel: a frustum light's frustum.
    Gels,
    /// Sapien's "render light bounding sphere".
    Spheres,
    /// Sapien's "render projection on structure".
    Projection,
    Probes(ProbeKind),
}

/// One light's lines for `part`. A light without a shape draws only its
/// marker.
pub fn light_lines(lines: &mut OverlayLines, light: &LightMarker, part: Part) {
    let p = light.position;
    match part {
        Part::Markers => {
            lines.line(p, add(p, scale(light.forward, MARKER_FORWARD)), LIGHT_COLOR);
            lines.line(p, add(p, scale(light.up, MARKER_SIDE)), LIGHT_UP_COLOR);
            lines.line(p, add(p, scale(light.right(), MARKER_SIDE)), LIGHT_RIGHT_COLOR);
        }
        Part::Gels => {
            let Some(shape @ LightShape::Frustum { falloff, cutoff, .. }) = light.shape else { return };
            let near = frustum_quad(light, &shape, 0.0);
            let far = frustum_quad(light, &shape, cutoff);
            polyline_loop(lines, &near, LIGHT_COLOR);
            polyline_loop(lines, &far, LIGHT_COLOR);
            if falloff > 0.0 && (falloff - cutoff).abs() > 1e-4 {
                polyline_loop(lines, &frustum_quad(light, &shape, falloff), LIGHT_UP_COLOR);
            }
            for k in 0..4 {
                lines.line(near[k], far[k], LIGHT_COLOR);
            }
        }
        Part::Spheres => {
            let Some(shape) = light.shape else { return };
            let (center, radius) = shape.bounding_sphere(p, light.forward);
            if radius > 0.0 {
                glyph_sphere(lines, center, radius, LIGHT_SPHERE_COLOR);
            }
        }
        Part::Projection => {
            let Some(shape) = light.shape else { return };
            for &hit in light.projection.iter().flatten() {
                lines.line(p, hit, PROJECTION_COLOR);
                lines.cross(hit, POINT_HALF, PROJECTION_COLOR);
            }
            // A frustum's four corner hits, joined, where all four landed.
            if matches!(shape, LightShape::Frustum { .. }) && light.projection.len() >= 4 && light.projection[..4].iter().all(Option::is_some) {
                let corners: Vec<[f32; 3]> = light.projection[..4].iter().flatten().copied().collect();
                polyline_loop(lines, &corners, PROJECTION_COLOR);
            }
        }
        Part::Probes(_) => {}
    }
}

/// One probe's lines.
pub fn probe_lines(lines: &mut OverlayLines, probe: &ProbeMarker) {
    match probe.kind {
        ProbeKind::Cubemap => small_box(lines, probe.position, CUBEMAP_HALF, CUBEMAP_COLOR),
        ProbeKind::ReferencePoint => {
            lines.cross(probe.position, POINT_HALF, REFERENCE_POINT_COLOR);
            if let Some(parent) = probe.parent {
                lines.line(parent, probe.position, REFERENCE_POINT_COLOR);
            }
        }
        ProbeKind::Airprobe => glyph_sphere(lines, probe.position, AIRPROBE_RADIUS, AIRPROBE_COLOR),
        ProbeKind::ShLightingPoint => lines.cross(probe.position, POINT_HALF, SH_POINT_COLOR),
    }
}

/// `part` of `data`, its hidden subjects left out: the lines, the light
/// names (markers), the pick handles (markers, cubemaps, airprobes).
pub fn part_out(data: &LightingData, part: Part, hidden: &dyn Fn(&SubjectRef) -> bool) -> OverlayOut {
    let mut out = OverlayOut::default();
    match part {
        Part::Probes(kind) => {
            for probe in data.probes.iter().filter(|p| p.kind == kind && !p.subject.as_ref().is_some_and(hidden)) {
                probe_lines(&mut out.lines, probe);
                if let Some(subject) = probe.subject {
                    let radius = if kind == ProbeKind::Airprobe { AIRPROBE_RADIUS } else { CUBEMAP_HALF };
                    out.markers.push(AnalyticSubject { subject, origin: probe.position, shape: MarkerShape::Point { radius } });
                }
            }
        }
        _ => {
            for light in data.lights.iter().filter(|l| !hidden(&l.subject)) {
                light_lines(&mut out.lines, light, part);
                if part == Part::Markers {
                    out.markers.push(AnalyticSubject { subject: light.subject, origin: light.position, shape: MarkerShape::Point { radius: MARKER_HALF * 2.0 } });
                    if let Some(name) = light.name.as_deref().filter(|n| !n.is_empty()) {
                        out.label(light.position, name, LIGHT_COLOR, LabelRole::Name, Some(light.subject));
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::scenario::scenario::PlacementSource;
    use blam_sim::scenario::scenario_subjects::{ElementIndex, SubjectBlockId};
    use blam_tags::math::real_math::{dot, length};

    fn light(shape: Option<LightShape>) -> LightMarker {
        LightMarker {
            subject: SubjectRef::element(PlacementSource::Scenario, SubjectBlockId::LightVolume, ElementIndex::new(&[0])),
            name: None,
            definition: shape.map(|_| "lights\\test".to_owned()),
            position: [1.0, 2.0, 3.0],
            forward: [0.0, 0.0, -1.0],
            up: [1.0, 0.0, 0.0],
            shape,
            custom_geometry: false,
            gel: None,
            projection: Vec::new(),
        }
    }

    fn lines_of(light: &LightMarker, parts: &[Part]) -> OverlayLines {
        let mut lines = OverlayLines::default();
        for &part in parts {
            light_lines(&mut lines, light, part);
        }
        lines
    }

    const ALL_LIGHT_PARTS: [Part; 4] = [Part::Markers, Part::Gels, Part::Spheres, Part::Projection];

    /// A sphere light's bounding sphere lies at its radius: every vertex
    /// after the marker's is 4.5 wu from the light. The control: the same
    /// light with no definition (a NONE palette entry) draws its marker and
    /// nothing at the radius.
    #[test]
    fn a_sphere_light_draws_its_radius_and_one_without_a_definition_draws_only_its_marker() {
        let radius = 4.5;
        let center = [1.0, 2.0, 3.0];
        let with = lines_of(&light(Some(LightShape::Sphere { radius })), &ALL_LIGHT_PARTS);
        assert_eq!(with.len(), MARKER_LINES + 3 * SPHERE_SEGMENTS, "the marker and three great circles");
        for v in &with.vertices[MARKER_LINES * 2..] {
            assert!((length(sub(v.position, center)) - radius).abs() < 1e-4, "{:?} is off the sphere", v.position);
        }
        let without = lines_of(&light(None), &ALL_LIGHT_PARTS);
        assert_eq!(without.len(), MARKER_LINES, "a light with no definition draws its marker alone");
        assert!(without.vertices.iter().all(|v| length(sub(v.position, center)) <= MARKER_FORWARD + 1e-5), "nothing at the radius");
        // Through the kind's output too: the handle is there either way.
        let data = LightingData { lights: vec![light(None)], ..Default::default() };
        assert!(part_out(&data, Part::Spheres, &|_| false).lines.is_empty());
        assert_eq!(part_out(&data, Part::Markers, &|_| false).markers.len(), 1);
    }

    /// A frustum's far quadrilateral sits at its cutoff along the light's
    /// forward and is `near width + 2·tan(fov/2)·cutoff` wide; its bounding
    /// sphere is `Halo3Light::sphere`'s (centered half way to the cutoff, its
    /// radius over the half length and the spread there: it does not reach
    /// the far corners, as the game's does not); its gel is the near and far
    /// loops and four edges.
    #[test]
    fn a_frustum_reaches_its_cutoff_and_its_sphere_holds_it() {
        let shape = LightShape::Frustum { near_width: 0.5, height_scale: 1.0, field_of_view: 60f32.to_radians(), falloff: 3.0, cutoff: 3.0 };
        let l = light(Some(shape));
        let far = frustum_quad(&l, &shape, 3.0);
        let width = 0.5 + 2.0 * 30f32.to_radians().tan() * 3.0;
        assert!((length(sub(far[0], far[1])) - width).abs() < 1e-4);
        for corner in far {
            assert!((dot(sub(corner, l.position), l.forward) - 3.0).abs() < 1e-4, "the far quad is at the cutoff");
        }
        let (center, radius) = shape.bounding_sphere(l.position, l.forward);
        let spread = 1.5 * 30f32.to_radians().tan() + 0.25;
        assert!(length(sub(center, add(l.position, scale(l.forward, 1.5)))) < 1e-5, "the sphere is centered half way to the cutoff");
        assert!((radius - (1.5f32 * 1.5 + spread * spread).sqrt()).abs() < 1e-5, "the sphere's radius is Halo3Light::sphere's");
        // Control: a longer cutoff moves the center and grows the radius.
        let longer = LightShape::Frustum { near_width: 0.5, height_scale: 1.0, field_of_view: 60f32.to_radians(), falloff: 3.0, cutoff: 6.0 };
        let (far_center, far_radius) = longer.bounding_sphere(l.position, l.forward);
        assert!(length(sub(far_center, center)) > 1.0 && far_radius > radius, "a longer frustum's sphere differs");
        assert_eq!(shape.reach(), 3.0);
        assert_eq!(lines_of(&l, &[Part::Gels]).len(), 12, "near and far loops and four edges (falloff = cutoff: no third loop)");
        assert!(lines_of(&light(Some(LightShape::Sphere { radius: 2.0 })), &[Part::Gels]).is_empty(), "a sphere light has no gel geometry");
    }

    /// Hidden light volumes give nothing; each probe kind draws only its
    /// own points.
    #[test]
    fn hidden_lights_and_other_probe_kinds_draw_nothing() {
        let data = LightingData {
            lights: vec![light(Some(LightShape::Sphere { radius: 2.0 }))],
            probes: vec![
                ProbeMarker { kind: ProbeKind::Cubemap, subject: None, name: None, position: [0.0; 3], parent: None },
                ProbeMarker { kind: ProbeKind::Airprobe, subject: None, name: None, position: [5.0; 3], parent: None },
            ],
            ..Default::default()
        };
        assert!(part_out(&data, Part::Spheres, &|s| s.block_id() == Some(SubjectBlockId::LightVolume)).is_empty());
        assert!(!part_out(&data, Part::Spheres, &|_| false).is_empty(), "the control: shown, it draws");
        assert_eq!(part_out(&data, Part::Probes(ProbeKind::Cubemap), &|_| false).lines.len(), 12, "one box");
        assert_eq!(part_out(&data, Part::Probes(ProbeKind::Airprobe), &|_| false).lines.len(), 3 * SPHERE_SEGMENTS, "one sphere");
        assert!(part_out(&data, Part::Probes(ProbeKind::ShLightingPoint), &|_| false).is_empty());
    }
}
