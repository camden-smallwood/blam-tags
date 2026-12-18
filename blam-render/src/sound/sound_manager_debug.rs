//! Ares `sound/sound_manager_debug` (`render_debug_sound_at_point`): a sound
//! scenery's distance volumes (a sphere draws the minimum, green, and
//! maximum, dark green, distance spheres; a vertical cylinder draws both
//! radii as cylinders `height` up the element's up axis; a pill the
//! cylinder with spheres at its ends **[inferred: Ares' pill branch was not
//! read]**), the acoustic volumes and dumplings, and the acoustic
//! transitions' rectangles. The data is `blam_sim::sound::{sound_scenery,
//! sound_acoustics_definitions}`'s; the toggles are the host's.

use blam_tags::math::real_math::{cross, plus as add, scaled as scale};
use blam_sim::scenario::scenario_lights::any_perpendicular;
use blam_tags::math::real_math::unit_by_reciprocal_over_pico as normalize;
use blam_sim::scenario::scenario_subjects::SubjectRef;
use blam_sim::sound::sound_acoustics_definitions::{AcousticKind, AcousticTransition, AcousticVolume, VolumeShape};
use blam_sim::sound::sound_scenery::{SoundData, SoundSceneryMarker, SoundVolume};

use crate::objects::lights::polyline_loop;
use crate::render::render_debug::OverlayLines;
use crate::render::render_debug_commands::{LabelRole, MARKER_HALF, OverlayOut, glyph_arrow, glyph_diamond, glyph_polygon, glyph_sphere};
use crate::render::render_picking::{AnalyticSubject, MarkerShape};

// ---------------------------------------------------------------------------
// Colours (sRGB; Ares `render_debug_sound_at_point`'s green / dark green)

pub const SOUND_COLOUR: [u8; 4] = [120, 255, 120, 255];
pub const MINIMUM_COLOUR: [u8; 4] = [0, 255, 0, 255];
pub const MAXIMUM_COLOUR: [u8; 4] = [0, 128, 0, 255];
pub const SPACE_COLOUR: [u8; 4] = [90, 140, 255, 255];
pub const SECTOR_COLOUR: [u8; 4] = [120, 110, 255, 255];
pub const TRANSITION_COLOUR: [u8; 4] = [200, 120, 255, 255];
pub const ATMOSPHERE_COLOUR: [u8; 4] = [150, 200, 230, 255];
pub const WEATHER_COLOUR: [u8; 4] = [190, 190, 190, 255];

/// Segments of a cylinder's circles.
const CIRCLE_SEGMENTS: usize = 24;

/// An acoustic volume's colour by its kind.
pub fn kind_colour(kind: AcousticKind) -> [u8; 4] {
    match kind {
        AcousticKind::Space => SPACE_COLOUR,
        AcousticKind::Sector => SECTOR_COLOUR,
        AcousticKind::AtmosphereDumpling => ATMOSPHERE_COLOUR,
        AcousticKind::WeatherDumpling => WEATHER_COLOUR,
    }
}

/// A circle of `radius` round `centre` perpendicular to unit `axis`.
fn circle_about(lines: &mut OverlayLines, centre: [f32; 3], axis: [f32; 3], radius: f32, colour: [u8; 4]) {
    let u = any_perpendicular(axis);
    let v = normalize(cross(axis, u));
    let at = |k: usize| {
        let a = std::f32::consts::TAU * k as f32 / CIRCLE_SEGMENTS as f32;
        add(centre, add(scale(u, radius * a.cos()), scale(v, radius * a.sin())))
    };
    for k in 0..CIRCLE_SEGMENTS {
        lines.line(at(k), at(k + 1), colour);
    }
}

/// A cylinder of `radius` from `base` `height` along unit `up`, with four
/// side lines.
fn cylinder_about(lines: &mut OverlayLines, base: [f32; 3], up: [f32; 3], height: f32, radius: f32, colour: [u8; 4]) {
    let top = add(base, scale(up, height));
    circle_about(lines, base, up, radius, colour);
    circle_about(lines, top, up, radius, colour);
    let u = any_perpendicular(up);
    let v = normalize(cross(up, u));
    for side in [u, v, scale(u, -1.0), scale(v, -1.0)] {
        lines.line(add(base, scale(side, radius)), add(top, scale(side, radius)), colour);
    }
}

/// One sound scenery's distance volumes (Ares `render_debug_sound_at_point`):
/// nothing without distances.
pub fn radius_lines(lines: &mut OverlayLines, s: &SoundSceneryMarker) {
    let Some((min, max)) = s.distance else { return };
    for (radius, colour) in [(min, MINIMUM_COLOUR), (max, MAXIMUM_COLOUR)] {
        if radius <= 0.0 {
            continue;
        }
        match s.volume {
            SoundVolume::Sphere => glyph_sphere(lines, s.position, radius, colour),
            SoundVolume::Cylinder { height } => cylinder_about(lines, s.position, s.up, height, radius, colour),
            SoundVolume::Pill { height } => {
                cylinder_about(lines, s.position, s.up, height, radius, colour);
                glyph_sphere(lines, s.position, radius, colour);
                glyph_sphere(lines, add(s.position, scale(s.up, height)), radius, colour);
            }
        }
    }
}

/// One volume's lines.
pub fn volume_lines(lines: &mut OverlayLines, v: &AcousticVolume) {
    let colour = kind_colour(v.kind);
    match &v.shape {
        VolumeShape::Box { corner, axes, extents } => {
            let at = |k: usize| (0..3).fold(*corner, |p, a| if k & (1 << a) != 0 { add(p, scale(axes[a], extents[a])) } else { p });
            for a in 0..8usize {
                for axis in 0..3 {
                    let b = a | (1 << axis);
                    if b != a {
                        lines.line(at(a), at(b), colour);
                    }
                }
            }
        }
        VolumeShape::Prism { points, height } => glyph_polygon(lines, points, *height, colour),
    }
}

/// One transition's rectangle and its forward arrow.
pub fn transition_lines(lines: &mut OverlayLines, t: &AcousticTransition) {
    polyline_loop(lines, &t.corners(), TRANSITION_COLOUR);
    glyph_arrow(lines, t.center, t.forward, (t.half_width.min(t.half_height)).max(0.25), TRANSITION_COLOUR);
}

/// What one kind draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    /// A diamond per sound scenery, its name, its pick handle.
    Scenery,
    /// The distance volumes.
    Radii,
    Volumes(AcousticKind),
    Transitions,
}

/// `part` of `data`, subjects `hidden` names left out.
pub fn part_out(data: &SoundData, part: Part, hidden: &dyn Fn(&SubjectRef) -> bool) -> OverlayOut {
    let mut out = OverlayOut::default();
    match part {
        Part::Scenery => {
            for s in data.scenery.iter().filter(|s| !hidden(&s.subject)) {
                glyph_diamond(&mut out.lines, s.position, MARKER_HALF, SOUND_COLOUR);
                out.markers.push(AnalyticSubject { subject: s.subject, origin: s.position, shape: MarkerShape::Point { radius: MARKER_HALF } });
                if let Some(name) = s.name.as_deref().filter(|n| !n.is_empty()) {
                    out.label(s.position, name, SOUND_COLOUR, LabelRole::Name, Some(s.subject));
                }
            }
        }
        Part::Radii => {
            for s in data.scenery.iter().filter(|s| !hidden(&s.subject)) {
                radius_lines(&mut out.lines, s);
            }
        }
        Part::Volumes(kind) => {
            for v in data.volumes.iter().filter(|v| v.kind == kind && !hidden(&v.subject)) {
                volume_lines(&mut out.lines, v);
                if let Some(name) = v.name.as_deref().filter(|n| !n.is_empty()) {
                    out.label(v.centre(), name, kind_colour(kind), LabelRole::Name, Some(v.subject));
                }
            }
        }
        Part::Transitions => {
            for t in &data.transitions {
                transition_lines(&mut out.lines, t);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::math::real_math::{length, minus as sub};
    use blam_sim::objects::object_placement::ObjectType;
    use blam_sim::scenario::scenario_subjects::{ElementIndex, SubjectBlockId, SubjectSource};
    use blam_sim::sound::sound_scenery::DistanceSource;

    fn scenery(volume: SoundVolume, distance: Option<(f32, f32)>) -> SoundSceneryMarker {
        SoundSceneryMarker {
            subject: SubjectRef::element(SubjectSource::Scenario, SubjectBlockId::Object(ObjectType::SoundScenery), ElementIndex::new(&[0])),
            name: None,
            definition: Some("sound\\test".to_owned()),
            position: [0.0, 0.0, 1.0],
            up: [0.0, 0.0, 1.0],
            volume,
            distance,
            distance_source: distance.map(|_| DistanceSource::Definition),
            override_bounds: None,
            loops: Vec::new(),
        }
    }

    /// A sphere sound draws its minimum and maximum spheres at those radii
    /// (every vertex at one of the two distances); with no distances it
    /// draws none (the control).
    #[test]
    fn sound_radii_are_the_distances_and_none_without_them() {
        let mut lines = OverlayLines::default();
        radius_lines(&mut lines, &scenery(SoundVolume::Sphere, Some((0.7, 8.0))));
        assert_eq!(lines.len(), 2 * 3 * 24);
        for v in &lines.vertices {
            let d = length(sub(v.position, [0.0, 0.0, 1.0]));
            assert!((d - 0.7).abs() < 1e-4 || (d - 8.0).abs() < 1e-4, "{d}");
        }
        let mut none = OverlayLines::default();
        radius_lines(&mut none, &scenery(SoundVolume::Sphere, None));
        assert!(none.is_empty());
        // A cylinder's circles sit at its base and `height` up its axis.
        let mut cylinder = OverlayLines::default();
        radius_lines(&mut cylinder, &scenery(SoundVolume::Cylinder { height: 3.0 }, Some((1.0, 2.0))));
        assert!(cylinder.vertices.iter().all(|v| (v.position[2] - 1.0).abs() < 1e-4 || (v.position[2] - 4.0).abs() < 1e-4 || v.position[2] > 1.0 && v.position[2] < 4.0));
    }
}
