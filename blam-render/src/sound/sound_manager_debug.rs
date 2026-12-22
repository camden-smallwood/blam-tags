//! Ares `sound/sound_manager_debug` (`render_debug_sound_at_point`): a sound
//! scenery's distance volumes (a sphere draws the minimum, green, and
//! maximum, dark green, distance spheres; a vertical cylinder draws both
//! radii as cylinders `height` up the element's up axis; a pill the
//! cylinder with spheres at its ends **[inferred: Ares' pill branch was not
//! read]**), the acoustic volumes and dumplings, and the acoustic
//! transitions' rectangles. The data is `blam_sim::sound::{sound_scenery,
//! sound_acoustics_definitions}`'s; the toggles are the host's.

use blam_sim::scenario::scenario_lights::any_perpendicular;
use blam_sim::scenario::scenario_subjects::SubjectRef;
use blam_sim::sound::sound_acoustics_definitions::{AcousticKind, AcousticTransition, AcousticVolume, VolumeShape};
use blam_sim::sound::sound_scenery::{SoundData, SoundSceneryMarker, SoundVolume};
use blam_tags::math::real_math::{cross, plus as add, scaled as scale, unit_by_reciprocal_over_pico as normalize};

use crate::objects::lights::polyline_loop;
use crate::render::render_debug::OverlayLines;
use crate::render::render_debug_commands::{LabelRole, MARKER_HALF, OverlayOut, glyph_arrow, glyph_diamond, glyph_polygon, glyph_sphere};
use crate::render::render_picking::{AnalyticSubject, MarkerShape};

// ---------------------------------------------------------------------------
// Colors (sRGB; Ares `render_debug_sound_at_point`'s green / dark green)

pub const SOUND_COLOR: [u8; 4] = [120, 255, 120, 255];
pub const MINIMUM_COLOR: [u8; 4] = [0, 255, 0, 255];
pub const MAXIMUM_COLOR: [u8; 4] = [0, 128, 0, 255];
pub const SPACE_COLOR: [u8; 4] = [90, 140, 255, 255];
pub const SECTOR_COLOR: [u8; 4] = [120, 110, 255, 255];
pub const TRANSITION_COLOR: [u8; 4] = [200, 120, 255, 255];
pub const ATMOSPHERE_COLOR: [u8; 4] = [150, 200, 230, 255];
pub const WEATHER_COLOR: [u8; 4] = [190, 190, 190, 255];

/// An acoustic volume's color by its kind.
pub fn kind_color(kind: AcousticKind) -> [u8; 4] {
    match kind {
        AcousticKind::Space => SPACE_COLOR,
        AcousticKind::Sector => SECTOR_COLOR,
        AcousticKind::AtmosphereDumpling => ATMOSPHERE_COLOR,
        AcousticKind::WeatherDumpling => WEATHER_COLOR,
    }
}

/// A cylinder of `radius` from `base` `height` along unit `up`, with four
/// side lines.
fn cylinder_about(lines: &mut OverlayLines, base: [f32; 3], up: [f32; 3], height: f32, radius: f32, color: [u8; 4]) {
    let top = add(base, scale(up, height));
    let u = any_perpendicular(up);
    let v = normalize(cross(up, u));
    lines.circle(base, u, v, radius, color);
    lines.circle(top, u, v, radius, color);
    for side in [u, v, scale(u, -1.0), scale(v, -1.0)] {
        lines.line(add(base, scale(side, radius)), add(top, scale(side, radius)), color);
    }
}

/// One sound scenery's distance volumes (Ares `render_debug_sound_at_point`):
/// nothing without distances.
pub fn radius_lines(lines: &mut OverlayLines, s: &SoundSceneryMarker) {
    let Some((min, max)) = s.distance else { return };
    for (radius, color) in [(min, MINIMUM_COLOR), (max, MAXIMUM_COLOR)] {
        if radius <= 0.0 {
            continue;
        }
        match s.volume {
            SoundVolume::Sphere => glyph_sphere(lines, s.position, radius, color),
            SoundVolume::Cylinder { height } => cylinder_about(lines, s.position, s.up, height, radius, color),
            SoundVolume::Pill { height } => {
                cylinder_about(lines, s.position, s.up, height, radius, color);
                glyph_sphere(lines, s.position, radius, color);
                glyph_sphere(lines, add(s.position, scale(s.up, height)), radius, color);
            }
        }
    }
}

/// One volume's lines.
pub fn volume_lines(lines: &mut OverlayLines, v: &AcousticVolume) {
    let color = kind_color(v.kind);
    match &v.shape {
        VolumeShape::Box { corner, axes, extents } => {
            lines.box_edges(|k| (0..3).fold(*corner, |p, a| if k & (1 << a) != 0 { add(p, scale(axes[a], extents[a])) } else { p }), color);
        }
        VolumeShape::Prism { points, height } => glyph_polygon(lines, points, *height, color),
    }
}

/// One transition's rectangle and its forward arrow.
pub fn transition_lines(lines: &mut OverlayLines, t: &AcousticTransition) {
    polyline_loop(lines, &t.corners(), TRANSITION_COLOR);
    glyph_arrow(lines, t.center, t.forward, (t.half_width.min(t.half_height)).max(0.25), TRANSITION_COLOR);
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
                glyph_diamond(&mut out.lines, s.position, MARKER_HALF, SOUND_COLOR);
                out.markers.push(AnalyticSubject { subject: s.subject, origin: s.position, shape: MarkerShape::Point { radius: MARKER_HALF } });
                if let Some(name) = s.name.as_deref().filter(|n| !n.is_empty()) {
                    out.label(s.position, name, SOUND_COLOR, LabelRole::Name, Some(s.subject));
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
                    out.label(v.centre(), name, kind_color(kind), LabelRole::Name, Some(v.subject));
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
    use blam_sim::objects::object_placement::ObjectType;
    use blam_sim::scenario::scenario::PlacementSource;
    use blam_sim::scenario::scenario_subjects::{ElementIndex, SubjectBlockId};
    use blam_sim::sound::sound_scenery::DistanceSource;
    use blam_tags::math::real_math::{length, minus as sub};

    use crate::render::render_debug::CIRCLE_SEGMENTS;

    fn scenery(volume: SoundVolume, distance: Option<(f32, f32)>) -> SoundSceneryMarker {
        SoundSceneryMarker {
            subject: SubjectRef::element(PlacementSource::Scenario, SubjectBlockId::Object(ObjectType::SoundScenery), ElementIndex::new(&[0])),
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
        assert_eq!(lines.len(), 2 * 3 * CIRCLE_SEGMENTS);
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
