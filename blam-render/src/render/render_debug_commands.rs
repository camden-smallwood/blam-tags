//! Ares `render/render_debug_commands`: queued debug primitives and world labels composed per frame.
//!
//! A debug builder appends lines, labels and pickable markers to an
//! [`OverlayOut`]; a frame's [`FrameOverlay`] is composed with the
//! selection's lines into the overlay pass's input ([`compose`]). The
//! pickable markers are the host's type ([`DebugMarker`]): the engine says
//! where and what shape, the host picks them.
//!
//! The shared glyphs ([`glyph_diamond`] and the rest) keep markers alike
//! across the debug builders.

use blam_sim::scenario::scenario_subjects::SubjectRef;

use crate::render::render_debug::{OverlayInput, OverlayLines};
use crate::render::render_picking::AnalyticSubject;

/// A pickable shape a debug builder hands back, made by the host's picking
/// type (the host picks and boxes them). Positions are world space.
pub trait DebugMarker {
    /// A point, picked within `radius` (a screen-sized handle in world units).
    fn point(subject: SubjectRef, origin: [f32; 3], radius: f32) -> Self;
    /// A sphere about `origin`.
    fn sphere(subject: SubjectRef, origin: [f32; 3], radius: f32) -> Self;
    /// A box about `origin`: half extents along `axes` (unit, world space).
    fn oriented_box(subject: SubjectRef, origin: [f32; 3], half: [f32; 3], axes: [[f32; 3]; 3]) -> Self;
    /// An upright cylinder from `origin.z + lower` to `origin.z + upper`.
    fn cylinder(subject: SubjectRef, origin: [f32; 3], radius: f32, lower: f32, upper: f32) -> Self;
    /// A polygon's outline (world points) extruded up by `height`.
    fn polygon(subject: SubjectRef, origin: [f32; 3], points: Vec<[f32; 3]>, height: f32) -> Self;
}

/// What a label is, for its style.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LabelRole {
    /// An element's name.
    Name,
    /// An element's index (an unnamed marker).
    Index,
    /// Body text under a name (a comment's text): smaller, wrapped.
    Body,
}

/// Text at a world point.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldLabel {
    pub at: [f32; 3],
    pub text: String,
    /// sRGB, as the lines.
    pub colour: [u8; 4],
    pub role: LabelRole,
    pub subject: Option<SubjectRef>,
}

/// What debug builders append: lines, labels, and `M`, the host's pickable
/// markers ([`DebugMarker`]).
#[derive(Clone, Debug, PartialEq)]
pub struct OverlayOut<M = AnalyticSubject> {
    pub lines: OverlayLines,
    pub labels: Vec<WorldLabel>,
    /// Pickable shapes: clicks and bands reach them.
    pub markers: Vec<M>,
}

impl<M> Default for OverlayOut<M> {
    fn default() -> Self {
        Self { lines: OverlayLines::default(), labels: Vec::new(), markers: Vec::new() }
    }
}

impl<M> OverlayOut<M> {
    pub fn extend(&mut self, other: OverlayOut<M>) {
        self.lines.vertices.extend(other.lines.vertices);
        self.lines.triangles.extend(other.lines.triangles);
        self.labels.extend(other.labels);
        self.markers.extend(other.markers);
    }

    pub fn label(&mut self, at: [f32; 3], text: impl Into<String>, colour: [u8; 4], role: LabelRole, subject: Option<SubjectRef>) {
        self.labels.push(WorldLabel { at, text: text.into(), colour, role, subject });
    }

    pub fn is_empty(&self) -> bool {
        self.lines.is_empty() && self.labels.is_empty() && self.markers.is_empty()
    }
}

/// One frame's overlay.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameOverlay<M = AnalyticSubject> {
    pub out: OverlayOut<M>,
    pub see_through: bool,
    pub labels: bool,
}

impl<M> Default for FrameOverlay<M> {
    fn default() -> Self {
        Self { out: OverlayOut::default(), see_through: false, labels: false }
    }
}

/// The view's overlay input: the overlays' lines, then `selection`'s on
/// top.
pub fn compose<M>(frame: &FrameOverlay<M>, selection: &OverlayInput) -> OverlayInput {
    let mut lines = frame.out.lines.clone();
    lines.extend(&selection.lines);
    OverlayInput { lines, see_through: frame.see_through, ..OverlayInput::default() }
}

// ---------------------------------------------------------------------------
// Shared glyphs: markers look alike across the debug builders.

/// A point marker's half size in world units, and its pick radius.
pub const MARKER_HALF: f32 = 0.12;
/// Segments in a circle.
const CIRCLE_SEGMENTS: usize = 24;

pub fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub fn normalized(a: [f32; 3]) -> Option<[f32; 3]> {
    let length = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    (length > 1e-6).then(|| scale(a, 1.0 / length))
}

/// The unit direction of a yaw and pitch (radians; yaw about +z from +x,
/// pitch up).
pub fn facing(yaw: f32, pitch: f32) -> [f32; 3] {
    [yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin()]
}

/// An octahedron about `at`.
pub fn glyph_diamond(lines: &mut OverlayLines, at: [f32; 3], half: f32, colour: [u8; 4]) {
    let tips = [[half, 0.0, 0.0], [0.0, half, 0.0], [-half, 0.0, 0.0], [0.0, -half, 0.0]];
    let (top, bottom) = (add(at, [0.0, 0.0, half]), add(at, [0.0, 0.0, -half]));
    for k in 0..4 {
        let a = add(at, tips[k]);
        let b = add(at, tips[(k + 1) % 4]);
        lines.line(a, b, colour);
        lines.line(a, top, colour);
        lines.line(a, bottom, colour);
    }
}

/// A line from `at` along `dir` (a unit vector), `length` long, with a head.
pub fn glyph_arrow(lines: &mut OverlayLines, at: [f32; 3], dir: [f32; 3], length: f32, colour: [u8; 4]) {
    let Some(dir) = normalized(dir) else { return };
    let tip = add(at, scale(dir, length));
    lines.line(at, tip, colour);
    let side = normalized(cross([0.0, 0.0, 1.0], dir)).unwrap_or([0.0, 1.0, 0.0]);
    let back = scale(dir, -length * 0.3);
    lines.line(tip, add(tip, add(back, scale(side, length * 0.15))), colour);
    lines.line(tip, add(tip, add(back, scale(side, -length * 0.15))), colour);
}

/// A horizontal circle.
pub fn glyph_circle(lines: &mut OverlayLines, centre: [f32; 3], radius: f32, colour: [u8; 4]) {
    let at = |k: usize| {
        let a = k as f32 / CIRCLE_SEGMENTS as f32 * std::f32::consts::TAU;
        add(centre, [radius * a.cos(), radius * a.sin(), 0.0])
    };
    for k in 0..CIRCLE_SEGMENTS {
        lines.line(at(k), at(k + 1), colour);
    }
}

/// An upright cylinder from `centre.z + lower` to `centre.z + upper`, with
/// four side lines.
pub fn glyph_cylinder(lines: &mut OverlayLines, centre: [f32; 3], radius: f32, lower: f32, upper: f32, colour: [u8; 4]) {
    let (bottom, top) = (add(centre, [0.0, 0.0, lower]), add(centre, [0.0, 0.0, upper]));
    glyph_circle(lines, bottom, radius, colour);
    glyph_circle(lines, top, radius, colour);
    for k in 0..4 {
        let a = k as f32 * std::f32::consts::FRAC_PI_2;
        let offset = [radius * a.cos(), radius * a.sin(), 0.0];
        lines.line(add(bottom, offset), add(top, offset), colour);
    }
}

/// Three great circles.
pub fn glyph_sphere(lines: &mut OverlayLines, centre: [f32; 3], radius: f32, colour: [u8; 4]) {
    let at = |k: usize, plane: usize| {
        let a = k as f32 / CIRCLE_SEGMENTS as f32 * std::f32::consts::TAU;
        let (c, s) = (radius * a.cos(), radius * a.sin());
        let offset = match plane {
            0 => [c, s, 0.0],
            1 => [c, 0.0, s],
            _ => [0.0, c, s],
        };
        add(centre, offset)
    };
    for plane in 0..3 {
        for k in 0..CIRCLE_SEGMENTS {
            lines.line(at(k, plane), at(k + 1, plane), colour);
        }
    }
}

/// A closed outline through `points`, and when `height` is above zero the
/// same outline `height` higher with an upright line at each point.
pub fn glyph_polygon(lines: &mut OverlayLines, points: &[[f32; 3]], height: f32, colour: [u8; 4]) {
    let n = points.len();
    if n < 2 {
        return;
    }
    let up = [0.0, 0.0, height];
    for k in 0..n {
        let (a, b) = (points[k], points[(k + 1) % n]);
        if n == 2 && k == 1 {
            break;
        }
        lines.line(a, b, colour);
        if height > 0.0 {
            lines.line(add(a, up), add(b, up), colour);
        }
    }
    if height > 0.0 {
        for &p in points {
            lines.line(p, add(p, up), colour);
        }
    }
}

/// A marker the engine's own tests collect: the shape as given.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum TestMarker {
    Point { subject: SubjectRef, origin: [f32; 3], radius: f32 },
    Sphere { subject: SubjectRef, origin: [f32; 3], radius: f32 },
    Box { subject: SubjectRef, origin: [f32; 3], half: [f32; 3], axes: [[f32; 3]; 3] },
    Cylinder { subject: SubjectRef, origin: [f32; 3], radius: f32, lower: f32, upper: f32 },
    Polygon { subject: SubjectRef, origin: [f32; 3], points: Vec<[f32; 3]>, height: f32 },
}

#[cfg(test)]
impl TestMarker {
    pub(crate) fn origin(&self) -> [f32; 3] {
        match self {
            TestMarker::Point { origin, .. }
            | TestMarker::Sphere { origin, .. }
            | TestMarker::Box { origin, .. }
            | TestMarker::Cylinder { origin, .. }
            | TestMarker::Polygon { origin, .. } => *origin,
        }
    }
}

#[cfg(test)]
impl DebugMarker for TestMarker {
    fn point(subject: SubjectRef, origin: [f32; 3], radius: f32) -> Self {
        TestMarker::Point { subject, origin, radius }
    }
    fn sphere(subject: SubjectRef, origin: [f32; 3], radius: f32) -> Self {
        TestMarker::Sphere { subject, origin, radius }
    }
    fn oriented_box(subject: SubjectRef, origin: [f32; 3], half: [f32; 3], axes: [[f32; 3]; 3]) -> Self {
        TestMarker::Box { subject, origin, half, axes }
    }
    fn cylinder(subject: SubjectRef, origin: [f32; 3], radius: f32, lower: f32, upper: f32) -> Self {
        TestMarker::Cylinder { subject, origin, radius, lower, upper }
    }
    fn polygon(subject: SubjectRef, origin: [f32; 3], points: Vec<[f32; 3]>, height: f32) -> Self {
        TestMarker::Polygon { subject, origin, points, height }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame's see-through flag reaches the overlay pass's input (the
    /// control: off stays off).
    #[test]
    fn compose_carries_see_through() {
        let frame = FrameOverlay::<TestMarker> { out: OverlayOut::default(), see_through: false, labels: true };
        assert!(!compose(&frame, &OverlayInput::default()).see_through);
        let on = FrameOverlay { see_through: true, ..frame };
        assert!(compose(&on, &OverlayInput::default()).see_through, "control: the toggle's pass");
    }

    #[test]
    fn glyphs_have_their_edges() {
        let mut lines = OverlayLines::default();
        glyph_diamond(&mut lines, [0.0; 3], 1.0, [255; 4]);
        assert_eq!(lines.len(), 12);
        let mut lines = OverlayLines::default();
        glyph_polygon(&mut lines, &[[0.0; 3], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], 2.0, [255; 4]);
        assert_eq!(lines.len(), 9, "three edges, three raised, three uprights");
        let mut lines = OverlayLines::default();
        glyph_polygon(&mut lines, &[[0.0; 3], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], 0.0, [255; 4]);
        assert_eq!(lines.len(), 3, "control: no height, the outline only");
        let mut lines = OverlayLines::default();
        glyph_cylinder(&mut lines, [0.0; 3], 1.0, -1.0, 2.0, [255; 4]);
        let zs: Vec<f32> = lines.vertices.iter().map(|v| v.position[2]).collect();
        assert!(zs.iter().all(|&z| z == -1.0 || z == 2.0));
    }

    #[test]
    fn facing_points_along_yaw_and_pitch() {
        let f = facing(std::f32::consts::FRAC_PI_2, 0.0);
        assert!(f[0].abs() < 1e-6 && (f[1] - 1.0).abs() < 1e-6);
        let up = facing(0.0, std::f32::consts::FRAC_PI_2);
        assert!((up[2] - 1.0).abs() < 1e-6);
    }
}
