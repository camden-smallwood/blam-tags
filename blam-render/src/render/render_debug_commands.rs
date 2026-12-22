//! Ares `render/render_debug_commands`: queued debug primitives and world labels composed per frame.
//!
//! A debug builder appends lines, labels and pickable markers to an
//! [`OverlayOut`]. The host keeps one per kind of overlay until its level
//! changes ([`KeptOverlay`]); a frame lists the kept ones ([`FrameOverlay`]),
//! and [`compose`] puts them before the selection's pieces without copying a
//! line. The pickable markers are the host's type ([`DebugMarker`]): the engine
//! says where and what shape, the host picks them.
//!
//! The shared glyphs ([`glyph_diamond`] and the rest) keep markers alike
//! across the debug builders.

use std::sync::Arc;

use blam_tags::math::real_math::{cross, plus as add, scaled as scale, unit_by_reciprocal_above};
use blam_sim::scenario::scenario_subjects::SubjectRef;

use crate::render::render_debug::{OverlayInput, OverlayLines, OverlayPiece};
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
    pub color: [u8; 4],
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
        self.lines.extend(&other.lines);
        self.labels.extend(other.labels);
        self.markers.extend(other.markers);
    }

    pub fn label(&mut self, at: [f32; 3], text: impl Into<String>, color: [u8; 4], role: LabelRole, subject: Option<SubjectRef>) {
        self.labels.push(WorldLabel { at, text: text.into(), color, role, subject });
    }

    pub fn is_empty(&self) -> bool {
        self.lines.is_empty() && self.labels.is_empty() && self.markers.is_empty()
    }
}

impl OverlayOut {
    /// As the host keeps it. `see_through`: its hidden parts show faint.
    pub fn keep(self, see_through: bool) -> KeptOverlay {
        KeptOverlay {
            piece: OverlayPiece { lines: Arc::new(self.lines), see_through },
            labels: self.labels.into(),
            markers: self.markers.into(),
        }
    }
}

/// One kind of overlay as built, kept until what it shows changes.
#[derive(Debug, Clone)]
pub struct KeptOverlay {
    pub piece: OverlayPiece,
    pub labels: Arc<[WorldLabel]>,
    pub markers: Arc<[AnalyticSubject]>,
}

/// One frame's overlays, in drawing order.
#[derive(Debug, Clone, Default)]
pub struct FrameOverlay {
    pub kept: Vec<Arc<KeptOverlay>>,
    pub labels: bool,
}

/// The overlays' pieces, then `selection`'s; `selection`'s other fields as they
/// are.
pub fn compose(frame: &FrameOverlay, selection: &OverlayInput) -> OverlayInput {
    let filled = frame.kept.iter().map(|kept| &kept.piece).filter(|piece| !piece.lines.is_empty());
    OverlayInput { pieces: filled.chain(&selection.pieces).cloned().collect(), ..selection.clone() }
}

// ---------------------------------------------------------------------------
// Shared glyphs: markers look alike across the debug builders.

/// A point marker's half size in world units, and its pick radius.
pub const MARKER_HALF: f32 = 0.12;

/// The unit direction of a yaw and pitch (radians; yaw about +z from +x,
/// pitch up).
pub fn facing(yaw: f32, pitch: f32) -> [f32; 3] {
    [yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin()]
}

/// An octahedron about `at`.
pub fn glyph_diamond(lines: &mut OverlayLines, at: [f32; 3], half: f32, color: [u8; 4]) {
    let tips = [[half, 0.0, 0.0], [0.0, half, 0.0], [-half, 0.0, 0.0], [0.0, -half, 0.0]];
    let (top, bottom) = (add(at, [0.0, 0.0, half]), add(at, [0.0, 0.0, -half]));
    for k in 0..4 {
        let a = add(at, tips[k]);
        let b = add(at, tips[(k + 1) % 4]);
        lines.line(a, b, color);
        lines.line(a, top, color);
        lines.line(a, bottom, color);
    }
}

/// A line from `at` along `dir` (a unit vector), `length` long, with a head.
pub fn glyph_arrow(lines: &mut OverlayLines, at: [f32; 3], dir: [f32; 3], length: f32, color: [u8; 4]) {
    let Some(dir) = unit_by_reciprocal_above(dir, 1e-6) else { return };
    let tip = add(at, scale(dir, length));
    lines.line(at, tip, color);
    let side = unit_by_reciprocal_above(cross([0.0, 0.0, 1.0], dir), 1e-6).unwrap_or([0.0, 1.0, 0.0]);
    let back = scale(dir, -length * 0.3);
    lines.line(tip, add(tip, add(back, scale(side, length * 0.15))), color);
    lines.line(tip, add(tip, add(back, scale(side, -length * 0.15))), color);
}

/// A horizontal circle.
pub fn glyph_circle(lines: &mut OverlayLines, center: [f32; 3], radius: f32, color: [u8; 4]) {
    lines.circle(center, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], radius, color);
}

/// An upright cylinder from `center.z + lower` to `center.z + upper`, with
/// four side lines.
pub fn glyph_cylinder(lines: &mut OverlayLines, center: [f32; 3], radius: f32, lower: f32, upper: f32, color: [u8; 4]) {
    let (bottom, top) = (add(center, [0.0, 0.0, lower]), add(center, [0.0, 0.0, upper]));
    glyph_circle(lines, bottom, radius, color);
    glyph_circle(lines, top, radius, color);
    for k in 0..4 {
        let a = k as f32 * std::f32::consts::FRAC_PI_2;
        let offset = [radius * a.cos(), radius * a.sin(), 0.0];
        lines.line(add(bottom, offset), add(top, offset), color);
    }
}

/// Three great circles.
pub fn glyph_sphere(lines: &mut OverlayLines, center: [f32; 3], radius: f32, color: [u8; 4]) {
    lines.sphere(center, radius, color);
}

/// A closed outline through `points`, and when `height` is above zero the
/// same outline `height` higher with an upright line at each point.
pub fn glyph_polygon(lines: &mut OverlayLines, points: &[[f32; 3]], height: f32, color: [u8; 4]) {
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
        lines.line(a, b, color);
        if height > 0.0 {
            lines.line(add(a, up), add(b, up), color);
        }
    }
    if height > 0.0 {
        for &p in points {
            lines.line(p, add(p, up), color);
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

    /// Every piece keeps its own see-through and depth flags, the selection's
    /// comes last, and what the selection has beside lines stays.
    #[test]
    fn composing_keeps_each_piece_and_puts_the_selection_last() {
        let out = |write_depth: bool| {
            let mut out = OverlayOut::<AnalyticSubject>::default();
            out.lines.line([0.0; 3], [1.0; 3], [255; 4]);
            out.lines.write_depth = write_depth;
            out
        };
        let kept = vec![Arc::new(out(true).keep(false)), Arc::new(OverlayOut::default().keep(true)), Arc::new(out(false).keep(true))];
        let handles = Arc::new(out(false).lines);
        let selection = OverlayInput { pieces: vec![out(false).keep(false).piece], on_top: Some(Arc::clone(&handles)), revision: 7, ..OverlayInput::default() };
        let input = compose(&FrameOverlay { kept: kept.clone(), labels: true }, &selection);
        let flags: Vec<(bool, bool)> = input.pieces.iter().map(|piece| (piece.see_through, piece.lines.write_depth)).collect();
        assert_eq!(flags, [(false, true), (true, false), (false, false)], "the empty one is left out");
        assert!(Arc::ptr_eq(&input.pieces[0].lines, &kept[0].piece.lines), "no line is copied");
        assert!(input.on_top.is_some_and(|lines| Arc::ptr_eq(&lines, &handles)));
        assert_eq!(input.revision, 7);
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
