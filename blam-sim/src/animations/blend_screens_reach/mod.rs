//! Reach's NEW blend screens: the aim, look and other pose overlays a
//! data-driven graph lays over an action, each a yaw and pitch turned into up
//! to three weighted frames of an overlay. A unit is held at rest, aiming and
//! looking dead ahead ([`aim`]). See
//! `docs/reach-preview-research/blend_screens.md`.

use std::sync::Arc;

use blam_tags::OverlayDelta;
use blam_tags::animation::{AnimationId, BlendScreenAxes, GraphBlendScreen, ModelAnimationGraph};
use blam_tags::math::real_math::{cross, dot, lerp, minus};
use blam_tags::math::{RealOrientation, RealPoint3d, RealQuaternion};

use crate::animations::animation_pose::Pass;

/// The weights' `EPS`.
pub(super) const EPS: f32 = 0.0001;

/// How the frames of an overlay lie over the aim, kept with the clip.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct BlendScreen {
    data: BlendScreenData,
    /// `attempt piece-wise blending`.
    piecewise: bool,
}

impl BlendScreen {
    /// The screen of overlay `clip` of `graph`, out of the clip's `bytes`, if
    /// the graph mixes on the data-driven board.
    pub(super) fn of(graph: &ModelAnimationGraph, clip: usize, bytes: &[u8]) -> Option<Self> {
        if !graph.data_driven {
            return None;
        }
        let data = BlendScreenData::parse(graph.section(clip, bytes, "blend_screen_data")?)?;
        let plays = |screen: &&GraphBlendScreen| screen.animation.and_then(AnimationId::local) == Some(clip);
        let piecewise = graph.blend_screens.iter().find(plays).is_some_and(|screen| screen.piecewise);
        Some(Self { data, piecewise })
    }

    /// What is laid for an aim, `weight` of it
    /// (`compute_node_orientations_from_blend_screen_with_object_space_override`):
    /// the first weighted frame is the base, the others blend into it, and a
    /// sphere's pitch-only frame past the break is laid on its own.
    pub(super) fn passes(&self, yaw: f32, pitch: f32, weight: f32) -> [Option<Pass>; 2] {
        let Some((weights, frames, breaks)) = self.data.weights(yaw, pitch) else { return [None; 2] };
        let mut weighted = (0..breaks.unwrap_or(3)).filter(|&index| weights[index] > EPS);
        let base = weighted.next().map_or(0, |index| frames[index]);
        let mut extras = [None; 2];
        for (extra, index) in extras.iter_mut().zip(weighted) {
            *extra = Some((frames[index], weights[index]));
        }
        let pass = |base: usize, extras: [Option<(usize, f32)>; 2], weight: f32| {
            (weight > EPS).then_some(Pass { base, extras, weight })
        };
        if breaks.is_none() {
            return [pass(base, extras, weight), None];
        }
        let alone = if weights[2] > EPS { weights[2] } else { 0.0 };
        let first = if self.piecewise { weight } else { weight * (1.0 - alone) };
        [pass(base, extras, first), pass(frames[2], [None; 2], weight * alone)]
    }
}

/// A screen's layout of frames over yaw and pitch.
#[derive(Debug, Clone, PartialEq)]
struct BlendScreenData {
    kind: u8,
    /// Yaw and pitch, radians; point i is frame i.
    points: Vec<[f32; 2]>,
    /// Segments' two vertices and their links, or triangles' three and theirs.
    elements: Vec<[u8; 6]>,
}

impl BlendScreenData {
    fn parse(section: &[u8]) -> Option<Self> {
        let byte = |at: usize| section.get(at).copied();
        let word = |at: usize| {
            Some(u32::from_le_bytes(section.get(at..at + 4)?.try_into().ok()?) as usize)
        };
        let float = |at: usize| {
            Some(f32::from_le_bytes(
                section.get(at..at + 4)?.try_into().ok()?,
            ))
        };
        let (kind, points, count) = (byte(0)?, byte(1)? as usize, byte(2)? as usize);
        let (points_at, elements_at) = (word(4)?, word(8)?);
        let points = (0..points)
            .map(|index| {
                Some([
                    float(points_at + 8 * index)?,
                    float(points_at + 8 * index + 4)?,
                ])
            })
            .collect::<Option<Vec<_>>>()?;
        let stride = if kind == 0 { 4 } else { 8 };
        let elements = (0..count)
            .map(|index| {
                let at = elements_at + stride * index;
                Some(if kind == 0 {
                    [byte(at)?, byte(at + 1)?, 0, byte(at + 2)?, byte(at + 3)?, 0]
                } else {
                    [
                        byte(at)?,
                        byte(at + 1)?,
                        byte(at + 2)?,
                        byte(at + 3)?,
                        byte(at + 4)?,
                        byte(at + 5)?,
                    ]
                })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            kind,
            points,
            elements,
        })
    }

    /// `set_euler_angles`' bounds: a sphere's all the way round, the
    /// others the reach of their points.
    fn clamped(&self, yaw: f32, pitch: f32) -> (f32, f32) {
        if self.kind == 2 {
            let pi = std::f32::consts::PI;
            return (yaw.clamp(-pi, pi), pitch.clamp(-pi, pi));
        }
        let bound = |axis: usize| {
            let values = self.points.iter().map(|point| point[axis]);
            (
                values.clone().fold(f32::INFINITY, f32::min),
                values.fold(f32::NEG_INFINITY, f32::max),
            )
        };
        let ((low_yaw, high_yaw), (low_pitch, high_pitch)) = (bound(0), bound(1));
        // An axis whose points are all NaN folds to an inverted range, which
        // `clamp` would panic on: leave that axis as asked.
        let within = |value: f32, low: f32, high: f32| {
            if low > high { value } else { value.clamp(low, high) }
        };
        (
            within(yaw, low_yaw, high_yaw),
            within(pitch, low_pitch, high_pitch),
        )
    }

    /// `compute_frame_weights_from_blend_screen_data`: interpolation weights
    /// and their frames, and the index the second blend breaks at.
    fn weights(
        &self,
        yaw: f32,
        pitch: f32,
    ) -> Option<([f32; 3], [usize; 3], Option<usize>)> {
        let (yaw, pitch) = self.clamped(yaw, pitch);
        match self.kind {
            0 => self
                .segments(yaw, pitch)
                .map(|(weights, frames)| (weights, frames, None)),
            1 => self
                .triangulation(yaw, pitch)
                .map(|(weights, frames)| (weights, frames, None)),
            2 => self.sphere(yaw, pitch),
            _ => None,
        }
    }

    fn point(&self, index: u8) -> [f32; 2] {
        self.points.get(index as usize).copied().unwrap_or([0.0; 2])
    }

    /// `compute_frame_weights_from_linear_segments`.
    fn segments(&self, yaw: f32, pitch: f32) -> Option<([f32; 3], [usize; 3])> {
        if self.points.len() == 1 {
            return Some(([1.0, 0.0, 0.0], [0; 3]));
        }
        let (first, last) = (self.elements.first()?, self.elements.last()?);
        let snap = |value: f32| if value.abs() < EPS { 0.0 } else { value };
        let p = [snap(yaw), snap(pitch)];
        let start = self.point(first[0]);
        let end = self.point(last[1]);
        let (q, _) = closest_on_line2(p, start, sub2(end, start));
        let reached = length2_squared(sub2(q, start));
        for segment in &self.elements {
            let (a, b) = (self.point(segment[0]), self.point(segment[1]));
            if length2_squared(sub2(a, start)) <= reached
                && reached <= length2_squared(sub2(b, start))
            {
                let length = length2_squared(sub2(b, a)).sqrt();
                let t = if length > EPS {
                    length2_squared(sub2(p, a)).sqrt() / length
                } else {
                    0.0
                };
                return Some((
                    [1.0 - t, t, 0.0],
                    [segment[0] as usize, segment[1] as usize, 0],
                ));
            }
        }
        None
    }

    /// `compute_weights_from_raw_triangulation`: the first triangle holding
    /// the point, or the nearest edge of the hull.
    fn triangulation(&self, yaw: f32, pitch: f32) -> Option<([f32; 3], [usize; 3])> {
        let snap = |value: f32| if value.abs() < EPS { 0.0 } else { value };
        let p = [snap(yaw), snap(pitch)];
        let frames = |triangle: &[u8; 6]| {
            [
                triangle[0] as usize,
                triangle[1] as usize,
                triangle[2] as usize,
            ]
        };
        for triangle in &self.elements {
            let [a, b, c] = [0, 1, 2].map(|corner| self.point(triangle[corner]));
            if point_in_triangle2(p, a, b, c) {
                let (u, v, w) = barycentric2(p, a, b, c);
                return Some((to_interpolation(u, v, w), frames(triangle)));
            }
        }
        let mut best: Option<(f32, &[u8; 6], usize)> = None;
        for triangle in &self.elements {
            for edge in 0..3 {
                if triangle[3 + edge] != 0xFF {
                    continue;
                }
                let (a, b) = (
                    self.point(triangle[edge]),
                    self.point(triangle[(edge + 1) % 3]),
                );
                let (q, _) = closest_on_line2(p, a, sub2(b, a));
                let distance = length2_squared(sub2(p, q));
                if best.is_none_or(|(known, _, _)| distance < known) {
                    best = Some((distance, triangle, edge));
                }
            }
        }
        let (_, triangle, edge) = best?;
        let (a, b) = (
            self.point(triangle[edge]),
            self.point(triangle[(edge + 1) % 3]),
        );
        let (_, s) = closest_on_line2(p, a, sub2(b, a));
        let mut weights = [0.0; 3];
        weights[(edge + 1) % 3] = s;
        weights[edge] = 1.0 - s;
        Some((weights, frames(triangle)))
    }

    /// `compute_frame_weights_from_sample_sphere_triangulation`, its stale
    /// pitch-only vertex as both builds keep it.
    fn sphere(&self, yaw: f32, pitch: f32) -> Option<([f32; 3], [usize; 3], Option<usize>)> {
        if self.points.len() < 4 {
            return None;
        }
        let ray = direction(yaw, pitch);
        let mut pitch_only: Option<usize> = None;
        // The closest hit so far: its distance, weights, corners and corner directions.
        type Hit = (f32, [f32; 3], [usize; 3], [[f32; 3]; 3]);
        let mut best: Option<Hit> = None;
        let mut breaks = None;
        for triangle in &self.elements {
            breaks = None;
            let mut corners = [
                triangle[0] as usize,
                triangle[1] as usize,
                triangle[2] as usize,
            ];
            let original = corners;
            let mut slot = None;
            for (index, corner) in corners.iter().enumerate() {
                let [y, p] = self.points.get(*corner).copied().unwrap_or([0.0; 2]);
                if y.abs() < EPS && p.abs() > EPS {
                    if slot.is_none() {
                        slot = Some(index);
                        pitch_only = Some(*corner);
                    } else {
                        slot = None;
                        pitch_only = None;
                    }
                }
            }
            if let Some(slot) = slot {
                corners.swap(slot, 2);
                breaks = Some(2);
            }
            let on_sphere = |corner: usize| {
                let [y, p] = self.points.get(corner).copied().unwrap_or([0.0; 2]);
                direction(y, p)
            };
            let q = corners.map(on_sphere);
            let normal = cross(minus(q[1], q[0]), minus(q[2], q[0]));
            let length = dot(normal, normal).sqrt();
            let (normal, distance) = if length < EPS {
                ([0.0; 3], 0.0)
            } else {
                let normal = normal.map(|value| value / length);
                (normal, dot(normal, q[0]))
            };
            let along = dot(normal, ray);
            if along.abs() <= EPS {
                continue;
            }
            let t = distance / along;
            if t <= 0.0 {
                continue;
            }
            let hit = ray.map(|value| value * t);
            let (a, b, c) = barycentric3(hit, q[0], q[1], q[2]);
            if a >= -EPS && b >= -EPS && c >= -EPS {
                let mut weights = to_interpolation(a, b, c);
                if let Some(only) = pitch_only {
                    let only_pitch = self.points.get(only).map_or(0.0, |point| point[1]);
                    if only_pitch.abs() >= EPS {
                        weights[2] = (pitch / only_pitch).clamp(0.0, 1.0);
                    }
                }
                return Some((weights, corners, breaks));
            }
            if best.is_none_or(|(known, ..)| t < known) {
                best = Some((t, [a, b, c], original, original.map(on_sphere)));
            }
        }
        let (t, kept, corners, q) = best?;
        let hit = ray.map(|value| value * t);
        let mut order = [0usize, 1, 2];
        order.sort_by(|left, right| {
            kept[*right]
                .partial_cmp(&kept[*left])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let (_, s) = closest_on_line3(hit, q[order[0]], minus(q[order[1]], q[order[0]]));
        Some(([1.0 - s, s, 0.0], order.map(|index| corners[index]), breaks))
    }
}

fn sub2(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn length2_squared(a: [f32; 2]) -> f32 {
    a[0] * a[0] + a[1] * a[1]
}

fn cross2(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[1] - a[1] * b[0]
}

/// `closest_point_on_line`: the point and how far along, pinned to the segment.
fn closest_on_line2(p: [f32; 2], a: [f32; 2], d: [f32; 2]) -> ([f32; 2], f32) {
    let length = length2_squared(d).sqrt();
    if length <= EPS {
        return (a, 0.0);
    }
    let t = ((sub2(p, a)[0] * d[0] + sub2(p, a)[1] * d[1]) / length / length).clamp(0.0, 1.0);
    ([a[0] + d[0] * t, a[1] + d[1] * t], t)
}

/// `point_in_triangle2d`, for counter-clockwise triangles.
fn point_in_triangle2(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    if cross2(sub2(b, a), sub2(c, a)).abs() < EPS {
        return false;
    }
    [(a, b), (b, c), (c, a)].iter().all(|(u, v)| {
        let w = sub2(p, *u);
        let length = length2_squared(w).sqrt();
        let s = if length >= EPS {
            cross2(sub2(*v, *u), w) / length
        } else {
            0.0
        };
        s > -EPS
    })
}

fn barycentric2(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> (f32, f32, f32) {
    let area = |x: [f32; 2], y: [f32; 2], z: [f32; 2]| 0.5 * cross2(sub2(x, z), sub2(y, z));
    let whole = area(a, b, c);
    if whole.abs() < EPS {
        return (0.0, 0.0, 0.0);
    }
    let v = area(a, p, c) / whole;
    let w = area(a, b, p) / whole;
    (1.0 - v - w, v, w)
}

/// `barycentric_coordinates_to_interpolation_weights`.
fn to_interpolation(a: f32, b: f32, c: f32) -> [f32; 3] {
    let s = a + b;
    if s.abs() > EPS {
        [a / s, b / s, c]
    } else {
        [a, b, c]
    }
}

/// `vector3d_from_euler_angles2d`.
fn direction(yaw: f32, pitch: f32) -> [f32; 3] {
    [
        yaw.cos() * pitch.cos(),
        yaw.sin() * pitch.cos(),
        pitch.sin(),
    ]
}

fn closest_on_line3(p: [f32; 3], a: [f32; 3], d: [f32; 3]) -> ([f32; 3], f32) {
    let length = dot(d, d).sqrt();
    if length <= EPS {
        return (a, 0.0);
    }
    let t = (dot(minus(p, a), d) / length / length).clamp(0.0, 1.0);
    ([a[0] + d[0] * t, a[1] + d[1] * t, a[2] + d[2] * t], t)
}

pub fn barycentric3(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> (f32, f32, f32) {
    let across = cross(minus(a, c), minus(b, c));
    let length = dot(across, across).sqrt();
    if length < EPS {
        return (0.0, 0.0, 0.0);
    }
    let normal = across.map(|value| value / length);
    let whole = 0.5 * dot(across, normal);
    if whole.abs() < EPS {
        return (0.0, 0.0, 0.0);
    }
    let v = 0.5 * dot(cross(minus(a, c), minus(p, c)), normal) / whole;
    let w = 0.5 * dot(cross(minus(a, p), minus(b, p)), normal) / whole;
    (1.0 - v - w, v, w)
}

/// One blend screen that a unit standing at rest runs: an overlay
/// (`OverlayPlay`) with [`aim`] for its `screen`.
#[derive(Debug, Clone, PartialEq)]
pub struct Screen {
    /// In [`ModelAnimationGraph::clips`] of the graph that has the group.
    pub animation: u16,
    pub weight: f32,
    /// The nodes of that graph it may move (`NodeMap::masked`). `None`: all.
    pub mask: Option<Arc<[bool]>>,
}

/// The screens of overlay group `group` of `graph` that a unit standing at
/// rest runs, in the group's order: weapon up, so `active only when weapon
/// down` is off, no damage, no motion, and the object functions a screen weighs
/// by at their rest of 1. None on a graph that does not mix on the data-driven
/// board.
pub fn screens(graph: &ModelAnimationGraph, group: usize) -> Vec<Screen> {
    let Some(group) = graph.overlay_groups.get(group).filter(|_| graph.data_driven) else {
        return Vec::new();
    };
    group
        .screens
        .iter()
        .filter_map(|&(screen, mask)| {
            let screen = graph.blend_screens.get(usize::from(screen))?;
            let weight = weight_at_rest(graph, screen);
            if screen.weapon_down_only || weight.is_nan() || weight <= 0.0 {
                return None;
            }
            let animation = u16::try_from(screen.animation?.local()?).ok()?;
            let mask = mask.and_then(|mask| graph.node_masks.get(usize::from(mask))).cloned();
            Some(Screen { animation, weight, mask })
        })
        .collect()
}

fn weight_at_rest(graph: &ModelAnimationGraph, screen: &GraphBlendScreen) -> f32 {
    // Only an object function and no source at all read 1; every other source
    // (speed, damage, a state function) reads 0 on a unit that stands still.
    let [_, _, by_function] = screen.by_function;
    let input = match &screen.data {
        BlendScreenAxes::Functions { weight, .. } if by_function || weight.is_empty() => 1.0,
        BlendScreenAxes::Functions { .. } | BlendScreenAxes::Bounds => 0.0,
    };
    let function = screen.weight_function.and_then(|function| graph.functions.get(usize::from(function))?.as_ref());
    function.map_or(input, |function| function.evaluate(input, 0.0)).clamp(0.0, 1.0)
}

/// `remap_and_blend_unpacked_data_to_target<1,0>`: each component both frames
/// animate moved toward `from`'s by `weight`.
pub(super) fn blend_into(into: &mut OverlayDelta, from: &OverlayDelta, weight: f32) {
    if let (Some(a), Some(b)) = (into.rotation, from.rotation) {
        into.rotation = Some(a.nlerp(b, weight));
    }
    if let (Some(a), Some(b)) = (into.translation, from.translation) {
        into.translation =
            Some(RealPoint3d { x: lerp(a.x, b.x, weight), y: lerp(a.y, b.y, weight), z: lerp(a.z, b.z, weight) });
    }
    if let (Some(a), Some(b)) = (into.scale, from.scale) {
        into.scale = Some(lerp(a, b, weight));
    }
}

/// `rotation_blender`, `translation_blender` and `scale_blender`: modes 2
/// (whole, from nearly full weight on) and 3 (by `weight`, the turn left
/// unnormalized as the game does).
pub(super) fn lay(transform: &mut RealOrientation, delta: &OverlayDelta, weight: f32) {
    let weight = if weight > 1.0 - EPS { 1.0 } else { weight };
    if let Some(turn) = delta.rotation {
        let turn = if weight == 1.0 {
            turn
        } else {
            let sign = if turn.w < 0.0 { -1.0 } else { 1.0 };
            RealQuaternion {
                i: turn.i * weight,
                j: turn.j * weight,
                k: turn.k * weight,
                w: sign + (turn.w - sign) * weight,
            }
        };
        transform.rotation = transform.rotation * turn;
    }
    if let Some(moved) = delta.translation {
        transform.translation = transform.translation + moved.as_vector() * weight;
    }
    if let Some(scale) = delta.scale {
        transform.scale *= 1.0 + weight * (scale - 1.0);
    }
}

/// Where a unit at rest aims and looks, yaw then pitch in radians: dead ahead.
/// `H2_SHOT_AIM=yaw,pitch` (degrees) turns a test shot's.
pub fn aim() -> [f32; 2] {
    #[cfg(any(test, feature = "test-support"))]
    if let Ok(aim) = std::env::var("H2_SHOT_AIM") {
        let mut parts = aim
            .split(',')
            .map(|part| part.trim().parse::<f32>().unwrap_or(0.0).to_radians());
        return [parts.next().unwrap_or(0.0), parts.next().unwrap_or(0.0)];
    }
    [0.0; 2]
}

#[cfg(test)]
mod own_tests;
