//! An animation pose: node transforms, decoded and preview poses, and the blends between them.

use crate::models::render_model_markers::RenderModelPreviewNode;
use blam_tags::math::{RealQuaternion, RealVector3d};
use blam_tags::{NodeTransform, Skeleton};

/// One node's transform at one frame, parent-local.
#[derive(Debug, Clone, Copy)]
pub struct PreviewNodeTransform {
    pub rotation: [f32; 4],
    pub translation: [f32; 3],
    pub scale: f32,
}

impl PreviewNodeTransform {
    pub fn from_node_transform(transform: &NodeTransform) -> Self {
        // The engine decodes rotations exactly as the game does, and the game
        // has no zero-to-identity rule: its normalize multiplies by
        // 1/sqrt(dot(q, q)) unguarded, so a corrupt key can come out NaN. The
        // preview must still draw, so a non-finite rotation stands as identity
        // here, where every decoded pose enters the preview.
        let rotation = transform.rotation.normalized().to_array();
        let rotation = if rotation.iter().all(|value| value.is_finite()) {
            rotation
        } else {
            RealQuaternion::IDENTITY.to_array()
        };
        Self {
            rotation,
            translation: [
                transform.translation.x,
                transform.translation.y,
                transform.translation.z,
            ],
            // A scale of 0 is real data: a clip hides a node (a magazine, a
            // grenade) by scaling it to nothing, and the world pose carries
            // that through its subtree. Only a non-finite scale is junk.
            scale: if transform.scale.is_finite() {
                transform.scale
            } else {
                1.0
            },
        }
    }
}

/// A decoded animation in SKELETON node order, straight off the worker. The
/// handler maps it onto the preview's node order by name.
#[derive(Debug, Clone)]
pub struct DecodedAnimationPose {
    pub skeleton_names: Vec<String>,
    pub frames: Vec<Vec<PreviewNodeTransform>>,
    /// The animation's `loop frame index`.
    pub loop_frame: usize,
    /// What the clip solves after its sampled pose, in order.
    pub solvers: Vec<std::sync::Arc<dyn crate::animations::animation_ik::solve::PoseSolver>>,
    /// The clip's root movement (its `frame info type` data), kept apart
    /// from `frames`: the preview plays animations in place, so it never
    /// moves the drawn pose; scene sound reads the root's speed from it
    /// ([`RootMovement::horizontal_speed`]). Empty for a clip without
    /// movement and for the decoders that do not carry it.
    pub movement: RootMovement,
}

impl DecodedAnimationPose {
    pub fn new(
        skeleton: &Skeleton,
        pose: &blam_tags::Pose,
        loop_frame: usize,
    ) -> Self {
        Self {
            loop_frame,
            solvers: Vec::new(),
            movement: RootMovement::default(),
            skeleton_names: skeleton
                .nodes
                .iter()
                .map(|node| node.name.clone())
                .collect(),
            frames: pose
                .frames
                .iter()
                .map(|frame| {
                    frame
                        .iter()
                        .map(PreviewNodeTransform::from_node_transform)
                        .collect()
                })
                .collect(),
        }
    }
}

/// A decoded animation mapped onto `RenderModelPreview::nodes` order, ready
/// to sample every draw frame.
#[derive(Debug, Clone)]
pub struct PreviewAnimationPose {
    /// Which list entry this is, so a stale selection change re-decodes.
    pub animation_index: usize,
    /// `frames[frame][preview_node]`, parent-local.
    pub frames: Vec<Vec<PreviewNodeTransform>>,
    /// How far any frame can carry a node from the model origin; see
    /// [`PreviewAnimationPose::new`]. Worked out once here: the camera needs
    /// it every frame, and it walks every node of every frame.
    pub reach: f32,
    /// The frame looping playback continues from after the last; 0 restarts.
    pub loop_frame: usize,
    /// What the clip solves after each sampled pose, in order.
    pub solvers: Vec<std::sync::Arc<dyn crate::animations::animation_ik::solve::PoseSolver>>,
    /// The clip's root movement ([`DecodedAnimationPose::movement`]); never
    /// drawn.
    pub movement: RootMovement,
}

impl PreviewAnimationPose {
    /// `frames` in `nodes`' order, whose parents bound how far a frame
    /// carries a node ([`pose_reach_bound`]).
    pub fn new(
        animation_index: usize,
        frames: Vec<Vec<PreviewNodeTransform>>,
        nodes: &[RenderModelPreviewNode],
    ) -> Self {
        let reach = pose_reach_bound(&frames, nodes);
        Self {
            animation_index,
            frames,
            reach,
            loop_frame: 0,
            solvers: Vec::new(),
            movement: RootMovement::default(),
        }
    }
}

/// One frame of a clip's root movement, in the root's horizontal plane.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RootMovementFrame {
    /// How far the root moves from this frame to the next, world units, in
    /// the root's heading at this frame (forward `dx`, left `dy`). The
    /// codec's values are world units: the JMA writer scales them by 100
    /// only on export (`blam_tags::animation::jma`, `write_transform`).
    pub dx: f32,
    pub dy: f32,
    /// How far the root turns about up over the frame, radians.
    pub dyaw: f32,
}

/// A clip's per-frame root movement (`MovementData`), as scene sound reads
/// it for the root's speed. Frame `i` is the travel from frame `i` to
/// `i + 1`, the last frame's toward the end of the clip, as the JMA writer
/// folds it (`advance_movement`: each delta in the heading accumulated
/// before it, then the frame's turn).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RootMovement {
    pub frames: Vec<RootMovementFrame>,
}

impl RootMovement {
    /// The horizontal part of `movement`. Delta kinds keep their per-frame
    /// `dx`, `dy` and turn (the yaw of the frame's rotation: a yaw-only
    /// quaternion for `dx,dy,dyaw` and `dx,dy,dz,dyaw`, the angle-axis
    /// rotation's yaw for `dx,dy,dz,dangle-axis`). `XyzAbsolute` holds a
    /// root position per frame, so frame `i`'s travel is the next frame's
    /// position less its own, and the last frame's is none **\[inferred\]**:
    /// nothing traced where an absolute path goes after its last frame.
    pub fn from_movement(movement: &blam_tags::MovementData) -> Self {
        if movement.kind.is_absolute() {
            let positions = &movement.frames;
            let frames = (0..positions.len())
                .map(|i| match positions.get(i + 1) {
                    Some(next) => RootMovementFrame { dx: next.dx - positions[i].dx, dy: next.dy - positions[i].dy, dyaw: 0.0 },
                    None => RootMovementFrame::default(),
                })
                .collect();
            return Self { frames };
        }
        let frames = movement
            .frames
            .iter()
            .map(|frame| {
                let q = frame.rotation;
                let dyaw = (2.0 * (q.w * q.k + q.i * q.j)).atan2(1.0 - 2.0 * (q.j * q.j + q.k * q.k));
                RootMovementFrame { dx: frame.dx, dy: frame.dy, dyaw: if dyaw.is_finite() { dyaw } else { 0.0 } }
            })
            .collect();
        Self { frames }
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// The root's horizontal travel, world units, as the clip runs from
    /// frame position `from` to `to` (unwrapped, as `ClipPlay` reports a
    /// step: past `frame_count` a looping clip continues from `loop_frame`,
    /// `looped_frame_position`; with `loop_frame` at `frame_count` the clip
    /// does not loop and stops at its end). Each frame's travel spreads
    /// evenly over it, turned by the heading the step has turned through so
    /// far (relative to where the step began: only the length is used).
    /// Also the clip frames it ran over, clamped to the clip.
    /// `None` without movement, for a step that does not run forward, or
    /// one that runs over no frame of the clip.
    pub fn horizontal_travel(&self, from: f32, to: f32, frame_count: f32, loop_frame: f32) -> Option<([f32; 2], f32)> {
        if self.frames.is_empty() || !(from.is_finite() && to.is_finite() && frame_count.is_finite() && loop_frame.is_finite()) {
            return None;
        }
        if to <= from || frame_count <= 0.0 || from < 0.0 {
            return None;
        }
        let lap = frame_count - loop_frame;
        let looping = loop_frame >= 0.0 && lap >= 1.0;
        let (mut at, mut end) = (from, to);
        let (mut x, mut y, mut heading, mut ran) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        // A step is at most a few frames (the preview's 0.1 s hitch cap);
        // the bound only keeps a corrupt one finite.
        for _ in 0..100_000 {
            if at >= end {
                break;
            }
            if at >= frame_count {
                if !looping {
                    break;
                }
                // Past the end: on from the loop frame, the rest of the
                // step with it.
                let back = ((at - frame_count) / lap).floor() * lap + lap;
                at -= back;
                end -= back;
                continue;
            }
            let index = at.floor();
            let stop = end.min(index + 1.0).min(frame_count);
            let part = stop - at;
            if let Some(frame) = self.frames.get(index as usize) {
                let (sin, cos) = heading.sin_cos();
                x += part * (frame.dx * cos - frame.dy * sin);
                y += part * (frame.dx * sin + frame.dy * cos);
                heading += part * frame.dyaw;
            }
            ran += part;
            at = stop;
        }
        (ran > 0.0 && x.is_finite() && y.is_finite()).then_some(([x, y], ran))
    }

    /// The root's horizontal speed, world units per second, over a step
    /// from `from` to `to` ([`Self::horizontal_travel`]): the travel's
    /// length over the clip seconds it ran (`frames_per_second`, the
    /// authored rate, 30). The clip's own seconds, not the preview's
    /// playback rate: a slowed preview plays the same gait.
    pub fn horizontal_speed(&self, from: f32, to: f32, frame_count: f32, loop_frame: f32, frames_per_second: f32) -> Option<f32> {
        let ([x, y], ran) = self.horizontal_travel(from, to, frame_count, loop_frame)?;
        if !frames_per_second.is_finite() || frames_per_second <= 0.0 {
            return None;
        }
        let speed = (x * x + y * y).sqrt() / (ran / frames_per_second);
        speed.is_finite().then_some(speed)
    }
}

/// How far a decoded pose can carry any node from the model origin: down
/// each node's real parent chain, as the world pose compounds it
/// (`world_pose`: a child's translation scaled by its parent's world scale,
/// its scale times the parent's), each link's translation norm added to its
/// parent's reach. Rotations preserve norms, so a node can never be further
/// out than that; nested scales of 2 and 2 put a grandchild's link 4 times
/// out, and the bound says so. It sizes the camera's depth window.
fn pose_reach_bound(frames: &[Vec<PreviewNodeTransform>], nodes: &[RenderModelPreviewNode]) -> f32 {
    let mut reach = 0.0f32;
    // Each node's reach and world scale this frame, parents first.
    let mut chain: Vec<(f32, f32)> = Vec::with_capacity(nodes.len());
    for frame in frames {
        chain.clear();
        for (index, transform) in frame.iter().enumerate() {
            let [x, y, z] = transform.translation;
            let link = (x * x + y * y + z * z).sqrt();
            let parent = nodes
                .get(index)
                .and_then(|node| usize::try_from(node.parent).ok())
                .and_then(|parent| chain.get(parent).copied());
            let (out, scale) = match parent {
                Some((parent_reach, parent_scale)) => {
                    (parent_reach + parent_scale * link, parent_scale * transform.scale.abs())
                }
                None => (link, transform.scale.abs()),
            };
            reach = reach.max(out);
            chain.push((out, scale));
        }
    }
    if reach.is_finite() { reach } else { 0.0 }
}


/// Blend one node between two frames — nlerp on the shorter arc for the
/// rotation, lerp for translation and scale — falling back to the node's own
/// bind pose when the animation carries no entry for it.
pub fn blend_transforms(
    a: Option<&PreviewNodeTransform>,
    b: Option<&PreviewNodeTransform>,
    blend: f32,
    node: &RenderModelPreviewNode,
) -> (RealQuaternion, RealVector3d, f32) {
    let bind = PreviewNodeTransform {
        rotation: node.bind_rotation,
        translation: node.bind_translation,
        scale: 1.0,
    };
    let a = a.unwrap_or(&bind);
    let b = b.unwrap_or(&bind);
    let qa = quat(a.rotation);
    let mut qb = quat(b.rotation);
    if qa.dot(qb) < 0.0 {
        qb = -qb;
    }
    let rotation = qa.nlerp(qb, blend).normalized();
    let translation = RealVector3d {
        i: a.translation[0] + (b.translation[0] - a.translation[0]) * blend,
        j: a.translation[1] + (b.translation[1] - a.translation[1]) * blend,
        k: a.translation[2] + (b.translation[2] - a.translation[2]) * blend,
    };
    let scale = a.scale + (b.scale - a.scale) * blend;
    (rotation, translation, scale)
}

pub fn quat(values: [f32; 4]) -> RealQuaternion {
    RealQuaternion {
        i: values[0],
        j: values[1],
        k: values[2],
        w: values[3],
    }
}

#[cfg(test)]
mod non_finite_rotation_tests {
    use crate::animations::animation_pose::PreviewNodeTransform;
    use blam_tags::NodeTransform;
    use blam_tags::math::RealQuaternion;

    /// A NaN rotation from the decoder draws as identity rather than
    /// poisoning the node's matrix; a finite one passes through normalized.
    #[test]
    fn a_nan_rotation_enters_the_preview_as_identity() {
        let mut transform = NodeTransform::IDENTITY;
        transform.rotation = RealQuaternion { i: f32::NAN, j: 0.0, k: 0.0, w: f32::NAN };
        let preview = PreviewNodeTransform::from_node_transform(&transform);
        assert_eq!(preview.rotation, RealQuaternion::IDENTITY.to_array());

        transform.rotation = RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: 2.0 };
        let preview = PreviewNodeTransform::from_node_transform(&transform);
        assert_eq!(preview.rotation, [0.0, 0.0, 0.0, 1.0], "a finite rotation is only normalized");
    }
}

#[cfg(test)]
mod root_movement_tests {
    use super::{RootMovement, RootMovementFrame};
    use blam_tags::math::RealQuaternion;
    use blam_tags::{MovementData, MovementFrame, MovementKind};

    fn steady(frames: usize, dx: f32) -> RootMovement {
        RootMovement { frames: vec![RootMovementFrame { dx, dy: 0.0, dyaw: 0.0 }; frames] }
    }

    /// 0.075 world units a frame at 30 frames a second is 2.25 world units
    /// a second, whatever the step's length; a fractional step counts its
    /// share of each frame.
    #[test]
    fn a_steady_track_reads_its_speed_over_any_step() {
        let track = steady(20, 0.075);
        for (from, to) in [(0.0, 1.0), (2.0, 5.0), (3.25, 3.75), (0.5, 19.5)] {
            let speed = track.horizontal_speed(from, to, 20.0, 0.0, 30.0).unwrap();
            assert!((speed - 2.25).abs() < 1e-4, "{from}..{to}: {speed}");
        }
    }

    /// The travel sums the frames crossed: two slow frames and one fast.
    #[test]
    fn the_travel_sums_the_frames_crossed() {
        let track = RootMovement {
            frames: vec![
                RootMovementFrame { dx: 0.02, dy: 0.0, dyaw: 0.0 },
                RootMovementFrame { dx: 0.02, dy: 0.0, dyaw: 0.0 },
                RootMovementFrame { dx: 0.11, dy: 0.0, dyaw: 0.0 },
            ],
        };
        let ([x, y], ran) = track.horizontal_travel(0.0, 3.0, 3.0, 3.0).unwrap();
        assert!((x - 0.15).abs() < 1e-6 && y.abs() < 1e-6 && (ran - 3.0).abs() < 1e-6);
        let speed = track.horizontal_speed(0.0, 3.0, 3.0, 3.0, 30.0).unwrap();
        assert!((speed - 1.5).abs() < 1e-4, "{speed}");
    }

    /// A sideways track reads the same speed as a forward one: the length
    /// of (dx, dy).
    #[test]
    fn sideways_travel_counts_its_length() {
        let track = RootMovement { frames: vec![RootMovementFrame { dx: 0.03, dy: 0.04, dyaw: 0.0 }; 10] };
        let speed = track.horizontal_speed(0.0, 2.0, 10.0, 0.0, 30.0).unwrap();
        assert!((speed - 1.5).abs() < 1e-4, "{speed}");
    }

    /// A step that wraps a looping clip continues from the loop frame: the
    /// frames after it are the ones crossed, not those before.
    #[test]
    fn a_wrapping_step_continues_from_the_loop_frame() {
        let mut frames = vec![RootMovementFrame { dx: 1.0, dy: 0.0, dyaw: 0.0 }; 2];
        frames.extend(vec![RootMovementFrame { dx: 0.05, dy: 0.0, dyaw: 0.0 }; 8]);
        let track = RootMovement { frames };
        // 9 → 12 unwrapped, loop frame 2: frames 9, then 2 and 3.
        let ([x, _], ran) = track.horizontal_travel(9.0, 12.0, 10.0, 2.0).unwrap();
        assert!((x - 0.15).abs() < 1e-5 && (ran - 3.0).abs() < 1e-5, "{x} {ran}");
    }

    /// A clip that does not loop stops at its end: the time past it runs
    /// over no frame and is not counted.
    #[test]
    fn a_clip_that_does_not_loop_stops_at_its_end() {
        let track = steady(10, 0.075);
        let ([x, _], ran) = track.horizontal_travel(8.0, 13.0, 10.0, 10.0).unwrap();
        assert!((x - 0.15).abs() < 1e-5 && (ran - 2.0).abs() < 1e-5);
        assert!((track.horizontal_speed(8.0, 13.0, 10.0, 10.0, 30.0).unwrap() - 2.25).abs() < 1e-4);
        assert_eq!(track.horizontal_travel(10.0, 12.0, 10.0, 10.0), None, "past the end it ran over no frame");
    }

    /// No movement, a paused step and a backward one give no speed.
    #[test]
    fn no_track_or_no_forward_step_gives_none() {
        assert_eq!(RootMovement::default().horizontal_speed(0.0, 3.0, 10.0, 0.0, 30.0), None);
        let track = steady(10, 0.075);
        assert_eq!(track.horizontal_speed(4.0, 4.0, 10.0, 0.0, 30.0), None);
        assert_eq!(track.horizontal_speed(5.0, 4.0, 10.0, 0.0, 30.0), None);
        assert_eq!(track.horizontal_speed(f32::NAN, 4.0, 10.0, 0.0, 30.0), None);
    }

    /// A turning track: half a turn over a step that moves 1 forward each
    /// frame comes back on itself, shorter than the frames' sum.
    #[test]
    fn a_turning_track_sums_its_travel_as_vectors() {
        let track = RootMovement { frames: vec![RootMovementFrame { dx: 1.0, dy: 0.0, dyaw: std::f32::consts::PI }; 4] };
        let ([x, y], _) = track.horizontal_travel(0.0, 2.0, 4.0, 0.0).unwrap();
        assert!(x.abs() < 1e-5 && y.abs() < 1e-5, "{x} {y}");
    }

    /// The codec's movement converts: a delta kind keeps dx, dy and the
    /// yaw of its rotation; an absolute track becomes the differences of
    /// its positions, its last frame still.
    #[test]
    fn movement_data_converts_by_its_kind() {
        let yaw = 0.25f32;
        let delta = MovementData {
            kind: MovementKind::DxDyDyaw,
            frames: vec![MovementFrame { dx: 0.1, dy: -0.2, dz: 0.0, rotation: RealQuaternion { i: 0.0, j: 0.0, k: (yaw / 2.0).sin(), w: (yaw / 2.0).cos() } }],
        };
        let converted = RootMovement::from_movement(&delta);
        assert_eq!(converted.frames.len(), 1);
        let frame = converted.frames[0];
        assert!((frame.dx - 0.1).abs() < 1e-6 && (frame.dy + 0.2).abs() < 1e-6 && (frame.dyaw - yaw).abs() < 1e-5, "{frame:?}");

        let at = |x: f32, y: f32| MovementFrame { dx: x, dy: y, ..Default::default() };
        let absolute = MovementData { kind: MovementKind::XyzAbsolute, frames: vec![at(1.0, 1.0), at(1.5, 1.0), at(1.5, 2.0)] };
        let converted = RootMovement::from_movement(&absolute);
        assert_eq!(
            converted.frames,
            vec![
                RootMovementFrame { dx: 0.5, dy: 0.0, dyaw: 0.0 },
                RootMovementFrame { dx: 0.0, dy: 1.0, dyaw: 0.0 },
                RootMovementFrame::default(),
            ]
        );
        assert!(RootMovement::from_movement(&MovementData::default()).is_empty());
    }
}
