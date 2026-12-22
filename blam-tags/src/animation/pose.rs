//! Skeleton + Pose composition.
//!
//! [`Skeleton::from_tag`] walks the jmad's `definitions/skeleton
//! nodes` (or `resources/skeleton nodes` for older inline-layout
//! tags) into a flat list of [`SkeletonNode`]s. [`super::AnimationClip`]
//! exposes a [`pose`](super::AnimationClip::pose) method that takes a
//! `Skeleton` and resolves every (frame, bone) pair through the
//! per-component flag bitarrays — bones flagged static read from
//! `static_tracks`, bones flagged animated read the right frame from
//! `animated_tracks`, unflagged bones fall back to the `defaults` the
//! caller passes (the render model's rest pose), or identity without them.
//!
//! The output [`Pose`] is the unit the JMA writer
//! ([`super::jma`]) consumes.

use crate::tag_files::single_tag_file::TagFile;
use crate::math::matrix_math::Matrix4;
use crate::math::{RealOrientation, RealPoint3d, RealQuaternion};

use super::graph::read_skeleton;
use super::{AnimationClip, BitArray, NodeFlags, ObjectSpaceParentNode, ObjectSpaceRule, OrientationComponents};

//================================================================================
// Skeleton + Pose
//================================================================================

/// One node in the jmad's `definitions/skeleton nodes` block.
#[derive(Debug, Clone)]
pub struct SkeletonNode {
    pub name: String,
    /// Index into `Skeleton::nodes` of the first child, or `-1`.
    pub first_child: i16,
    /// Index of the next sibling under the same parent, or `-1`.
    pub next_sibling: i16,
    /// Index of the parent node, or `-1` for root.
    pub parent: i16,
}

/// jmad skeleton — the bone hierarchy that animations target.
#[derive(Debug, Clone)]
pub struct Skeleton {
    pub nodes: Vec<SkeletonNode>,
}

impl Skeleton {
    /// `definitions/skeleton nodes` (or `resources/skeleton nodes` for older
    /// inline-layout tags; Halo CE's `nodes`) as a flat list. Empty if the
    /// block is missing.
    pub fn from_tag(tag: &TagFile) -> Self {
        read_skeleton(tag.root())
    }

    /// Node `i`'s parent, when it names a node of this skeleton.
    ///
    /// The indices are the tag's block indices, stored unvalidated, so one
    /// past the block (corrupt or hand-edited) is treated like `-1`, a root,
    /// rather than indexed.
    pub fn parent_of(&self, i: usize) -> Option<usize> {
        self.node_index(self.nodes.get(i)?.parent)
    }

    /// Node `i`'s first child, on the same terms as [`Self::parent_of`].
    pub fn first_child_of(&self, i: usize) -> Option<usize> {
        self.node_index(self.nodes.get(i)?.first_child)
    }

    fn node_index(&self, index: i16) -> Option<usize> {
        usize::try_from(index).ok().filter(|&index| index < self.nodes.len())
    }

    /// Number of skeleton nodes (bones).
    pub fn len(&self) -> usize { self.nodes.len() }

    /// `true` when the tag has no skeleton nodes (e.g. inheriting jmads).
    pub fn is_empty(&self) -> bool { self.nodes.is_empty() }

    /// Convert per-node OBJECT/model-space transforms into parent-LOCAL
    /// transforms (`local = parent_object⁻¹ · node_object`). Reach and
    /// Halo 4 store the rest pose (`additional node data`) in object space;
    /// the JMA family — and [`AnimationClip::pose`] — want parent-local, so
    /// the caller converts before using them as defaults (Foundry's
    /// `world_to_local`). `object[i]` must align with `self.nodes[i]`;
    /// nodes assume parent-before-child order (true for skeleton blocks).
    pub fn object_to_local(&self, object: &[RealOrientation]) -> Vec<RealOrientation> {
        let world: Vec<Matrix4> = object.iter()
            .map(|t| Matrix4::from_loc_rot_scale(t.translation, t.rotation, t.scale))
            .collect();
        self.nodes.iter().enumerate().map(|(i, _)| {
            // A node past the end of `object` has no object-space transform
            // to convert; it reads as the identity.
            let own = world.get(i).copied().unwrap_or(Matrix4::IDENTITY);
            let local = match self.parent_of(i).and_then(|parent| world.get(parent)) {
                Some(parent_world) => parent_world.inverse() * own,
                None => own,
            };
            let (translation, rotation, scale) = local.decompose();
            RealOrientation { translation, rotation, scale }
        }).collect()
    }
}

/// Per-frame, per-bone transform table: `frames[frame_index][bone_index]`,
/// each relative to the bone's parent. One [`RealOrientation`] is the unit JMA
/// writes per `(frame, node)` cell.
#[derive(Debug, Clone)]
pub struct Pose {
    pub frames: Vec<Vec<RealOrientation>>,
}

impl Pose {
    /// Apply object-space parent-node corrections to this pose's frames
    /// and the leading `reference` frame — Foundry's
    /// `_apply_object_space_base_corrections`, used for Reach/H4 3D pose
    /// overlays and for H2/H3/ODST replacements, so a `JMOX` / `JMRX`
    /// reimports to the same entries. No-op when `targets` is empty.
    ///
    /// Each target pins a node's object-space orientation to a fixed
    /// `(translation, rotation, scale)`; the node **and all its
    /// descendants** are rigidly rotated so the node lands on that
    /// orientation, without distorting the subtree. The delta is computed
    /// once per target from a running copy of `base` (deltas compound
    /// across targets, processed shallow-to-deep) and applied uniformly to
    /// the leading reference and every body frame.
    ///
    /// `base` is the composition base (idle/rest first frame);
    /// `skeleton` supplies the parent hierarchy for the forward-kinematic
    /// matrices.
    pub fn apply_object_space_corrections(
        &mut self,
        reference: &mut [RealOrientation],
        skeleton: &Skeleton,
        base: &[RealOrientation],
        targets: &[ObjectSpaceParentNode],
    ) {
        if targets.is_empty() {
            return;
        }
        let n = skeleton.len();

        // (target_index, desired object-space matrix), shallow-to-deep.
        let mut corrections: Vec<(usize, Matrix4)> = Vec::new();
        for t in targets {
            if t.node_index < 0 || (t.node_index as usize) >= n {
                continue;
            }
            let target_index = object_space_target_index(t, skeleton);
            let matrix = Matrix4::from_loc_rot_scale(t.translation, t.rotation, t.scale);
            corrections.push((target_index, matrix));
        }
        corrections.sort_by_key(|(ti, _)| node_depth(*ti, skeleton));

        // Running base copy used to derive each target's delta (Foundry's
        // `reference_frame`) — separate object from the exported leading
        // frame, but corrected in lock-step so compounding matches.
        let mut correction_ref: Vec<RealOrientation> = base.to_vec();
        if correction_ref.len() < n {
            correction_ref.resize(n, RealOrientation::IDENTITY);
        }

        for (target_index, target_matrix) in corrections {
            let os = frame_object_space_matrices(&correction_ref, skeleton);
            let Some(target_os) = os.get(target_index) else { continue };
            let delta = target_matrix * target_os.inverse();
            let descendants = descendant_indices(target_index, skeleton);

            apply_delta_to_frame(&mut correction_ref, skeleton, &descendants, delta);
            apply_delta_to_frame(reference, skeleton, &descendants, delta);
            for frame in &mut self.frames {
                apply_delta_to_frame(frame, skeleton, &descendants, delta);
            }
        }
    }
}

/// `node`'s object-space orientation in `frame`: its local orientation
/// composed up through every parent (`parent × child`, the game's
/// `orientations_multiply`).
fn object_orientation(frame: &[RealOrientation], skeleton: &Skeleton, node: usize) -> RealOrientation {
    let at = |i: usize| frame.get(i).copied().unwrap_or(RealOrientation::IDENTITY);
    let mut object = at(node);
    let mut parent = skeleton.nodes.get(node).map_or(-1, |n| n.parent);
    let mut guard = 0;
    while let Ok(index) = usize::try_from(parent) {
        if index >= skeleton.len() || guard > skeleton.len() {
            break;
        }
        object = at(index).multiply(object);
        parent = skeleton.nodes.get(index).map_or(-1, |n| n.parent);
        guard += 1;
    }
    object
}

/// The game's `orientation_inverse`, whose inverse of a zero scale is 10000
/// where [`RealOrientation::inverse`] answers 0.
fn orientation_inverse(a: RealOrientation) -> RealOrientation {
    let rotation = a.rotation.conjugate();
    let scale = if a.scale == 0.0 { 10000.0 } else { 1.0 / a.scale };
    let t = rotation.rotate(a.translation.as_vector()) * scale;
    RealOrientation { rotation, translation: RealPoint3d { x: -t.i, y: -t.j, z: -t.k }, scale }
}

/// The node whose object-space orientation an object-space parent entry
/// stores, which the export pins to it.
///
/// The two tool generations name different nodes. H2, H3 and ODST
/// ([`ObjectSpaceRule::Children`]) store the **parent** itself: their
/// importers record an animated node's parent and that parent's
/// orientation from the file's leading frame. Reach and Halo 4
/// ([`ObjectSpaceRule::Node`]) store the **child** and the orientation of
/// its parent, which is Foundry's `_object_space_parent_target_index`: the
/// node's parent, or the node itself when it is a root. `node_index` must
/// be in range.
fn object_space_target_index(entry: &ObjectSpaceParentNode, skeleton: &Skeleton) -> usize {
    let node_index = entry.node_index as usize;
    match entry.rule {
        ObjectSpaceRule::Children(_) => node_index,
        ObjectSpaceRule::Node { .. } => skeleton.parent_of(node_index).unwrap_or(node_index),
    }
}

/// Depth of `idx` in the hierarchy (root = 1), used to order corrections
/// and descendants shallow-to-deep.
fn node_depth(mut idx: usize, skeleton: &Skeleton) -> usize {
    let n = skeleton.len();
    let mut depth = 0;
    let mut guard = 0;
    while idx < n {
        depth += 1;
        let parent = skeleton.nodes.get(idx).map_or(-1, |n| n.parent);
        if parent < 0 || (parent as usize) >= n || parent as usize == idx {
            break;
        }
        idx = parent as usize;
        guard += 1;
        if guard > n {
            break; // cycle guard
        }
    }
    depth
}

/// All nodes whose parent-chain reaches `target` (including `target`
/// itself), shallow-to-deep. Mirrors Foundry's
/// `_object_space_descendant_indices`.
fn descendant_indices(target: usize, skeleton: &Skeleton) -> Vec<usize> {
    let n = skeleton.len();
    let mut out = Vec::new();
    for node in 0..n {
        let mut cur = node;
        let mut guard = 0;
        loop {
            if cur == target {
                out.push(node);
                break;
            }
            let parent = skeleton.nodes.get(cur).map_or(-1, |n| n.parent);
            if parent < 0 || (parent as usize) >= n || parent as usize == cur {
                break;
            }
            cur = parent as usize;
            guard += 1;
            if guard > n {
                break;
            }
        }
    }
    out.sort_by_key(|node| node_depth(*node, skeleton));
    out
}

/// Forward-kinematic object-space matrix per bone for one frame:
/// `os[node] = os[parent] * local(node)`.
fn frame_object_space_matrices(frame: &[RealOrientation], skeleton: &Skeleton) -> Vec<Matrix4> {
    let n = skeleton.len();
    let mut os: Vec<Option<Matrix4>> = vec![None; n];
    for i in 0..n {
        resolve_os(i, frame, skeleton, &mut os);
    }
    os.into_iter().map(|o| o.unwrap_or(Matrix4::IDENTITY)).collect()
}

/// The object-space transform of node `i`, memoised into `os`.
///
/// Iterative on purpose, and bounded by the node count: a skeleton read out of a
/// file can name a parent cycle (`a -> b -> a`), and the recursion this replaces
/// memoised only on the way back down, so a two-node cycle recursed until the
/// stack gave out. A stack overflow aborts the process — it is not the kind of
/// failure a `catch_unwind` around a decode can catch. `jma::object_space_frame`
/// resolves the same tree this way, for the same reason.
///
/// A node inside a cycle resolves from its own local transform, the answer a node
/// with an out-of-range parent already gets: no root reaches a cycle, so there is
/// nothing above it to compose.
fn resolve_os(
    i: usize,
    frame: &[RealOrientation],
    skeleton: &Skeleton,
    os: &mut [Option<Matrix4>],
) -> Matrix4 {
    let n = skeleton.len();
    if let Some(m) = os.get(i).copied().flatten() {
        return m;
    }
    if i >= n {
        return Matrix4::IDENTITY;
    }

    // Up to the nearest resolved ancestor, a root, or the bound.
    let mut chain: Vec<usize> = vec![i];
    while chain.len() <= n {
        let node = match chain.last() {
            Some(&node) => node,
            None => break,
        };
        let parent = skeleton.nodes.get(node).map_or(-1, |x| x.parent);
        if parent < 0 || parent as usize >= n || parent as usize == node {
            break;
        }
        if os.get(parent as usize).is_some_and(Option::is_some) {
            break;
        }
        chain.push(parent as usize);
    }

    // Then back down, composing. A parent the chain stopped on without resolving
    // (only possible on a cycle) contributes nothing above it.
    let top = match chain.last() {
        Some(&top) => top,
        None => return Matrix4::IDENTITY,
    };
    let above = match skeleton.nodes.get(top).map_or(-1, |x| x.parent) {
        p if p >= 0 && (p as usize) < n => os.get(p as usize).copied().flatten().unwrap_or(Matrix4::IDENTITY),
        _ => Matrix4::IDENTITY,
    };
    let mut object_space = above;
    for &node in chain.iter().rev() {
        if os.get(node).is_some_and(Option::is_some) {
            continue;
        }
        let t = frame.get(node).copied().unwrap_or(RealOrientation::IDENTITY);
        let local = Matrix4::from_loc_rot_scale(t.translation, t.rotation, t.scale);
        object_space = object_space * local;
        if let Some(slot) = os.get_mut(node) {
            *slot = Some(object_space);
        }
    }
    os.get(i).copied().flatten().unwrap_or(Matrix4::IDENTITY)
}

/// Apply `delta` (an object-space transform) to `node_indices` and write
/// back the resulting local transforms. The whole listed subtree moves
/// rigidly (delta cancels in the local recompute for descendants whose
/// parent is also listed), so only the subtree root's local actually
/// changes. Mirrors Foundry's `_apply_object_space_delta_to_frame`.
fn apply_delta_to_frame(
    frame: &mut [RealOrientation],
    skeleton: &Skeleton,
    node_indices: &[usize],
    delta: Matrix4,
) {
    let mut os = frame_object_space_matrices(frame, skeleton);
    for &node in node_indices {
        if let Some(matrix) = os.get_mut(node) {
            *matrix = delta * *matrix;
        }
    }
    for &node in node_indices {
        // A node past the end of the frame or the skeleton has nothing to
        // write back to or compose from.
        let Some(&own) = os.get(node) else { continue };
        if node >= frame.len() {
            continue;
        }
        let parent = skeleton.nodes.get(node).map_or(-1, |n| n.parent);
        let local = match usize::try_from(parent).ok().and_then(|parent| os.get(parent)) {
            Some(parent_os) => parent_os.inverse() * own,
            None => own,
        };
        let (translation, rotation, scale) = local.decompose();
        if let Some(slot) = frame.get_mut(node) {
            *slot = RealOrientation { translation, rotation, scale };
        }
    }
}

/// What a replacement's `object-space parent nodes` add to one node: a turn
/// before the clip's and one after it, and what is added to its translation and
/// multiplied into its scale. `None` leaves the component alone.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReplacementCorrection {
    turn: Option<(RealQuaternion, RealQuaternion)>,
    offset: Option<RealPoint3d>,
    scale: Option<f32>,
}

impl ReplacementCorrection {
    /// Correct `t`, a replacement's own value, in the components it animates.
    pub fn apply(&self, t: &mut RealOrientation, animated: OrientationComponents) {
        if let (true, Some((before, after))) = (animated.rotation, self.turn) {
            t.rotation = before * t.rotation * after;
        }
        if let (true, Some(offset)) = (animated.translation, self.offset) {
            t.translation = t.translation + offset.as_vector();
        }
        if let (true, Some(scale)) = (animated.scale, self.scale) {
            t.scale *= scale;
        }
    }
}

/// The correction of every node of `skeleton`
/// ([`AnimationClip::retargeted_replacement_pose`]); an entry later in the
/// block wins over an earlier one for the same node. For a caller that lays
/// one frame over a pose that moves, where `base` differs each time.
pub fn replacement_corrections(
    skeleton: &Skeleton,
    base: &[RealOrientation],
    start: &[RealOrientation],
    object_space: &[ObjectSpaceParentNode],
) -> Vec<Option<ReplacementCorrection>> {
    let n = skeleton.len();
    let mut out: Vec<Option<ReplacementCorrection>> = vec![None; n];
    for entry in object_space {
        let Some(node) = usize::try_from(entry.node_index).ok().filter(|&node| node < n) else { continue };
        match entry.rule {
            ObjectSpaceRule::Children(components) => {
                let stored = RealOrientation {
                    rotation: entry.rotation,
                    translation: entry.translation,
                    scale: entry.scale,
                };
                let correction = orientation_inverse(object_orientation(base, skeleton, node)).multiply(stored);
                let correction = ReplacementCorrection {
                    turn: components.rotation.then_some((correction.rotation, RealQuaternion::IDENTITY)),
                    offset: components.translation.then_some(correction.translation),
                    scale: components.scale.then_some(correction.scale),
                };
                let mut child = skeleton.first_child_of(node);
                let mut guard = 0;
                while let Some(index) = child {
                    if guard > n {
                        break;
                    }
                    if let Some(slot) = out.get_mut(index) {
                        *slot = Some(correction);
                    }
                    child = skeleton.nodes.get(index).and_then(|n| skeleton.node_index(n.next_sibling));
                    guard += 1;
                }
            }
            ObjectSpaceRule::Node { components, motion_root } => {
                let below = base.get(node).copied().unwrap_or(RealOrientation::IDENTITY);
                let began = start.get(node).copied().unwrap_or(RealOrientation::IDENTITY);
                let since = began.rotation.conjugate() * below.rotation;
                let correction = if motion_root {
                    let parent = skeleton
                        .parent_of(node)
                        .map_or(RealQuaternion::IDENTITY, |parent| object_orientation(base, skeleton, parent).rotation);
                    ReplacementCorrection {
                        turn: components.rotation.then_some((parent.conjugate() * entry.rotation, since)),
                        offset: None,
                        scale: None,
                    }
                } else {
                    ReplacementCorrection {
                        turn: components.rotation.then_some((RealQuaternion::IDENTITY, since)),
                        offset: components.translation.then_some(RealPoint3d {
                            x: below.translation.x - began.translation.x,
                            y: below.translation.y - began.translation.y,
                            z: below.translation.z - began.translation.z,
                        }),
                        scale: components.scale.then_some(below.scale * orientation_inverse(began).scale),
                    }
                };
                if let Some(slot) = out.get_mut(node) {
                    *slot = Some(correction);
                }
            }
        }
    }
    out
}

/// One node of one overlay frame: the components the overlay animates.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OverlayDelta {
    pub rotation: Option<RealQuaternion>,
    pub translation: Option<RealPoint3d>,
    pub scale: Option<f32>,
}

impl AnimationClip {
    /// Compose `static_tracks` + `animated_tracks` against the skeleton
    /// using the per-component `node_flags` bitarrays. Result has one
    /// `RealOrientation` per (frame, skeleton bone).
    ///
    /// `defaults` supplies the per-bone rest pose used when a bone is
    /// flagged neither static nor animated. Pass `None` for identity
    /// (legacy behavior — wrong for FP weapons and other tags whose
    /// unflagged bones rely on the render_model's `default
    /// translation` / `default rotation`); pass `Some(&[..])` with one
    /// entry per skeleton bone for the canonical render_model defaults
    /// (matches TagTool's `AnimationDefaultNodeHelper` behavior).
    pub fn pose(&self, skeleton: &Skeleton, defaults: Option<&[RealOrientation]>) -> Pose {
        let resolutions = self.bone_resolutions(skeleton);
        self.compose(|f| self.posed_frame(&resolutions, defaults, f))
    }

    /// The clip's frames (at least one), each built by `row`: the frames x
    /// bones loop every whole-clip pose shares.
    fn compose(&self, row: impl FnMut(usize) -> Vec<RealOrientation>) -> Pose {
        let frames_n = self.frame_count.max(1) as usize;
        Pose { frames: (0..frames_n).map(row).collect() }
    }

    /// One frame of [`Self::pose`], without building the others: frame `f`
    /// (clamped to the last) of every skeleton bone.
    pub fn pose_frame(&self, skeleton: &Skeleton, defaults: Option<&[RealOrientation]>, f: usize) -> Vec<RealOrientation> {
        let last = self.frame_count.max(1) as usize - 1;
        self.posed_frame(&self.bone_resolutions(skeleton), defaults, f.min(last))
    }

    /// Every bone's source: which codec stream owns each component, and
    /// what the codec_node_index is.
    fn bone_resolutions(&self, skeleton: &Skeleton) -> Vec<BoneResolution> {
        (0..skeleton.len())
            .map(|b| BoneResolution::for_bone(b, self.node_flags.as_ref()))
            .collect()
    }

    /// Frame `f` of every bone, each component from its track or else the
    /// bone's default.
    fn posed_frame(
        &self,
        resolutions: &[BoneResolution],
        defaults: Option<&[RealOrientation]>,
        f: usize,
    ) -> Vec<RealOrientation> {
        resolutions
            .iter()
            .enumerate()
            .map(|(b, res)| {
                let default = defaults
                    .and_then(|d| d.get(b))
                    .copied()
                    .unwrap_or(RealOrientation::IDENTITY);
                let rotation = pick_rotation(self, res, f).unwrap_or(default.rotation);
                let translation = pick_translation(self, res, f).unwrap_or(default.translation);
                let scale = pick_scale(self, res, f).unwrap_or(default.scale);
                RealOrientation { rotation, translation, scale }
            })
            .collect()
    }

    /// Compose an **overlay** (delta) animation onto a base/rest pose,
    /// matching Foundry's `compose_overlay_animation`
    /// (`managed_blam/animation_resource.py`). Returns
    /// `(reference, body)`:
    ///
    /// - `reference` — the per-bone composition base. For each
    ///   component, the **static-track** value when the bone is
    ///   static-flagged for that component, otherwise the supplied
    ///   `base` (rest pose). This is also the leading frame the JMA
    ///   writer prepends.
    /// - `body` — `frame_count` composed frames. An **animated**-flagged
    ///   component applies its per-frame delta on top of the reference
    ///   (translation additive, rotation `reference * delta`, scale
    ///   **multiplicative**); every other component holds the reference
    ///   value unchanged.
    ///
    /// This differs from a plain [`pose`](Self::pose): overlays store
    /// *deltas from rest* for animated nodes (frame 0 = identity), so we
    /// must reconstruct the full local pose. Crucially the scale identity
    /// is `1.0` (multiplicative), not `0.0` — adding it like a
    /// translation delta double-scales every bone. Static deltas are kept
    /// as the reference, not added onto `base`.
    ///
    /// The caller writes `body` verbatim and uses `reference` as the
    /// leading frame, yielding `frame_count + 1` on-disk frames — the
    /// same layout Foundry produces when importing the tag directly.
    pub fn overlay_pose(
        &self,
        skeleton: &Skeleton,
        base: &[RealOrientation],
    ) -> (Vec<RealOrientation>, Pose) {
        let resolutions = self.bone_resolutions(skeleton);

        // Per-bone reference: static value where static-flagged, else the
        // rest pose. Animated/identity components fall back to `base`.
        let reference: Vec<RealOrientation> = resolutions
            .iter()
            .enumerate()
            .map(|(b, res)| {
                let base_b = base.get(b).copied().unwrap_or(RealOrientation::IDENTITY);
                RealOrientation {
                    rotation: match res.rotation {
                        TrackSource::Static(_) => pick_rotation(self, res, 0).unwrap_or(base_b.rotation),
                        _ => base_b.rotation,
                    },
                    translation: match res.translation {
                        TrackSource::Static(_) => pick_translation(self, res, 0).unwrap_or(base_b.translation),
                        _ => base_b.translation,
                    },
                    scale: match res.scale {
                        TrackSource::Static(_) => pick_scale(self, res, 0).unwrap_or(base_b.scale),
                        _ => base_b.scale,
                    },
                }
            })
            .collect();

        let pose = self.compose(|f| {
            let mut row = Vec::with_capacity(resolutions.len());
            for (b, res) in resolutions.iter().enumerate() {
                let r = reference.get(b).copied().unwrap_or(RealOrientation::IDENTITY);
                let rotation = match res.rotation {
                    TrackSource::Animated(_) => {
                        r.rotation * pick_rotation(self, res, f).unwrap_or(RealQuaternion::IDENTITY)
                    }
                    _ => r.rotation,
                };
                let translation = match res.translation {
                    TrackSource::Animated(_) => {
                        let d = pick_translation(self, res, f).unwrap_or_default();
                        r.translation + d.as_vector()
                    }
                    _ => r.translation,
                };
                let scale = match res.scale {
                    TrackSource::Animated(_) => r.scale * pick_scale(self, res, f).unwrap_or(1.0),
                    _ => r.scale,
                };
                row.push(RealOrientation { rotation, translation, scale });
            }
            row
        });

        (reference, pose)
    }

    /// An overlay's own values, frame by frame and node by node, for the
    /// components it animates: what Reach's blend screens blend between
    /// before laying the result over the base (`internal_compute_node_orientations_new`
    /// decodes an overlay's animated tracks only). `None` leaves the base's.
    pub fn overlay_deltas(&self, skeleton: &Skeleton) -> Vec<Vec<OverlayDelta>> {
        let frames_n = self.frame_count.max(1) as usize;
        let resolutions = self.bone_resolutions(skeleton);
        (0..frames_n)
            .map(|f| {
                resolutions
                    .iter()
                    .map(|res| OverlayDelta {
                        rotation: matches!(res.rotation, TrackSource::Animated(_))
                            .then(|| pick_rotation(self, res, f).unwrap_or(RealQuaternion::IDENTITY)),
                        translation: matches!(res.translation, TrackSource::Animated(_))
                            .then(|| pick_translation(self, res, f).unwrap_or_default()),
                        scale: matches!(res.scale, TrackSource::Animated(_))
                            .then(|| pick_scale(self, res, f).unwrap_or(1.0)),
                    })
                    .collect()
            })
            .collect()
    }

    /// Compose an **overlay** the way the game plays one at full weight
    /// (Halo 3's `k_overlay_blend`): every component starts at `base`, and
    /// only **animated** components change, rotation to `base × delta`,
    /// translation to `base + delta` and scale to `base × delta`. Static
    /// tracks are never read; the game decodes them for base animations
    /// only (`internal_compute_node_orientations_new`). Unlike
    /// [`overlay_pose`](Self::overlay_pose), which keeps an overlay's static
    /// values as its reference the way an exported JMO does, this is the
    /// pose the game shows.
    pub fn runtime_overlay_pose(&self, skeleton: &Skeleton, base: &[RealOrientation]) -> Pose {
        let resolutions = self.bone_resolutions(skeleton);
        self.compose(|f| self.runtime_overlay_row(&resolutions, base, f))
    }

    /// One frame of [`runtime_overlay_pose`](Self::runtime_overlay_pose),
    /// without composing the rest of the clip. For a caller whose base
    /// changes from frame to frame (an overlay played over another clip),
    /// building the whole pose per frame to keep one row costs the clip's
    /// length squared.
    pub fn runtime_overlay_frame(&self, skeleton: &Skeleton, base: &[RealOrientation], frame: usize) -> Vec<RealOrientation> {
        self.runtime_overlay_row(&self.bone_resolutions(skeleton), base, frame)
    }

    fn runtime_overlay_row(&self, resolutions: &[BoneResolution], base: &[RealOrientation], f: usize) -> Vec<RealOrientation> {
        let mut row = Vec::with_capacity(resolutions.len());
        for (b, res) in resolutions.iter().enumerate() {
            let mut transform = base.get(b).copied().unwrap_or(RealOrientation::IDENTITY);
            if let TrackSource::Animated(_) = res.rotation {
                transform.rotation =
                    transform.rotation * pick_rotation(self, res, f).unwrap_or(RealQuaternion::IDENTITY);
            }
            if let TrackSource::Animated(_) = res.translation {
                let d = pick_translation(self, res, f).unwrap_or_default();
                transform.translation = transform.translation + d.as_vector();
            }
            if let TrackSource::Animated(_) = res.scale {
                transform.scale *= pick_scale(self, res, f).unwrap_or(1.0);
            }
            row.push(transform);
        }
        row
    }

    /// Compose a **replacement** the way the games play one at full weight:
    /// [`replacement_pose`](Self::replacement_pose) over `base` (the pose
    /// below), corrected by the animation's `object-space parent nodes`.
    /// `start` is the pose the whole stack began with, before any channel was
    /// laid over it. Only components the animation itself animates change.
    ///
    /// What an entry does is its [`ObjectSpaceRule`]:
    ///
    /// - [`Children`](ObjectSpaceRule::Children) (Halo 3's and ODST's
    ///   `build_object_space_correction_data`): the entry names a node N and
    ///   the object-space orientation it was authored at. The correction
    ///   `inverse(N in object space, from base) × stored` is applied to N's
    ///   **direct children**: rotation `correction × child`, translation
    ///   `child + correction` (added, not rotated) and scale
    ///   `correction × child`. N itself, its other descendants and unflagged
    ///   components keep the replacement's values.
    /// - [`Node`](ObjectSpaceRule::Node) (Halo 4 and Halo 2 Anniversary,
    ///   0x14069AF00 and 0x140695720): the entry names the animated node
    ///   itself, and nothing else moves. Without `motion_root` what the layers
    ///   below have added since `start` is kept: rotation
    ///   `clip × conj(start) × base`, translation `clip + (base - start)`,
    ///   scale `clip × base / start`. With it the turn is fixed in object
    ///   space, `conj(P) × stored × clip × conj(start) × base` with `P` the
    ///   turn of the node's parent in `base`, and the translation and the
    ///   scale stay the clip's.
    pub fn retargeted_replacement_pose(
        &self,
        skeleton: &Skeleton,
        base: &[RealOrientation],
        start: &[RealOrientation],
        object_space: &[ObjectSpaceParentNode],
    ) -> Pose {
        let mut pose = self.replacement_pose(skeleton, base);
        for (b, correction) in replacement_corrections(skeleton, base, start, object_space).into_iter().enumerate() {
            let Some(correction) = correction else { continue };
            let res = BoneResolution::for_bone(b, self.node_flags.as_ref());
            let animated = OrientationComponents {
                rotation: matches!(res.rotation, TrackSource::Animated(_)),
                translation: matches!(res.translation, TrackSource::Animated(_)),
                scale: matches!(res.scale, TrackSource::Animated(_)),
            };
            for frame in &mut pose.frames {
                if let Some(t) = frame.get_mut(b) {
                    correction.apply(t, animated);
                }
            }
        }
        pose
    }

    /// Compose a **replacement** animation against a base/rest pose,
    /// matching Foundry's `compose_replacement_animation` and TagTool's
    /// `Animation.Replace()`. Returns `frame_count` body frames (the JMA
    /// writer prepends the rest pose as the leading frame).
    ///
    /// Only **animated**-flagged components take the codec value (a full
    /// pose, not a delta); every other component — including
    /// *static*-flagged ones — takes the `base` (rest) value. Both
    /// reference implementations drop static-track data here (they
    /// condition on the animated flag alone), so this deliberately does
    /// NOT read [`pose`](Self::pose)'s static-first track value.
    pub fn replacement_pose(&self, skeleton: &Skeleton, base: &[RealOrientation]) -> Pose {
        let resolutions = self.bone_resolutions(skeleton);
        self.compose(|f| self.replacement_row(&resolutions, base, f))
    }

    /// One frame of [`replacement_pose`](Self::replacement_pose), without
    /// composing the rest of the clip, for a base that changes per frame.
    pub fn replacement_frame(&self, skeleton: &Skeleton, base: &[RealOrientation], frame: usize) -> Vec<RealOrientation> {
        self.replacement_row(&self.bone_resolutions(skeleton), base, frame)
    }

    fn replacement_row(&self, resolutions: &[BoneResolution], base: &[RealOrientation], f: usize) -> Vec<RealOrientation> {
        let mut row = Vec::with_capacity(resolutions.len());
        for (b, res) in resolutions.iter().enumerate() {
            let base_b = base.get(b).copied().unwrap_or(RealOrientation::IDENTITY);
            let rotation = match res.rotation {
                TrackSource::Animated(_) => pick_rotation(self, res, f).unwrap_or(base_b.rotation),
                _ => base_b.rotation,
            };
            let translation = match res.translation {
                TrackSource::Animated(_) => pick_translation(self, res, f).unwrap_or(base_b.translation),
                _ => base_b.translation,
            };
            let scale = match res.scale {
                TrackSource::Animated(_) => pick_scale(self, res, f).unwrap_or(base_b.scale),
                _ => base_b.scale,
            };
            row.push(RealOrientation { rotation, translation, scale });
        }
        row
    }
}

#[derive(Debug, Clone, Copy)]
struct BoneResolution {
    rotation: TrackSource,
    translation: TrackSource,
    scale: TrackSource,
}

#[derive(Debug, Clone, Copy)]
enum TrackSource {
    Static(usize),
    Animated(usize),
    Identity,
}

impl BoneResolution {
    fn for_bone(bone: usize, flags: Option<&NodeFlags>) -> Self {
        match flags {
            None => {
                // No flags available — fall back to "all bones use the
                // static track in skeleton order". Right for the most
                // common static-only case (mongoose-class inline
                // layouts), wrong for tagged bone subsets — but those
                // tags carry node_flags so we won't take this path.
                Self {
                    rotation: TrackSource::Static(bone),
                    translation: TrackSource::Static(bone),
                    scale: TrackSource::Static(bone),
                }
            }
            Some(f) => Self {
                rotation: pick_source(bone, &f.static_rotation, &f.animated_rotation),
                translation: pick_source(bone, &f.static_translation, &f.animated_translation),
                scale: pick_source(bone, &f.static_scale, &f.animated_scale),
            }
        }
    }
}

fn pick_source(bone: usize, static_flags: &BitArray, animated_flags: &BitArray) -> TrackSource {
    if static_flags.bit(bone) { TrackSource::Static(static_flags.popcount_below(bone)) }
    else if animated_flags.bit(bone) { TrackSource::Animated(animated_flags.popcount_below(bone)) }
    else { TrackSource::Identity }
}

// Past a track's end the last frame holds; an empty track (the fields are
// public, so a hand-built clip can have one) has nothing to give.
/// The value of one track at `frame`: a static track's single value, an
/// animated track's value at `frame` (its last past the end), or `None` for
/// identity or a track index that is not there.
fn pick<T: Copy>(source: TrackSource, statics: &[Vec<T>], animated: Option<&[Vec<T>]>, frame: usize) -> Option<T> {
    match source {
        TrackSource::Static(i) => statics.get(i).and_then(|f| f.first()).copied(),
        TrackSource::Animated(i) => animated
            .and_then(|t| t.get(i)).and_then(|f| f.get(frame).or_else(|| f.last())).copied(),
        TrackSource::Identity => None,
    }
}
fn pick_rotation(clip: &AnimationClip, res: &BoneResolution, frame: usize) -> Option<RealQuaternion> {
    let animated = clip.animated_tracks.as_ref().map(|t| t.rotations.as_slice());
    pick(res.rotation, &clip.static_tracks.rotations, animated, frame)
}
fn pick_translation(clip: &AnimationClip, res: &BoneResolution, frame: usize) -> Option<RealPoint3d> {
    let animated = clip.animated_tracks.as_ref().map(|t| t.translations.as_slice());
    pick(res.translation, &clip.static_tracks.translations, animated, frame)
}
fn pick_scale(clip: &AnimationClip, res: &BoneResolution, frame: usize) -> Option<f32> {
    let animated = clip.animated_tracks.as_ref().map(|t| t.scales.as_slice());
    pick(res.scale, &clip.static_tracks.scales, animated, frame)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animation::{AnimatedStreamStatus, AnimationTracks, Codec, MovementData};

    fn node(name: &str, first_child: i16, next_sibling: i16, parent: i16) -> SkeletonNode {
        SkeletonNode { name: name.to_owned(), first_child, next_sibling, parent }
    }

    /// A parent or first-child index past the node block is treated as none,
    /// by the skeleton and by the bone reorientation that walks it.
    #[test]
    fn hierarchy_indices_past_the_node_block_are_treated_as_none() {
        let skeleton = Skeleton { nodes: vec![node("root", 7, -1, -1), node("bone", -1, -1, 9)] };
        assert_eq!(skeleton.parent_of(1), None);
        assert_eq!(skeleton.first_child_of(0), None);
        assert_eq!(skeleton.parent_of(5), None);
        let good = Skeleton { nodes: vec![node("root", 1, -1, -1), node("bone", -1, -1, 0)] };
        assert_eq!(good.parent_of(1), Some(0));
        assert_eq!(good.first_child_of(0), Some(1));

        let rest = vec![RealOrientation::IDENTITY; 2];
        let corrections = crate::extract::animation::halo_bone_reorientation(&skeleton, &rest).expect("two nodes");
        let mut frame = rest.clone();
        crate::extract::animation::apply_reorientation(&mut frame, &skeleton, &corrections);
        assert_eq!(skeleton.object_to_local(&rest).len(), 2);
    }

    fn about_z(degrees: f32) -> RealQuaternion {
        let half = degrees.to_radians() / 2.0;
        RealQuaternion { i: 0.0, j: 0.0, k: half.sin(), w: half.cos() }
    }

    fn at(translation: [f32; 3], rotation: RealQuaternion) -> RealOrientation {
        let [x, y, z] = translation;
        RealOrientation { rotation, translation: RealPoint3d { x, y, z }, scale: 1.0 }
    }

    fn tracks(rotations: Vec<RealQuaternion>, translations: Vec<RealPoint3d>) -> AnimationTracks {
        AnimationTracks {
            codec: Codec::UncompressedAnimated,
            frame_count: 1,
            rotations: rotations.into_iter().map(|q| vec![q]).collect(),
            translations: translations.into_iter().map(|t| vec![t]).collect(),
            scales: Vec::new(),
        }
    }

    /// One frame; `static_rotation` and `animated_rotation`/`animated_translation`
    /// are node bitmasks, with one track per set bit in node order.
    fn clip(
        static_rotation: (u64, Vec<RealQuaternion>),
        animated_rotation: (u64, Vec<RealQuaternion>),
        animated_translation: (u64, Vec<RealPoint3d>),
    ) -> AnimationClip {
        AnimationClip {
            frame_count: 1,
            static_tracks: tracks(static_rotation.1, Vec::new()),
            animated_tracks: Some(tracks(animated_rotation.1, animated_translation.1)),
            animated_status: AnimatedStreamStatus::Decoded,
            node_flags: Some(NodeFlags {
                static_rotation: BitArray::from_u64(static_rotation.0),
                static_translation: BitArray::from_u64(0),
                static_scale: BitArray::from_u64(0),
                animated_rotation: BitArray::from_u64(animated_rotation.0),
                animated_translation: BitArray::from_u64(animated_translation.0),
                animated_scale: BitArray::from_u64(0),
            }),
            movement: MovementData::default(),
            object_space_offsets: None,
        }
    }

    /// An animated track with no frames gives nothing rather than
    /// underflowing its last index, and one shorter than the frame asked
    /// for holds its last frame.
    #[test]
    fn an_empty_animated_track_gives_nothing_instead_of_underflowing() {
        let mut c = clip((0, Vec::new()), (1, vec![RealQuaternion::IDENTITY]), (0, Vec::new()));
        let res = BoneResolution {
            rotation: TrackSource::Animated(0),
            translation: TrackSource::Identity,
            scale: TrackSource::Identity,
        };
        assert!(pick_rotation(&c, &res, 5).is_some(), "a short track holds its last frame");
        c.animated_tracks.as_mut().unwrap().rotations[0].clear();
        assert_eq!(pick_rotation(&c, &res, 0), None);
    }

    fn assert_rotation(got: RealQuaternion, want: RealQuaternion, what: &str) {
        let dot = got.i * want.i + got.j * want.j + got.k * want.k + got.w * want.w;
        assert!(dot.abs() > 0.9999, "{what}: {got:?} vs {want:?}");
    }

    fn assert_translation(got: RealPoint3d, want: [f32; 3], what: &str) {
        let [x, y, z] = want;
        let close = (got.x - x).abs() < 1e-5 && (got.y - y).abs() < 1e-5 && (got.z - z).abs() < 1e-5;
        assert!(close, "{what}: {got:?} vs {want:?}");
    }

    #[test]
    fn a_runtime_overlay_leaves_static_nodes_on_the_base() {
        let skeleton = Skeleton { nodes: vec![node("root", 1, -1, -1), node("arm", -1, -1, 0)] };
        let base = vec![at([0.0; 3], about_z(10.0)), at([1.0, 0.0, 0.0], about_z(20.0))];
        // The root carries a static (authoring reference) value; the arm a delta.
        let clip = clip((0b01, vec![about_z(70.0)]), (0b10, vec![about_z(30.0)]), (0, Vec::new()));

        let runtime = clip.runtime_overlay_pose(&skeleton, &base);
        assert_rotation(runtime.frames[0][0].rotation, about_z(10.0), "static root keeps the base");
        assert_rotation(runtime.frames[0][1].rotation, about_z(50.0), "arm is base × delta");

        // The export composition keeps the static value as its reference.
        let (_, exported) = clip.overlay_pose(&skeleton, &base);
        assert_rotation(exported.frames[0][0].rotation, about_z(70.0), "export keeps the static value");
    }

    #[test]
    fn one_composed_frame_matches_that_row_of_the_whole_composed_clip() {
        let skeleton = Skeleton { nodes: vec![node("root", 1, -1, -1), node("arm", -1, -1, 0)] };
        let base = vec![at([0.0; 3], about_z(10.0)), at([1.0, 0.0, 0.0], about_z(20.0))];
        let clip = clip(
            (0b01, vec![about_z(70.0)]),
            (0b10, vec![about_z(30.0)]),
            (0b10, vec![RealPoint3d { x: 0.5, y: 0.0, z: 0.0 }]),
        );
        let overlay = clip.runtime_overlay_frame(&skeleton, &base, 0);
        let replacement = clip.replacement_frame(&skeleton, &base, 0);
        let flat = |row: &[RealOrientation]| -> Vec<f32> {
            row.iter()
                .flat_map(|t| {
                    let (q, p) = (t.rotation, t.translation);
                    [q.i, q.j, q.k, q.w, p.x, p.y, p.z, t.scale]
                })
                .collect()
        };
        assert_eq!(flat(&overlay), flat(&clip.runtime_overlay_pose(&skeleton, &base).frames[0]));
        assert_eq!(flat(&replacement), flat(&clip.replacement_pose(&skeleton, &base).frames[0]));
        // The two compositions differ, so matching each is not matching nothing.
        assert_ne!(flat(&overlay), flat(&replacement));
    }

    #[test]
    fn a_retargeted_replacement_corrects_only_the_nodes_direct_animated_children() {
        // root ─┬─ spine ── arm
        //       └─ thigh
        let skeleton = Skeleton {
            nodes: vec![
                node("root", 1, -1, -1),
                node("spine", 3, 2, 0),
                node("thigh", -1, -1, 0),
                node("arm", -1, -1, 1),
            ],
        };
        let base = vec![
            at([0.0, 0.0, 1.0], about_z(90.0)),
            at([0.5, 0.0, 0.0], RealQuaternion::IDENTITY),
            at([0.0, 0.5, 0.0], about_z(5.0)),
            at([0.25, 0.0, 0.0], RealQuaternion::IDENTITY),
        ];
        // spine and arm animated in rotation; spine in translation too.
        let clip = clip(
            (0, Vec::new()),
            (0b1010, vec![about_z(15.0), about_z(25.0)]),
            (0b0010, vec![RealPoint3d { x: 0.5, y: 0.0, z: 0.0 }]),
        );
        let object_space = [ObjectSpaceParentNode {
            node_index: 0,
            translation: RealPoint3d { x: 0.0, y: 0.0, z: 2.0 },
            rotation: RealQuaternion::IDENTITY,
            scale: 1.0,
            rule: ObjectSpaceRule::Children(OrientationComponents { rotation: true, translation: true, scale: false }),
        }];

        let pose = clip.retargeted_replacement_pose(&skeleton, &base, &base, &object_space);
        let frame = &pose.frames[0];
        // correction = inverse(root: 90° about z, up 1) × (identity, up 2)
        //            = (−90° about z, up 1)
        assert_rotation(frame[1].rotation, about_z(-75.0), "spine is correction × replacement");
        assert_translation(frame[1].translation, [0.5, 0.0, 1.0], "spine translation gains the correction's, unrotated");
        assert_rotation(frame[0].rotation, about_z(90.0), "the named node is not moved");
        assert_rotation(frame[2].rotation, about_z(5.0), "an unanimated child keeps the base");
        assert_rotation(frame[3].rotation, about_z(25.0), "a grandchild keeps the replacement");

        // The export reconstruction moves the whole tree instead.
        let mut exported = clip.replacement_pose(&skeleton, &base);
        let mut reference = base.clone();
        exported.apply_object_space_corrections(&mut reference, &skeleton, &base, &object_space);
        assert_rotation(exported.frames[0][0].rotation, RealQuaternion::IDENTITY, "export re-orients the root");
    }

    /// Halo 4's replacement keeps what the layers below have added since the
    /// stack began, and with the clip's motion root its turn is fixed in object
    /// space instead (0x14069AF00). Only the named node moves.
    #[test]
    fn a_replacement_of_halo_4_corrects_the_named_node_itself() {
        // root ── spine ── arm; spine and arm animated in rotation, spine in
        // translation too.
        let skeleton = Skeleton {
            nodes: vec![node("root", 1, -1, -1), node("spine", 2, -1, 0), node("arm", -1, -1, 1)],
        };
        let start = vec![
            at([0.0, 0.0, 1.0], about_z(90.0)),
            at([0.5, 0.0, 0.0], about_z(10.0)),
            at([0.25, 0.0, 0.0], RealQuaternion::IDENTITY),
        ];
        // An overlay below has turned the spine by 5 degrees and raised it.
        let mut base = start.clone();
        base[1] = at([0.5, 0.0, 0.25], about_z(15.0));
        let clip = clip(
            (0, Vec::new()),
            (0b110, vec![about_z(30.0), about_z(25.0)]),
            (0b010, vec![RealPoint3d { x: 1.0, y: 0.0, z: 0.0 }]),
        );
        let entry = |motion_root| ObjectSpaceParentNode {
            node_index: 1,
            translation: RealPoint3d { x: 0.0, y: 0.0, z: 3.0 },
            rotation: about_z(-40.0),
            scale: 1.0,
            rule: ObjectSpaceRule::Node {
                components: OrientationComponents { rotation: true, translation: true, scale: false },
                motion_root,
            },
        };

        let kept = clip.retargeted_replacement_pose(&skeleton, &base, &start, &[entry(false)]);
        assert_rotation(kept.frames[0][1].rotation, about_z(35.0), "the clip's turn, then the overlay's");
        assert_translation(kept.frames[0][1].translation, [1.0, 0.0, 0.25], "the clip's place and the overlay's rise");
        assert_rotation(kept.frames[0][2].rotation, about_z(25.0), "the child keeps the replacement");
        assert_rotation(kept.frames[0][0].rotation, about_z(90.0), "the root is not animated");

        let fixed = clip.retargeted_replacement_pose(&skeleton, &base, &start, &[entry(true)]);
        // The root's 90 degrees undone, the stored turn of the parent put in
        // its place: in object space the spine stands at -40 + 30 + 5.
        assert_rotation(fixed.frames[0][1].rotation, about_z(-95.0), "the turn stands in object space");
        assert_translation(fixed.frames[0][1].translation, [1.0, 0.0, 0.0], "the place stays the clip's");
        assert_rotation(fixed.frames[0][2].rotation, about_z(25.0), "the child keeps the replacement");
    }

    #[test]
    fn the_export_pins_the_node_each_game_stores_the_orientation_of() {
        // root ── spine ── arm; only arm is animated, in rotation.
        let skeleton = Skeleton {
            nodes: vec![node("root", 1, -1, -1), node("spine", 2, -1, 0), node("arm", -1, -1, 1)],
        };
        let base = vec![
            at([0.0, 0.0, 1.0], about_z(90.0)),
            at([0.5, 0.0, 0.0], RealQuaternion::IDENTITY),
            at([0.25, 0.0, 0.0], RealQuaternion::IDENTITY),
        ];
        let clip = clip((0, Vec::new()), (0b100, vec![about_z(25.0)]), (0, Vec::new()));
        let entry = |rule| ObjectSpaceParentNode {
            node_index: 1,
            translation: RealPoint3d { x: 0.0, y: 0.0, z: 3.0 },
            rotation: about_z(-40.0),
            scale: 1.0,
            rule,
        };
        let export = |entry: ObjectSpaceParentNode| {
            let mut pose = clip.replacement_pose(&skeleton, &base);
            let mut reference = base.clone();
            pose.apply_object_space_corrections(&mut reference, &skeleton, &base, &[entry]);
            (pose, reference)
        };

        // H2/H3/ODST: tool stores the named node's own orientation, read
        // from the leading frame, so that node lands on it in every frame.
        let components = OrientationComponents { rotation: true, translation: false, scale: false };
        let (pose, reference) = export(entry(ObjectSpaceRule::Children(components)));
        for (frame, what) in [(&reference, "leading frame"), (&pose.frames[0], "body frame")] {
            let spine = object_orientation(frame, &skeleton, 1);
            assert_rotation(spine.rotation, about_z(-40.0), what);
            assert_translation(spine.translation, [0.0, 0.0, 3.0], what);
            assert_rotation(frame[0].rotation, about_z(90.0), "the root above it is not moved");
        }
        assert_rotation(pose.frames[0][2].rotation, about_z(25.0), "the animated child keeps its raw value");

        // Reach/H4: the entry names the child, and its parent is pinned.
        let (pose, reference) = export(entry(ObjectSpaceRule::Node { components, motion_root: true }));
        for (frame, what) in [(&reference, "leading frame"), (&pose.frames[0], "body frame")] {
            let root = object_orientation(frame, &skeleton, 0);
            assert_rotation(root.rotation, about_z(-40.0), what);
            assert_translation(root.translation, [0.0, 0.0, 3.0], what);
        }
    }
    /// Two bones that are each other's parent. A skeleton is read out of a `.jmad`
    /// or built from definitions, so this is a fact about somebody's file, and the
    /// recursion it defeats memoised only on the way back down: the cycle ran
    /// until the stack overflowed, which aborts the process rather than failing the
    /// decode. Each bone now resolves from what it can actually reach.
    #[test]
    fn a_skeleton_whose_parents_cycle_resolves_instead_of_running_the_stack_out() {
        let skeleton = Skeleton {
            nodes: vec![
                SkeletonNode { name: "a".into(), first_child: -1, next_sibling: -1, parent: 1 },
                SkeletonNode { name: "b".into(), first_child: -1, next_sibling: -1, parent: 0 },
            ],
        };
        let a = RealOrientation {
            translation: RealPoint3d { x: 1.0, y: 0.0, z: 0.0 },
            ..RealOrientation::IDENTITY
        };
        let b = RealOrientation {
            translation: RealPoint3d { x: 0.0, y: 2.0, z: 0.0 },
            ..RealOrientation::IDENTITY
        };

        let os = frame_object_space_matrices(&[a, b], &skeleton);

        let local = |t: RealOrientation| {
            Matrix4::from_loc_rot_scale(t.translation, t.rotation, t.scale)
        };
        assert_eq!(os.len(), 2);
        assert_eq!(os[0], local(a), "a bone in a cycle resolves from its own local");
        assert_eq!(os[1], local(a) * local(b), "and the bone below it composes normally");
    }

}

