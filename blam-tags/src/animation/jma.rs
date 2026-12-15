//! JMA-family text export.
//!
//! [`Pose::write_jma`] serializes a composed pose into one of the
//! JMA-family text formats — JMM (base), JMA (dx/dy), JMT
//! (dx/dy/dyaw), JMZ (dx/dy/dz/dyaw), JMO (overlay), JMR
//! (replacement), or JMW (world-relative). [`JmaKind::from_metadata`]
//! picks the right kind from the animation's `animation type` ×
//! `frame info type` × `internal flags / world relative` schema fields;
//! an overlay or replacement with `object-space parent nodes` is named
//! JMOX / JMRX ([`JmaKind::file_extension`]) and written as JMO / JMR.
//!
//! Halo→JMA conventions applied here:
//! - **Translation `× 100`** (Halo world-units → JMA centimeter).
//! - **Version-dependent layout** ([`Pose::write_jma`]'s `version`): Halo
//!   CE's 16392 writes `first child / next sibling` node links,
//!   parent-relative transforms and **conjugated** quaternions
//!   `(-i, -j, -k, w)`; 16394 ([`JMA_ABSOLUTE_VERSION`], Halo 2 onwards)
//!   writes `parent` links, object-space transforms and quaternions as
//!   they are.
//! - **No separate movement section**. Neither version has more than
//!   `header + nodes + per-frame per-bone transforms`
//!   — no trailing per-frame movement table. Movement deltas are
//!   instead **folded into the root bone (index 0)** at write time:
//!   `dx/dy` rotate from local to world space by the accumulated
//!   yaw (per Foundry commit `850d680d` — fixes TagTool's
//!   actor-slides-backwards bug on yawed-during-walk anims), then
//!   the running translation+yaw is added/multiplied onto the root
//!   bone's pose. Verified against `General-101/Halo-Asset-Blender-
//!   Development-Toolset` (HABT) `process_file_retail.py` and
//!   TagTool's `Animation.Process()`.
//! - **Type-specific frame layout**:
//!     - Base (JMM/JMA/JMT/JMZ) and JMW: codec frames + a duplicated
//!       trailing frame (Tool expects a held terminal pose for
//!       blending into the next anim).
//!     - Replacement (JMR): a leading rest-pose frame, then codec
//!       frames. Tool subtracts the leading frame at re-build time
//!       to derive deltas.
//!     - Overlay (JMO): a leading *reference* frame, then the composed
//!       full poses. Overlay codec values are deltas-from-rest, so the
//!       caller composes them onto the rest pose via
//!       [`AnimationClip::overlay_pose`](super::AnimationClip::overlay_pose)
//!       (Foundry's `compose_overlay_animation` rules) **before** the
//!       writer — the writer just emits the result and prepends the
//!       reference as `defaults`. The writer no longer composes.
//!
//!   In all cases the final on-disk frame count is `codec_count + 1`.

use crate::game::Game;
use crate::geometry::write_floats;
use crate::math::{RealPoint3d, RealQuaternion, RealVector3d};

use super::{AnimationType, MovementData, MovementFrame, MovementKind, NodeTransform, Pose, Skeleton};

/// JMA-family file extension — picked from the animation's
/// `animation type` × `frame info type` × world-relative flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JmaKind {
    /// Base animation, no movement data.
    Jmm,
    /// Base + dx/dy.
    Jma,
    /// Base + dx/dy/dyaw.
    Jmt,
    /// Base + dx/dy/dz/dyaw.
    Jmz,
    /// Overlay animation.
    Jmo,
    /// Replacement animation.
    Jmr,
    /// World-relative (no movement, but selected via
    /// `internal_flags / world relative` rather than `animation type`).
    Jmw,
}

impl JmaKind {
    /// Uppercase JMA-family file extension (no leading dot).
    pub fn extension(self) -> &'static str {
        match self {
            Self::Jmm => "JMM", Self::Jma => "JMA", Self::Jmt => "JMT", Self::Jmz => "JMZ",
            Self::Jmo => "JMO", Self::Jmr => "JMR", Self::Jmw => "JMW",
        }
    }

    /// Pick the right JMA-family kind from the per-animation metadata.
    ///
    /// `world_relative` is the `internal flags / world relative` bit
    /// from the jmad's `animations[i]` block — JMW is base + this
    /// bit, NOT a separate `animation_type` enum value (the schema has
    /// `base / overlay / replacement`, plus `none` from Reach on, which
    /// is read as base). Mirrors TagTool's
    /// `GetAnimationExtension(type, frame_info, worldRelative)` and
    /// Foundry's `internal_flags.TestBit("world relative")`.
    pub fn from_metadata(
        animation_type: Option<&str>,
        frame_info_type: Option<&str>,
        world_relative: bool,
    ) -> Self {
        Self::from_kinds(
            animation_type.map(AnimationType::from_schema_name).unwrap_or_default(),
            frame_info_type.map(MovementKind::from_schema_name).unwrap_or_default(),
            world_relative,
        )
    }

    /// [`from_metadata`](Self::from_metadata) over names already resolved:
    /// an animation's [`kind`](super::AnimationGroup::kind) and
    /// [`frame_info_kind`](super::AnimationGroup::frame_info_kind).
    pub fn from_kinds(animation_type: AnimationType, frame_info_type: MovementKind, world_relative: bool) -> Self {
        match animation_type {
            AnimationType::Overlay => return Self::Jmo,
            AnimationType::Replacement => return Self::Jmr,
            AnimationType::Base => {}
        }
        if world_relative {
            return Self::Jmw;
        }
        match frame_info_type {
            MovementKind::DxDy => Self::Jma,
            MovementKind::DxDyDyaw => Self::Jmt,
            // dz-bearing movement (incl. angle-axis and absolute) → JMZ
            // so the writer folds it into the root bone.
            MovementKind::DxDyDzDyaw | MovementKind::DxDyDzDangleAxis | MovementKind::XyzAbsolute => Self::Jmz,
            MovementKind::None => Self::Jmm,
        }
    }

    /// The file extension tool needs to rebuild this animation as it is.
    ///
    /// An overlay or replacement that carries `object-space parent
    /// nodes` is `JMOX` / `JMRX`, everything else
    /// [`extension`](Self::extension). Tool only fills that block for
    /// the `x` extensions: the H2, H3 and ODST importers record it for
    /// `jmrx` alone (flag `0x10` in H2, `0x20` in H3/ODST, passed to the
    /// shared importer that `jmr` also calls), and Reach's for `jmox`
    /// and `jmrx` (flag `0x20`). A plain `JMR` reimports with the block
    /// empty, and the animation then plays without its retargeting.
    pub fn file_extension(self, has_object_space_parents: bool) -> &'static str {
        match self {
            Self::Jmo if has_object_space_parents => "JMOX",
            Self::Jmr if has_object_space_parents => "JMRX",
            _ => self.extension(),
        }
    }

    /// Whether this kind accumulates per-frame movement deltas into
    /// the root bone at write time. Only the base kinds with movement
    /// data (`Jma / Jmt / Jmz`) do; the rest emit per-bone transforms
    /// without any movement folding.
    pub fn folds_movement(self) -> bool {
        matches!(self, Self::Jma | Self::Jmt | Self::Jmz)
    }

    /// `JMR / JMO` prepend a leading reference frame so Tool's
    /// importer can derive deltas/composition cleanly during re-build.
    /// For `JMR` the leading frame is the rest pose; for `JMO` it is the
    /// overlay's per-bone *reference* (static value where static-flagged,
    /// else rest) — both supplied to the writer as `defaults`. Overlay
    /// composition itself is done before the writer, by
    /// [`AnimationClip::overlay_pose`](super::AnimationClip::overlay_pose).
    pub fn prepends_rest_pose(self) -> bool {
        matches!(self, Self::Jmo | Self::Jmr)
    }

    /// Base kinds (`JMM / JMA / JMT / JMZ`) and `JMW` append a
    /// duplicated trailing frame as the held terminal pose.
    pub fn appends_held_frame(self) -> bool {
        matches!(self, Self::Jmm | Self::Jma | Self::Jmt | Self::Jmz | Self::Jmw)
    }
}

impl Pose {
    /// Write this pose as a JMA-family text file (`.JMM/.JMA/.JMT/...`).
    /// See the [module docs](self) for the full layout convention.
    ///
    /// `defaults` supplies the leading frame prepended for JMR/JMO. For
    /// JMR it is the per-skeleton-bone rest pose (built from the
    /// render_model's `nodes[]` defaults plus the jmad's `additional node
    /// data` fallback); for JMO it is the *reference* frame returned by
    /// [`AnimationClip::overlay_pose`](super::AnimationClip::overlay_pose)
    /// (which already composed the body `Pose` against the rest pose). The
    /// writer performs no overlay composition of its own.
    ///
    /// `movement` carries per-frame root deltas in **local space**.
    /// For movement-bearing kinds (JMA/JMT/JMZ) the writer rotates
    /// `dx/dy` by the accumulated yaw before adding it to the root
    /// bone's pose — Foundry-style local→world fix per commit
    /// `850d680d`. JMM/JMW/JMO/JMR ignore `movement` entirely.
    ///
    /// `version` picks the on-disk layout; see [`crate::game::Game::jma_version`].
    /// Below [`JMA_ABSOLUTE_VERSION`] (Halo CE's 16392): checksum after the
    /// node count, `first child / next sibling` node links, parent-relative
    /// transforms and conjugated quaternions. From it on (Halo 2 onwards):
    /// checksum second, `parent` node links, object-space transforms and
    /// quaternions as they are — read off Halo 2 MCC tool.exe's
    /// `intermediate_animation.cpp`, which turns each node back into its
    /// parent's space with `inverse(parent) * node` after reading.
    pub fn write_jma<W: std::io::Write>(
        &self,
        writer: &mut W,
        skeleton: &Skeleton,
        defaults: &[NodeTransform],
        header: &JmaHeader<'_>,
        movement: Option<&MovementData>,
    ) -> std::io::Result<()> {
        let JmaHeader { node_list_checksum, kind, actor_name, frame_rate, version } = *header;
        let codec_count = self.frames.len();
        // The header promises one transform per skeleton node in every
        // frame, so a frame (or a rest pose that will be written) of any
        // other length would make a file Tool misreads from that point on.
        let nodes = skeleton.len();
        let short = |what: &str, len: usize| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("{what} has {len} transforms but the skeleton has {nodes} nodes"),
            )
        };
        if let Some(frame) = self.frames.iter().find(|f| f.len() != nodes) {
            return Err(short("a frame", frame.len()));
        }
        if codec_count > 0 && kind.prepends_rest_pose() && defaults.len() != nodes {
            return Err(short("the rest pose", defaults.len()));
        }
        // Tool re-importers expect codec_count + 1 frames: a leading
        // rest pose for JMR/JMO, or a held trailing frame for the
        // base kinds and JMW.
        let total_frames = if codec_count == 0 { 0 } else { codec_count + 1 };
        let absolute = version >= JMA_ABSOLUTE_VERSION;

        // Header.
        writeln!(writer, "{version}")?;
        if absolute {
            writeln!(writer, "{node_list_checksum}")?;
        }
        writeln!(writer, "{total_frames}")?;
        writeln!(writer, "{frame_rate}")?;
        writeln!(writer, "1")?;
        writeln!(writer, "{actor_name}")?;
        writeln!(writer, "{}", skeleton.len())?;
        if !absolute {
            writeln!(writer, "{node_list_checksum}")?;
        }

        // Skeleton.
        for node in &skeleton.nodes {
            writeln!(writer, "{}", node.name)?;
            if absolute {
                writeln!(writer, "{}", node.parent)?;
            } else {
                writeln!(writer, "{}", node.first_child)?;
                writeln!(writer, "{}", node.next_sibling)?;
            }
        }

        if codec_count == 0 {
            return writer.flush();
        }

        // Optional leading rest-pose frame for JMR/JMO. Movement
        // accumulation hasn't started yet, so the rest pose is
        // emitted unmodified.
        // One set of buffers for every frame written, rather than a few
        // allocated per frame.
        let mut scratch = FrameScratch::default();
        if kind.prepends_rest_pose() {
            scratch.composed.extend_from_slice(defaults);
            write_frame(writer, skeleton, version, &mut scratch)?;
        }

        // Movement folding state — accumulated through every codec
        // frame. A delta accumulator is advanced *after* each frame is
        // written, so frame 0 holds the root still and movement begins
        // accumulating from frame 1. This mirrors Foundry's prepended
        // zero movement frame (`_movement_data_from_second_frame`); the
        // trailing held frame then carries the final (full) accumulation.
        // Absolute movement is not a delta: movement frame `f` IS the
        // position at frame `f` (the H2A sampler `sub_140537E90` returns
        // `movement[f]` at integral `f`), so it is set *before* frame `f`
        // is written and never accumulated.
        let mut accumulated_translation = RealPoint3d::default();
        let mut accumulated_rotation = RealQuaternion::IDENTITY;
        let movement_absolute = movement.map(|m| m.kind.is_absolute()).unwrap_or(false);

        let compose = |composed: &mut Vec<NodeTransform>, frame: &[NodeTransform], translation: RealPoint3d, rotation: RealQuaternion| {
            composed.clear();
            composed.extend(frame.iter().enumerate().map(|(bone_idx, transform)| {
                compose_frame_bone(*transform, bone_idx, translation, rotation, kind)
            }));
        };

        for (frame_idx, frame) in self.frames.iter().enumerate() {
            if movement_absolute
                && kind.folds_movement()
                && let Some(local) = movement.and_then(|m| m.frames.get(frame_idx))
            {
                accumulated_translation = RealPoint3d { x: local.dx, y: local.dy, z: local.dz };
            }
            compose(&mut scratch.composed, frame, accumulated_translation, accumulated_rotation);
            write_frame(writer, skeleton, version, &mut scratch)?;

            // Advance a delta AFTER writing so the next frame reflects this
            // frame's delta (Foundry's frame-0-is-rest convention).
            if kind.folds_movement()
                && !movement_absolute
                && let Some(local) = movement.and_then(|m| m.frames.get(frame_idx)) {
                    advance_movement(&mut accumulated_translation, &mut accumulated_rotation, local);
                }
        }

        // Trailing held frame — duplicate of the last codec frame's
        // pose, carrying the final accumulated movement (which now
        // includes the last codec frame's delta).
        if kind.appends_held_frame()
            && let Some(last_frame) = self.frames.last()
        {
            compose(&mut scratch.composed, last_frame, accumulated_translation, accumulated_rotation);
            write_frame(writer, skeleton, version, &mut scratch)?;
        }

        writer.flush()?;
        Ok(())
    }
}

/// The first JMA version whose nodes name their parent and whose frames hold
/// object-space transforms with unconjugated quaternions. Halo 2 MCC
/// tool.exe refuses anything older ("ANIMATION FILE IS OUTDATED! … expected at
/// least version 16394"), and Halo CE MCC tool.exe accepts nothing newer than
/// 16393.
pub const JMA_ABSOLUTE_VERSION: u16 = 16394;

/// The JMA-family (animation) text-format version `game`'s tools
/// read/write, as their MCC tool.exe readers accept it:
///
/// - **Halo 1: 16392.** Halo CE tool.exe parses 16390–16393 only, and
///   writes 16392 itself.
/// - **Halo 2 and Halo 3+: 16394.** Both parse 16390–16395, but Halo 2's
///   refuses anything below 16394 ("ANIMATION FILE IS OUTDATED! …
///   expected at least version 16394") and Halo 3's warns that the import
///   "may have problems later".
///
/// 16394 is a different layout, not a renumbering; see
/// [`JMA_ABSOLUTE_VERSION`]. The later 16395 only adds
/// an optional per-frame root transform block, which extraction does not
/// need.
pub fn jma_version(game: Game) -> u16 {
    match game {
        Game::Halo1 => 16392,
        Game::Halo2 | Game::Halo3 => JMA_ABSOLUTE_VERSION,
    }
}



/// The frame rate a JMA header gives when the animation names none: 30.
pub const JMA_FRAME_RATE: u32 = 30;

/// What a JMA header says beside the frames: the node list checksum, the
/// kind, the actor, the frame rate and the file version.
#[derive(Debug, Clone, Copy)]
pub struct JmaHeader<'a> {
    pub node_list_checksum: i32,
    pub kind: JmaKind,
    pub actor_name: &'a str,
    /// Frames per second: [`JMA_FRAME_RATE`], or 25 for a Halo CE
    /// animation flagged `25Hz (PAL)`.
    pub frame_rate: u32,
    /// The on-disk layout ([`crate::game::Game::jma_version`]).
    pub version: u16,
}

/// The buffers [`write_frame`] works in, kept across the frames of one
/// animation.
#[derive(Default)]
struct FrameScratch {
    /// The frame to write, parent-relative.
    composed: Vec<NodeTransform>,
    /// Object-space transforms, filled by [`object_space_frame`].
    resolved: Vec<Option<NodeTransform>>,
    /// [`object_space_frame`]'s walk up a node's parents.
    chain: Vec<usize>,
}

/// Write `scratch.composed`, one frame of parent-relative transforms, in
/// `version`'s layout.
fn write_frame<W: std::io::Write>(
    writer: &mut W,
    skeleton: &Skeleton,
    version: u16,
    scratch: &mut FrameScratch,
) -> std::io::Result<()> {
    if version < JMA_ABSOLUTE_VERSION {
        for transform in &scratch.composed {
            write_transform(writer, *transform, true)?;
        }
        return Ok(());
    }
    object_space_frame(skeleton, &scratch.composed, &mut scratch.resolved, &mut scratch.chain);
    for transform in &scratch.resolved {
        write_transform(writer, transform.unwrap_or(NodeTransform::IDENTITY), false)?;
    }
    Ok(())
}

/// Compose a frame of parent-relative transforms into object space, each node
/// through its chain of parents, into `resolved` (one entry per node; `None`
/// stands for the identity). A node with no parent, or a parent outside the
/// frame, is already in object space. `chain` is a walk buffer, passed in so
/// a caller writing many frames allocates it once.
#[allow(clippy::indexing_slicing, reason = "every index is a node checked to be below frame.len(), and resolved has frame.len() entries")]
pub(crate) fn object_space_frame(
    skeleton: &Skeleton,
    frame: &[NodeTransform],
    resolved: &mut Vec<Option<NodeTransform>>,
    chain: &mut Vec<usize>,
) {
    resolved.clear();
    resolved.resize(frame.len(), None);
    for index in 0..frame.len() {
        // Walk up to the nearest resolved ancestor (or the root), then come
        // back down composing. Bounded by the node count, so a malformed
        // parent cycle stops rather than looping.
        chain.clear();
        chain.push(index);
        while chain.len() <= frame.len() {
            let Some(&node) = chain.last() else { break };
            let parent = skeleton.nodes.get(node).map_or(-1, |n| n.parent);
            if parent < 0 || parent as usize >= frame.len() || resolved[parent as usize].is_some() {
                break;
            }
            chain.push(parent as usize);
        }
        for &node in chain.iter().rev() {
            if resolved[node].is_some() {
                continue;
            }
            let parent = skeleton.nodes.get(node).map_or(-1, |n| n.parent);
            let local = frame[node];
            resolved[node] = Some(match parent {
                p if p >= 0 && (p as usize) < frame.len() && p as usize != node => match resolved[p as usize] {
                    Some(parent) => compose_transforms(parent, local),
                    None => local,
                },
                _ => local,
            });
        }
    }
}

/// `parent * child`, as Halo 2 tool.exe composes a real orientation
/// (`sub_682D50`): rotations multiply, the child's translation is rotated and
/// scaled by the parent's before the parent's is added, and scales multiply.
pub(crate) fn compose_transforms(parent: NodeTransform, child: NodeTransform) -> NodeTransform {
    let rotated = parent.rotation.rotate(RealVector3d {
        i: child.translation.x,
        j: child.translation.y,
        k: child.translation.z,
    });
    NodeTransform {
        rotation: parent.rotation * child.rotation,
        translation: RealPoint3d {
            x: parent.translation.x + parent.scale * rotated.i,
            y: parent.translation.y + parent.scale * rotated.j,
            z: parent.translation.z + parent.scale * rotated.k,
        },
        scale: parent.scale * child.scale,
    }
}

/// Apply this frame's local movement delta to the running accumulators.
/// Translation is rotated into world space by the rotation accumulated
/// so far, then added; rotation is composed afterwards (Foundry's
/// `apply_movement_data` order — rotate first, accumulate after).
/// Absolute movement ([`MovementKind::XyzAbsolute`]) never comes here: the
/// writer sets its position before each frame instead.
fn advance_movement(translation: &mut RealPoint3d, accumulated_rotation: &mut RealQuaternion, local: &MovementFrame) {
    let world = *accumulated_rotation * RealVector3d { i: local.dx, j: local.dy, k: local.dz };
    translation.x += world.i;
    translation.y += world.j;
    translation.z += world.k;
    *accumulated_rotation = (*accumulated_rotation * local.rotation).normalized();
}

/// Fold accumulated movement into the root bone for the given JMA kind.
/// Overlay/replacement composition is done upstream (see
/// [`AnimationClip::pose`](super::AnimationClip::pose) /
/// [`overlay_pose`](super::AnimationClip::overlay_pose)); this only
/// applies the movement deltas, which live on the root bone (index 0) of
/// the movement-bearing base kinds (`JMA / JMT / JMZ`). Returns the
/// transform to write (post-conjugate / scale-by-100 are still applied
/// by [`write_transform`]).
fn compose_frame_bone(
    transform: NodeTransform,
    bone_idx: usize,
    accumulated_translation: RealPoint3d,
    accumulated_rotation: RealQuaternion,
    kind: JmaKind,
) -> NodeTransform {
    let mut t = transform.translation;
    let mut q = transform.rotation;
    let s = transform.scale;

    // The movement point is added to the root's own translation, absolute
    // movement included: the game adds the sampled absolute point to the
    // object-space origin (`sub_140E7ED80`), it does not replace the pose.
    if kind.folds_movement() && bone_idx == 0 {
        t = t + accumulated_translation.as_vector();
        q = accumulated_rotation * q;
    }

    NodeTransform { translation: t, rotation: q, scale: s }
}

/// Write one (translation, rotation, scale) bone-frame triple in
/// JMA-on-disk format: translation `× 100` (cm convention), the quaternion
/// **conjugated** (`(-i, -j, -k, w)`) when `conjugate` (versions before
/// [`JMA_ABSOLUTE_VERSION`], whose readers negate `w` back) or as it is, and
/// scale unchanged.
fn write_transform<W: std::io::Write>(writer: &mut W, t: NodeTransform, conjugate: bool) -> std::io::Result<()> {
    let p = t.translation;
    write_floats(writer, &[p.x * 100.0, p.y * 100.0, p.z * 100.0])?;
    let q = t.rotation;
    if conjugate {
        write_floats(writer, &[-q.i, -q.j, -q.k, q.w])?;
    } else {
        write_floats(writer, &[q.i, q.j, q.k, q.w])?;
    }
    write_floats(writer, &[t.scale])?;
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::animation::SkeletonNode;

    fn node(name: &str, first_child: i16, next_sibling: i16, parent: i16) -> SkeletonNode {
        SkeletonNode { name: name.to_owned(), first_child, next_sibling, parent }
    }

    /// `root` turned 90° about Z and lifted 1 unit, with `hand` 1 unit along
    /// root's X and `tip` 1 unit along hand's X, half scale.
    fn arm() -> (Skeleton, Vec<NodeTransform>) {
        let skeleton = Skeleton {
            nodes: vec![node("root", 1, -1, -1), node("hand", 2, -1, 0), node("tip", -1, -1, 1)],
        };
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let frame = vec![
            NodeTransform {
                rotation: RealQuaternion { i: 0.0, j: 0.0, k: half, w: half },
                translation: RealPoint3d { x: 0.0, y: 0.0, z: 1.0 },
                scale: 1.0,
            },
            NodeTransform {
                rotation: RealQuaternion::IDENTITY,
                translation: RealPoint3d { x: 1.0, y: 0.0, z: 0.0 },
                scale: 0.5,
            },
            NodeTransform {
                rotation: RealQuaternion::IDENTITY,
                translation: RealPoint3d { x: 1.0, y: 0.0, z: 0.0 },
                scale: 1.0,
            },
        ];
        (skeleton, frame)
    }

    fn header(kind: JmaKind, version: u16) -> JmaHeader<'static> {
        JmaHeader { node_list_checksum: 1234, kind, actor_name: "actor", frame_rate: JMA_FRAME_RATE, version }
    }

    /// The header's frame-rate line is the animation's, so a Halo CE PAL
    /// animation says 25, not 30.
    #[test]
    fn the_frame_rate_line_is_the_animations() {
        let (skeleton, frame) = arm();
        let pose = Pose { frames: vec![frame.clone()] };
        let mut out = Vec::new();
        let pal = JmaHeader { frame_rate: 25, ..header(JmaKind::Jmm, 16392) };
        pose.write_jma(&mut out, &skeleton, &frame, &pal, None).unwrap();
        let text = String::from_utf8(out).unwrap();
        // 16392: version, frame count, frame rate.
        assert_eq!(text.lines().nth(2), Some("25"), "{text}");
        assert_eq!(write(16392).lines().nth(2), Some("30"));
    }

    fn write(version: u16) -> String {
        let (skeleton, frame) = arm();
        let pose = Pose { frames: vec![frame.clone()] };
        let mut out = Vec::new();
        pose.write_jma(&mut out, &skeleton, &frame, &header(JmaKind::Jmm, version), None)
            .unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn a_frame_shorter_than_the_skeleton_is_refused() {
        let (skeleton, frame) = arm();
        let pose = Pose { frames: vec![frame[..1].to_vec()] };
        let mut out = Vec::new();
        let err = pose
            .write_jma(&mut out, &skeleton, &frame, &header(JmaKind::Jmm, 16392), None)
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

        let pose = Pose { frames: vec![frame.clone()] };
        let err = pose
            .write_jma(&mut out, &skeleton, &frame[..1], &header(JmaKind::Jmr, 16392), None)
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }

    fn floats(line: &str) -> Vec<f32> {
        line.split('\t').map(|v| v.parse().unwrap()).collect()
    }

    /// Only an overlay or replacement carrying object-space parents gets the
    /// X extension; every other kind keeps its own.
    #[test]
    fn only_an_overlay_or_replacement_with_object_space_parents_takes_the_x_extension() {
        assert_eq!(JmaKind::Jmr.file_extension(true), "JMRX");
        assert_eq!(JmaKind::Jmo.file_extension(true), "JMOX");
        assert_eq!(JmaKind::Jmr.file_extension(false), "JMR");
        assert_eq!(JmaKind::Jmo.file_extension(false), "JMO");
        for kind in [JmaKind::Jmm, JmaKind::Jma, JmaKind::Jmt, JmaKind::Jmz, JmaKind::Jmw] {
            assert_eq!(kind.file_extension(true), kind.extension(), "{kind:?}");
        }
    }

    /// Halo CE's layout is what every game got before 16394 existed here.
    #[test]
    fn version_16392_keeps_the_parent_relative_layout() {
        let text = write(16392);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[..16],
            [
                "16392", "2", "30", "1", "actor", "3", "1234",
                "root", "1", "-1", "hand", "2", "-1", "tip", "-1", "-1",
            ]
        );
        // Frame 0, root: local, quaternion conjugated.
        assert_eq!(floats(lines[16]), [0.0, 0.0, 100.0]);
        let q = floats(lines[17]);
        assert!(q[2] < 0.0 && q[3] > 0.0, "root quaternion not conjugated: {q:?}");
        // hand: still in root's space.
        assert_eq!(floats(lines[19]), [100.0, 0.0, 0.0]);
    }

    #[test]
    fn version_16394_writes_parents_and_object_space_transforms() {
        let text = write(16394);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[..13],
            ["16394", "1234", "2", "30", "1", "actor", "3", "root", "-1", "hand", "0", "tip", "1"]
        );
        let close = |got: Vec<f32>, want: [f32; 3]| {
            assert!(
                got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-3),
                "{got:?} vs {want:?}"
            );
        };
        // root as it is; its quaternion unconjugated.
        close(floats(lines[13]), [0.0, 0.0, 100.0]);
        let q = floats(lines[14]);
        assert!(q[2] > 0.0 && q[3] > 0.0, "root quaternion conjugated: {q:?}");
        // hand: root's X is world Y.
        close(floats(lines[16]), [0.0, 100.0, 100.0]);
        // tip: half scale from hand, so half a unit further along world Y.
        close(floats(lines[19]), [0.0, 150.0, 100.0]);
        assert_eq!(floats(lines[21]), [0.5]);
    }

    /// Read a 16394 frame back the way Halo 2 MCC tool.exe does
    /// (`intermediate_animation.cpp`): translation × 0.01, quaternion as
    /// written, then from the last node to the first,
    /// `node = inverse(parent) * node`. It must give back the pose that was
    /// written.
    #[test]
    fn version_16394_reads_back_through_the_tool_s_inverse() {
        let (skeleton, frame) = arm();
        let text = write(16394);
        let lines: Vec<&str> = text.lines().collect();
        let mut read: Vec<NodeTransform> = (0..3)
            .map(|n| {
                let t = floats(lines[13 + n * 3]);
                let q = floats(lines[14 + n * 3]);
                let s = floats(lines[15 + n * 3]);
                NodeTransform {
                    translation: RealPoint3d { x: t[0] * 0.01, y: t[1] * 0.01, z: t[2] * 0.01 },
                    rotation: RealQuaternion { i: q[0], j: q[1], k: q[2], w: q[3] }.normalized(),
                    scale: s[0],
                }
            })
            .collect();
        // The tool's `real_orientation` inverse (`sub_682960`).
        let inverse = |t: NodeTransform| {
            let rotation = RealQuaternion { i: t.rotation.i, j: t.rotation.j, k: t.rotation.k, w: -t.rotation.w };
            let scale = 1.0 / t.scale;
            let moved = rotation.rotate(RealVector3d { i: t.translation.x, j: t.translation.y, k: t.translation.z });
            NodeTransform {
                rotation,
                translation: RealPoint3d { x: -moved.i * scale, y: -moved.j * scale, z: -moved.k * scale },
                scale,
            }
        };
        for index in (0..3).rev() {
            let parent = skeleton.nodes[index].parent;
            if parent >= 0 {
                read[index] = compose_transforms(inverse(read[parent as usize]), read[index]);
            }
        }
        for (index, (got, want)) in read.iter().zip(&frame).enumerate() {
            let same_rotation = (got.rotation.i * want.rotation.i
                + got.rotation.j * want.rotation.j
                + got.rotation.k * want.rotation.k
                + got.rotation.w * want.rotation.w)
                .abs();
            assert!(same_rotation > 0.9999, "node {index} rotation {got:?} vs {want:?}");
            for (g, w) in [
                (got.translation.x, want.translation.x),
                (got.translation.y, want.translation.y),
                (got.translation.z, want.translation.z),
                (got.scale, want.scale),
            ] {
                assert!((g - w).abs() < 1e-4, "node {index}: {got:?} vs {want:?}");
            }
        }
    }

    /// Every movement option any game's schema offers resolves to its
    /// movement kind and extension. The names are matched literally, so a
    /// spelling the schemas never use (Reach's `dangle-axis` was matched as
    /// `dangle_axis`) silently drops the animation's movement.
    /// E05-a-S3-02: absolute movement frame `f` lands on frame `f` (no
    /// one-frame lag), added to the root's own translation; the held frame
    /// carries the last position.
    #[test]
    fn absolute_movement_is_written_on_its_own_frame() {
        let skeleton = Skeleton { nodes: vec![node("root", -1, -1, -1)] };
        let rest = NodeTransform {
            rotation: RealQuaternion::IDENTITY,
            translation: RealPoint3d { x: 0.0, y: 0.0, z: 1.0 },
            scale: 1.0,
        };
        let pose = Pose { frames: vec![vec![rest]; 2] };
        let at = |x: f32| MovementFrame { dx: x, ..MovementFrame::default() };
        let movement = MovementData { kind: MovementKind::XyzAbsolute, frames: vec![at(2.0), at(5.0)] };
        let mut out = Vec::new();
        pose.write_jma(&mut out, &skeleton, &[rest], &header(JmaKind::Jmz, 16392), Some(&movement)).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        // Header (7) + one node (3), then three lines per frame.
        let translation = |frame: usize| floats(lines[10 + frame * 3]);
        assert_eq!(translation(0), [200.0, 0.0, 100.0], "frame 0 is at movement[0], on top of the root");
        assert_eq!(translation(1), [500.0, 0.0, 100.0]);
        assert_eq!(translation(2), [500.0, 0.0, 100.0], "the held frame keeps the last position");
    }

    #[test]
    fn every_schema_frame_info_option_has_a_movement_kind() {
        use crate::animation::MovementKind;
        // The enum's key differs by game (`frame_info_type_enum`, or CE's and
        // H2's `frame info type`), so it is found through the field's own
        // `definition` rather than a fixed key.
        fn frame_info_enums(value: &serde_json::Value, out: &mut Vec<String>) {
            match value {
                serde_json::Value::Object(map) => {
                    let is_field = map.get("name").and_then(|n| n.as_str())
                        .is_some_and(|n| n.starts_with("frame info type"));
                    if let (true, Some(def)) = (is_field, map.get("definition").and_then(|d| d.as_str())) {
                        out.push(def.to_owned());
                    }
                    map.values().for_each(|v| frame_info_enums(v, out));
                }
                serde_json::Value::Array(items) => items.iter().for_each(|v| frame_info_enums(v, out)),
                _ => {}
            }
        }
        let mut checked = 0;
        for entry in std::fs::read_dir("../definitions").unwrap().flatten() {
            for group in ["model_animation_graph.json", "model_animations.json"] {
                let Ok(text) = std::fs::read_to_string(entry.path().join(group)) else { continue };
                let schema: serde_json::Value = serde_json::from_str(&text).unwrap();
                let mut enums = Vec::new();
                frame_info_enums(&schema, &mut enums);
                let options: Vec<&str> = enums.iter()
                    .filter_map(|name| schema["enums_flags"][name.as_str()]["options"].as_array())
                    .flatten()
                    .filter_map(|option| option.as_str())
                    .collect();
                assert!(!options.is_empty(), "{}: no frame info type options", entry.path().join(group).display());
                for option in options {
                    let movement = MovementKind::from_schema_name(option);
                    let kind = JmaKind::from_metadata(Some("base"), Some(option), false);
                    let want = match movement {
                        MovementKind::None => JmaKind::Jmm,
                        MovementKind::DxDy => JmaKind::Jma,
                        MovementKind::DxDyDyaw => JmaKind::Jmt,
                        _ => JmaKind::Jmz,
                    };
                    // Halo 4 and H2A also offer `auto`; what it stores isn't
                    // established, so it stays unmapped rather than guessed.
                    assert!(
                        matches!(option, "none" | "auto") || movement != MovementKind::None,
                        "{}: {option:?} maps to no movement", entry.path().display(),
                    );
                    assert_eq!(kind, want, "{}: {option:?}", entry.path().display());
                    checked += 1;
                }
            }
        }
        // Every game, Halo CE and Halo 2 included.
        assert!(checked >= 40, "only {checked} options found under ../definitions");
    }
}
