//! Halo CE `model_animations` (group `antr`) animation decode.
//!
//! Halo CE predates the gen3 codec-pack model entirely: each animation in
//! the root-level `animations` block stores its frames as two raw blobs —
//! `default data` (static, shared across all frames) and `frame data`
//! (`frame count` consecutive frames, each `frame size` bytes) — plus three
//! 64-bit node-flag masks (`node rotation flag data` / `node trans. flag
//! data` / `node scale flag data`, each a two-`long_integer` array). For each node,
//! a flag bit decides per component (rotation, translation, scale) whether
//! that component is **animated** (set → read per-frame from `frame data`)
//! or **static** (clear → read once from `default data`). Components are
//! laid out node-major in the order rotation → translation → scale, and a
//! node contributes a component to exactly one blob, so
//! `len(default data) + frame_size == node_count × 24` for an uncompressed
//! animation (rotation 4×int16, translation 3×f32, scale f32 = 8+12+4).
//!
//! When the per-animation `compressed data` flag is set, `frame data` holds
//! a keyframe-compressed block at `offset to compressed data` instead (6-byte
//! quaternions, real_point3d translations, f32 scales, each with a per-node
//! keyframe table). See `decode_compressed`.
//!
//! This module reuses the shared [`AnimationClip`] currency: it fills
//! `static_tracks` / `animated_tracks` packed in node order and `node_flags`
//! as component masks, so the existing [`AnimationClip::pose`](super::AnimationClip::pose),
//! `overlay_pose`, `replacement_pose`, and JMA writer all work unchanged.
//!
//! Layout RE'd from the symbolated pre-release CE Anniversary X360 build
//! (`animation_get_node_orientations` @ 0x83796b48, `animation_get_frame_data`
//! @ 0x838186f0, `quaternion_decompress_6byte` @ 0x837959f0, the
//! `animation_get_keyframe_*` family).

use crate::file::TagFile;
use crate::io::Endian;
use crate::io::slice::{f32_at, i16_at, u16_at, u32_at};
use crate::math::{RealPoint3d, RealQuaternion};

use super::{
    AnimatedStreamStatus, AnimationClip, AnimationTracks, AnimationType, BitArray, Codec, MovementData,
    MovementFrame, MovementKind, NodeFlags, OptionName,
};

/// Engine dequantization factor for the 16-bit rotation components, taken
/// verbatim from the CE engine (`× 0.000030518509`, ≈ 1/32767).
const ROT_SCALE: f32 = 0.000_030_518_51;

/// One Halo CE animation: per-animation header metadata plus borrowed
/// references to its `default data` / `frame data` / `frame info` blobs.
#[derive(Debug)]
pub struct CeAnimation<'a> {
    /// Index in the root `animations` block.
    pub index: usize,
    pub name: Option<String>,
    /// `base` / `overlay` / `replacement`.
    pub animation_type: Option<OptionName<AnimationType>>,
    /// Movement kind, in the comma form (`dx,dy`) the shared
    /// [`JmaKind`](super::JmaKind) / [`MovementKind`] expect.
    pub frame_info_type: Option<OptionName<MovementKind>>,
    /// `flags / world relative` (bit 1) — selects JMW for base animations.
    pub world_relative: bool,
    /// Frames per second: 25 when `flags / 25Hz (PAL)` is set, else
    /// [`super::JMA_FRAME_RATE`].
    pub frame_rate: u32,
    pub frame_count: u16,
    /// `loop frame index`: the frame a looping animation continues from
    /// after its last. The game restarts at frame 0 when it is 0.
    pub loop_frame_index: u16,
    pub node_count: usize,
    pub node_list_checksum: i32,
    frame_size: usize,
    /// `flags / compressed data` (bit 0).
    compressed: bool,
    compressed_offset: usize,
    /// Whether this animation's raw blobs are big-endian. Base-game
    /// (Xbox-origin) tags are BE; modern PC-authored content (e.g. the
    /// Digsite restored cyborg emotes, the only compressed CE animations
    /// in the MCC corpus) stores its blobs little-endian even though the
    /// structured tag fields stay big-endian. Auto-detected (see
    /// [`detect_endian`]).
    endian: Endian,
    rotation_mask: u64,
    translation_mask: u64,
    scale_mask: u64,
    default_data: &'a [u8],
    frame_data: &'a [u8],
    frame_info: &'a [u8],
}

/// All animations in a CE `model_animations` tag.
pub struct CeAnimations<'a> {
    animations: Vec<CeAnimation<'a>>,
}

impl<'a> CeAnimations<'a> {
    /// Walk the root `animations` block of a Halo CE `model_animations`
    /// tag. Returns an empty set when the tag has no `animations` block
    /// (not a CE antr, or genuinely empty).
    pub fn new(tag: &'a TagFile) -> Self {
        let root = tag.root();
        // The structured-field endianness the classic decoder resolved for
        // this tag (CE → big-endian). Uncompressed blobs follow it; the
        // compressed block can differ (see `detect_endian`).
        let Some(block) = root.field_path("animations").and_then(|f| f.as_block()) else {
            return Self { animations: Vec::new() };
        };
        let mut animations = Vec::with_capacity(block.len());
        for i in 0..block.len() {
            let Some(e) = block.element(i) else { continue };
            // Halo CE caps an animation at 64 nodes, and the per-node masks
            // below are 64-bit, so a larger count is a malformed tag that
            // would shift past the mask.
            let node_count = (e.read_int_any("node count").unwrap_or(0).max(0) as usize).min(64);
            let compressed = super::flag_set(&e, "flags", "compressed data");
            let compressed_offset = e.read_int_any("offset to compressed data").unwrap_or(0).max(0) as usize;
            let frame_data = e.field("frame data").and_then(|f| f.as_data()).unwrap_or(&[]);
            animations.push(CeAnimation {
                index: i,
                name: e.read_string("name").or_else(|| e.read_string_id("name")),
                animation_type: e.read_enum_name("type").map(OptionName::parse),
                frame_info_type: e.read_enum_name("frame info type").map(OptionName::parse),
                world_relative: super::flag_set(&e, "flags", "world relative"),
                frame_rate: if super::flag_set(&e, "flags", "25Hz (PAL)") { 25 } else { super::JMA_FRAME_RATE },
                frame_count: e.read_int_any("frame count").unwrap_or(0).max(0) as u16,
                loop_frame_index: e.read_int_any("loop frame index").unwrap_or(0).max(0) as u16,
                node_count,
                node_list_checksum: e.read_int_any("node list checksum").unwrap_or(0) as i32,
                frame_size: e.read_int_any("frame size").unwrap_or(0).max(0) as usize,
                compressed,
                compressed_offset,
                endian: detect_endian(tag.endian, compressed, frame_data, compressed_offset),
                rotation_mask: read_flag_mask(&e, "node rotation flag data"),
                translation_mask: read_flag_mask(&e, "node trans. flag data"),
                scale_mask: read_flag_mask(&e, "node scale flag data"),
                default_data: e.field("default data").and_then(|f| f.as_data()).unwrap_or(&[]),
                frame_data,
                frame_info: e.field("frame info").and_then(|f| f.as_data()).unwrap_or(&[]),
            });
        }
        Self { animations }
    }

    pub fn len(&self) -> usize { self.animations.len() }
    pub fn is_empty(&self) -> bool { self.animations.is_empty() }
    pub fn iter(&self) -> impl Iterator<Item = &CeAnimation<'a>> { self.animations.iter() }
    pub fn get(&self, i: usize) -> Option<&CeAnimation<'a>> { self.animations.get(i) }
    pub fn find(&self, name: &str) -> Option<&CeAnimation<'a>> {
        self.animations.iter().find(|a| a.name.as_deref() == Some(name))
    }
}

impl<'a> CeAnimation<'a> {
    /// The `type`, resolved by option name; absent or unrecognized is base.
    pub fn kind(&self) -> AnimationType {
        self.animation_type.as_ref().and_then(OptionName::known).unwrap_or_default()
    }

    /// The `frame info type`, resolved by option name; absent or
    /// unrecognized is [`MovementKind::None`].
    pub fn frame_info_kind(&self) -> MovementKind {
        self.frame_info_type.as_ref().and_then(OptionName::known).unwrap_or_default()
    }

    /// Decode into the shared [`AnimationClip`]. Static-flagged components
    /// populate `static_tracks` (one frame); animated-flagged components
    /// populate `animated_tracks` (`frame_count` frames). Both are packed
    /// in node order so the `node_flags` popcount indexing in
    /// [`AnimationClip::pose`](super::AnimationClip::pose) resolves each
    /// bone's component to the right track slot.
    pub fn decode(&self) -> AnimationClip {
        if self.compressed {
            return self.decode_compressed();
        }
        self.decode_uncompressed()
    }

    fn node_flags(&self) -> NodeFlags {
        // Animated = flag set; static = flag clear (over [0, node_count)).
        let full = if self.node_count >= 64 { u64::MAX } else { (1u64 << self.node_count) - 1 };
        let mk = |m: u64| (BitArray::from_u64(m & full), BitArray::from_u64(!m & full));
        let (ar, sr) = mk(self.rotation_mask);
        let (at, st) = mk(self.translation_mask);
        let (asc, ssc) = mk(self.scale_mask);
        NodeFlags {
            static_rotation: sr, static_translation: st, static_scale: ssc,
            animated_rotation: ar, animated_translation: at, animated_scale: asc,
        }
    }

    fn decode_uncompressed(&self) -> AnimationClip {
        let frames = self.frame_count.max(1) as usize;
        let n_ar = (self.rotation_mask).count_ones() as usize;
        let n_at = (self.translation_mask).count_ones() as usize;
        let n_asc = (self.scale_mask).count_ones() as usize;

        // The blobs must hold what the masks say they do: the out-of-range
        // readers return zeros, so a short blob would decode to identity
        // rotations and zero translations and scales, reported as decoded.
        if let Err(reason) = self.check_uncompressed_lengths(frames) {
            return self.failed_clip(frames, reason);
        }

        // Static tracks: walk `default data` once, node-major, appending the
        // components whose flag is CLEAR (in rotation→translation→scale
        // order) — matching the engine's read order.
        let mut s_rot = Vec::new();
        let mut s_trn = Vec::new();
        let mut s_scl = Vec::new();
        let endian = self.endian;
        let mut off = 0usize;
        for node in 0..self.node_count {
            if !bit(self.rotation_mask, node) {
                s_rot.push(read_quat(self.default_data, &mut off, endian));
            }
            if !bit(self.translation_mask, node) {
                s_trn.push(read_point(self.default_data, &mut off, endian));
            }
            if !bit(self.scale_mask, node) {
                s_scl.push(read_f32(self.default_data, &mut off, endian));
            }
        }

        // Animated tracks: for each frame, walk that frame's `frame data`
        // slice node-major, appending the SET components. Pre-size so each
        // animated node accumulates one value per frame.
        let mut a_rot = vec![vec![RealQuaternion::IDENTITY; frames]; n_ar];
        let mut a_trn = vec![vec![RealPoint3d::default(); frames]; n_at];
        let mut a_scl = vec![vec![1.0f32; frames]; n_asc];
        for f in 0..frames {
            let mut off = f * self.frame_size;
            let (mut ri, mut ti, mut si) = (0usize, 0usize, 0usize);
            for node in 0..self.node_count {
                if bit(self.rotation_mask, node) {
                    let value = read_quat(self.frame_data, &mut off, endian);
                    if let Some(slot) = a_rot.get_mut(ri).and_then(|track| track.get_mut(f)) {
                        *slot = value;
                    }
                    ri += 1;
                }
                if bit(self.translation_mask, node) {
                    let value = read_point(self.frame_data, &mut off, endian);
                    if let Some(slot) = a_trn.get_mut(ti).and_then(|track| track.get_mut(f)) {
                        *slot = value;
                    }
                    ti += 1;
                }
                if bit(self.scale_mask, node) {
                    let value = read_f32(self.frame_data, &mut off, endian);
                    if let Some(slot) = a_scl.get_mut(si).and_then(|track| track.get_mut(f)) {
                        *slot = value;
                    }
                    si += 1;
                }
            }
        }

        let has_animated = n_ar + n_at + n_asc > 0;
        AnimationClip {
            frame_count: frames as u16,
            static_tracks: AnimationTracks {
                codec: Codec::UncompressedStatic, frame_count: 1,
                rotations: vec_of(s_rot), translations: vec_of(s_trn), scales: vec_of(s_scl),
            },
            animated_tracks: has_animated.then_some(AnimationTracks {
                codec: Codec::UncompressedAnimated, frame_count: frames as u16,
                rotations: a_rot, translations: a_trn, scales: a_scl,
            }),
            animated_status: if has_animated { AnimatedStreamStatus::Decoded } else { AnimatedStreamStatus::NoAnimatedStream },
            node_flags: Some(self.node_flags()),
            movement: self.movement(),
        }
    }

    /// Check an uncompressed animation's blobs against its node masks:
    /// `default data` holds every static component (rotation 8 bytes,
    /// translation 12, scale 4, per node whose flag is clear), each frame of
    /// `frame data` is at least as long as the animated components, and
    /// `frame data` holds every frame.
    fn check_uncompressed_lengths(&self, frames: usize) -> Result<(), String> {
        let node_bits = if self.node_count >= 64 { u64::MAX } else { (1u64 << self.node_count) - 1 };
        let size = |rotations: u64, translations: u64, scales: u64| {
            (rotations & node_bits).count_ones() as usize * 8
                + (translations & node_bits).count_ones() as usize * 12
                + (scales & node_bits).count_ones() as usize * 4
        };
        let static_bytes = size(!self.rotation_mask, !self.translation_mask, !self.scale_mask);
        let animated_bytes = size(self.rotation_mask, self.translation_mask, self.scale_mask);
        if self.default_data.len() < static_bytes {
            return Err(format!(
                "default data is {} bytes; its static components need {static_bytes}",
                self.default_data.len()
            ));
        }
        if animated_bytes == 0 {
            return Ok(());
        }
        if self.frame_size < animated_bytes {
            return Err(format!(
                "frame size is {}; each frame's animated components need {animated_bytes}",
                self.frame_size
            ));
        }
        let needed = (frames - 1) * self.frame_size + animated_bytes;
        if self.frame_data.len() < needed {
            return Err(format!(
                "frame data is {} bytes; {frames} frames of {} need {needed}",
                self.frame_data.len(),
                self.frame_size
            ));
        }
        Ok(())
    }

    /// A clip for an animation whose data did not decode: no tracks and no
    /// component flagged, so every bone holds its rest pose, and the reason
    /// in its status.
    fn failed_clip(&self, frames: usize, reason: String) -> AnimationClip {
        AnimationClip {
            frame_count: frames as u16,
            static_tracks: AnimationTracks {
                codec: Codec::UncompressedStatic, frame_count: 1,
                rotations: Vec::new(), translations: Vec::new(), scales: Vec::new(),
            },
            animated_tracks: None,
            animated_status: AnimatedStreamStatus::Failed(Codec::UncompressedAnimated, reason),
            node_flags: Some(NodeFlags {
                static_rotation: BitArray::default(),
                static_translation: BitArray::default(),
                static_scale: BitArray::default(),
                animated_rotation: BitArray::default(),
                animated_translation: BitArray::default(),
                animated_scale: BitArray::default(),
            }),
            movement: self.movement(),
        }
    }

    /// Per-frame root movement from the `frame info` blob (per-frame deltas,
    /// same local-space layout as gen3: dx,dy / dx,dy,dyaw / dx,dy,dz,dyaw).
    fn movement(&self) -> MovementData {
        let kind = self.frame_info_kind();
        let bpf = kind.bytes_per_frame();
        if bpf == 0 || self.frame_info.len() < bpf { return MovementData::default(); }
        let endian = self.endian;
        let frames = (self.frame_info.len() / bpf).min(self.frame_count.max(1) as usize);
        let mut out = Vec::with_capacity(frames);
        for f in 0..frames {
            let mut o = f * bpf;
            let dx = read_f32(self.frame_info, &mut o, endian);
            let dy = read_f32(self.frame_info, &mut o, endian);
            let (dz, rotation) = match kind {
                MovementKind::DxDyDyaw => {
                    let yaw = read_f32(self.frame_info, &mut o, endian);
                    (0.0, RealQuaternion::from_yaw(yaw))
                }
                MovementKind::DxDyDzDyaw => {
                    let dz = read_f32(self.frame_info, &mut o, endian);
                    let yaw = read_f32(self.frame_info, &mut o, endian);
                    (dz, RealQuaternion::from_yaw(yaw))
                }
                _ => (0.0, RealQuaternion::IDENTITY),
            };
            out.push(MovementFrame { dx, dy, dz, rotation });
        }
        MovementData { kind, frames: out }
    }

    /// Decode the keyframe-compressed block (`compressed data` flag set):
    /// 6-byte quaternions / real_point3d translations / f32 scales, each
    /// with a per-node `(keyframe_count | offset<<12)` header and an int16
    /// frame-index table, expanded to dense per-frame tracks interpolated
    /// between keyframes as the engine samples them: translations and
    /// scales lerp, rotations take a short-arc nlerp. A node with no
    /// keyframes for a component holds that component's per-node default
    /// value, as a one-frame static track. RE'd from
    /// `animation_get_keyframe_{rotation,translation,scale}` (CE runtime
    /// code linked into `haloce_mcc_tool.exe`: `sub_4E4D50`, `sub_4E50D0`,
    /// `sub_4E54A0`).
    fn decode_compressed(&self) -> AnimationClip {
        let frames = self.frame_count.max(1) as usize;
        let endian = self.endian;
        let blk = self.frame_data.get(self.compressed_offset..).unwrap_or(&[]);
        // Offset table (dwords): big- or little-endian per the detected
        // blob endianness — see module docs and `detect_endian`.
        let tbl = |i: usize| read_dword(blk, i * 4, endian) as usize;
        // Rotation: header at dword 11 + node; idx-table[0]; defaults[1]; quat-data[2].
        // Translation: header at byte tbl(3) + 4*node; idx[4]; defaults[5]; data[6].
        // Scale: header at byte tbl(7) + 4*node; idx[8]; defaults[9]; data[10].
        // A component is *present* for a node only when its computed reads
        // land inside the block; absent components stay unflagged so
        // `pose()` falls back to the render_model / skeleton rest pose.
        let n = self.node_count;

        let mut rot = ComponentTracks::default();
        let mut trn = ComponentTracks::default();
        let mut scl = ComponentTracks::default();

        for node in 0..n {
            // Rotation.
            let hdr = read_dword(blk, (11 + node) * 4, endian);
            let (kf, ko) = ((hdr & 0xFFF) as usize, (hdr >> 12) as usize);
            let keys = KeyTrack {
                kf,
                index_off: tbl(0) + 2 * ko,
                value_off: tbl(2) + 6 * ko,
                default_off: tbl(1) + 6 * node,
                stride: 6,
            };
            let track = decode_keyframe_track(blk, keys, frames, endian, |b, o| read_quat6(b, o, endian), nlerp_or_identity);
            rot.push(node, track);
            // Translation.
            let hdr = read_dword(blk, tbl(3) + 4 * node, endian);
            let (kf, ko) = ((hdr & 0xFFF) as usize, (hdr >> 12) as usize);
            let keys = KeyTrack {
                kf,
                index_off: tbl(4) + 2 * ko,
                value_off: tbl(6) + 12 * ko,
                default_off: tbl(5) + 12 * node,
                stride: 12,
            };
            let track = decode_keyframe_track(blk, keys, frames, endian, |b, o| read_point(b, &mut { o }, endian), lerp_point);
            trn.push(node, track);
            // Scale.
            let hdr = read_dword(blk, tbl(7) + 4 * node, endian);
            let (kf, ko) = ((hdr & 0xFFF) as usize, (hdr >> 12) as usize);
            let keys = KeyTrack {
                kf,
                index_off: tbl(8) + 2 * ko,
                value_off: tbl(10) + 4 * ko,
                default_off: tbl(9) + 4 * node,
                stride: 4,
            };
            let track = decode_keyframe_track(blk, keys, frames, endian, |b, o| read_f32(b, &mut { o }, endian), |a: f32, b: f32, t: f32| {
                (1.0 - t) * a + t * b
            });
            scl.push(node, track);
        }

        AnimationClip {
            frame_count: frames as u16,
            static_tracks: AnimationTracks {
                codec: Codec::UncompressedStatic, frame_count: 1,
                rotations: vec_of(rot.held), translations: vec_of(trn.held), scales: vec_of(scl.held),
            },
            animated_tracks: Some(AnimationTracks {
                codec: Codec::UncompressedAnimated, frame_count: frames as u16,
                rotations: rot.keyed, translations: trn.keyed, scales: scl.keyed,
            }),
            animated_status: AnimatedStreamStatus::Decoded,
            node_flags: Some(NodeFlags {
                static_rotation: BitArray::from_u64(rot.held_mask),
                static_translation: BitArray::from_u64(trn.held_mask),
                static_scale: BitArray::from_u64(scl.held_mask),
                animated_rotation: BitArray::from_u64(rot.keyed_mask),
                animated_translation: BitArray::from_u64(trn.keyed_mask),
                animated_scale: BitArray::from_u64(scl.keyed_mask),
            }),
            movement: self.movement(),
        }
    }
}

/// One component's tracks across the nodes of a compressed animation,
/// packed in node order with their node masks, as [`AnimationClip`]
/// indexes them.
struct ComponentTracks<T> {
    /// Per-frame tracks of the nodes that have keyframes.
    keyed: Vec<Vec<T>>,
    keyed_mask: u64,
    /// The default value of the nodes with no keyframes.
    held: Vec<T>,
    held_mask: u64,
}

impl<T> Default for ComponentTracks<T> {
    fn default() -> Self {
        Self { keyed: Vec::new(), keyed_mask: 0, held: Vec::new(), held_mask: 0 }
    }
}

impl<T> ComponentTracks<T> {
    /// File `node`'s track; an absent one leaves both masks clear.
    fn push(&mut self, node: usize, track: Option<NodeTrack<T>>) {
        match track {
            Some(NodeTrack::Keyed(frames)) => {
                self.keyed.push(frames);
                self.keyed_mask |= 1 << node;
            }
            Some(NodeTrack::Held(value)) => {
                self.held.push(value);
                self.held_mask |= 1 << node;
            }
            None => {}
        }
    }
}

/// What one node's compressed component decodes to.
#[derive(Debug, PartialEq)]
enum NodeTrack<T> {
    /// A value per frame, from the node's keyframes.
    Keyed(Vec<T>),
    /// No keyframes: the node's entry in the component's default array,
    /// which the engine returns for every frame.
    Held(T),
}

/// Where one node's compressed keyframe track lies in the block: its
/// keyframe count, the int16 frame-index table, the keyframe value array,
/// the node's entry in the default array and the bytes per value.
#[derive(Debug, Clone, Copy)]
struct KeyTrack {
    kf: usize,
    index_off: usize,
    value_off: usize,
    default_off: usize,
    stride: usize,
}

/// The short-arc nlerp `sub_4C3E10` blends two keyframe rotations with:
/// `b`'s weight negated when the two lie in opposite hemispheres, the sum
/// normalised, and identity when it has no length.
fn nlerp_or_identity(a: RealQuaternion, b: RealQuaternion, t: f32) -> RealQuaternion {
    let q = a.nlerp(b, t);
    if q.length_squared() <= 0.0 { RealQuaternion::IDENTITY } else { q }
}

/// `(1 - t) * a + t * b` per component, as the engine blends translations.
fn lerp_point(a: RealPoint3d, b: RealPoint3d, t: f32) -> RealPoint3d {
    RealPoint3d {
        x: (1.0 - t) * a.x + t * b.x,
        y: (1.0 - t) * a.y + t * b.y,
        z: (1.0 - t) * a.z + t * b.z,
    }
}

/// Decode one node's compressed component, or `None` when it is absent
/// (computed offsets fall outside the block), which leaves `pose()` on the
/// render_model / skeleton rest pose.
///
/// As `animation_get_keyframe_*` samples it, with keys `k[0..kf]` and an
/// integer frame `f`:
/// - no keyframes: the node's default value;
/// - `f < k[0]`: blend from the default value (at frame 0) to key 0 (at
///   `k[0]`), `t = f / k[0]`;
/// - `f >= k[kf - 1]`: the last key;
/// - otherwise `k[i] <= f < k[i + 1]`, `t = (f - k[i]) / (k[i + 1] - k[i])`
///   in `f32`, and exactly key `i` when `t` is 0.
fn decode_keyframe_track<T: Copy>(
    blk: &[u8],
    keys: KeyTrack,
    frames: usize,
    endian: Endian,
    read: impl Fn(&[u8], usize) -> T,
    blend: impl Fn(T, T, f32) -> T,
) -> Option<NodeTrack<T>> {
    let KeyTrack { kf, index_off, value_off, default_off, stride } = keys;
    let default = (default_off + stride <= blk.len()).then(|| read(blk, default_off));
    if kf == 0 {
        return default.map(NodeTrack::Held);
    }
    // A count past the frame count, or an index table or value array that
    // runs off the block, is not a track this block holds.
    if kf > frames || index_off + 2 * kf > blk.len() || value_off + stride * kf > blk.len() {
        return None;
    }
    let key_index = |k: usize| u16e(blk, index_off + 2 * k, endian) as usize;
    let key_val = |k: usize| read(blk, value_off + stride * k);
    let first = key_index(0);
    let last = key_index(kf - 1);
    let mut out = Vec::with_capacity(frames);
    // Frames only move forward, so the key reached for one frame is where
    // the search for the next starts.
    let mut i = 0;
    for f in 0..frames {
        let value = if f < first {
            // Before the first key the engine blends in from the default
            // value; without one in the block, the first key holds.
            match default {
                Some(start) => blend(start, key_val(0), f as f32 / first as f32),
                None => key_val(0),
            }
        } else if f >= last {
            key_val(kf - 1)
        } else {
            while i + 1 < kf && key_index(i + 1) <= f {
                i += 1;
            }
            let (from, to) = (key_index(i), key_index(i + 1));
            let t = (f - from) as f32 / (to - from) as f32;
            if t == 0.0 { key_val(i) } else { blend(key_val(i), key_val(i + 1), t) }
        };
        out.push(value);
    }
    Some(NodeTrack::Keyed(out))
}

/// Read a CE flag array's two `long_integer`s (low dword = nodes 0–31,
/// high dword = nodes 32–63) into a 64-bit mask.
fn read_flag_mask(elem: &crate::api::TagStruct<'_>, name: &str) -> u64 {
    let Some(words) = elem.field(name).and_then(|f| f.as_array()) else { return 0 };
    let word = |i: usize| -> u64 {
        words.element(i)
            .and_then(|w| w.fields().next()?.value())
            .as_ref().and_then(super::int_value)
            .map_or(0, |v| v as u32 as u64)
    };
    word(0) | (word(1) << 32)
}

#[inline]
fn bit(mask: u64, node: usize) -> bool { node < 64 && (mask >> node) & 1 == 1 }

/// Wrap a single static track value-set into the `[node][frame]` shape with
/// one frame each (so `pick_*` indexes `[node][0]`).
fn vec_of<T>(v: Vec<T>) -> Vec<Vec<T>> { v.into_iter().map(|x| vec![x]).collect() }

/// Decide whether an animation's raw blobs are big-endian. Uncompressed
/// blobs follow the tag's structured endianness (`tag`; CE → BE). For a
/// compressed animation the block can disagree: the only compressed CE
/// animations in the MCC corpus are PC-authored Digsite content whose
/// compressed block is little-endian even though the tag is big-endian. We
/// bounds-check the other order's reading of the offset table's first three
/// entries (rotation index-table / default / quat-data bases, which must
/// all fall inside the block); if that reading is in range, the block uses
/// the opposite endianness, otherwise it follows the tag.
fn detect_endian(tag: Endian, compressed: bool, frame_data: &[u8], compressed_offset: usize) -> Endian {
    if !compressed {
        return tag;
    }
    let blk = frame_data.get(compressed_offset..).unwrap_or(&[]);
    let n = blk.len();
    if n < 12 {
        return tag;
    }
    let other = match tag {
        Endian::Be => Endian::Le,
        Endian::Le => Endian::Be,
    };
    let off = |i: usize| read_dword(blk, i * 4, other) as usize;
    let other_in_bounds = off(0) < n && off(1) < n && off(2) < n;
    if other_in_bounds { other } else { tag }
}

// --- endian-parametric blob readers ---

fn read_quat(b: &[u8], off: &mut usize, endian: Endian) -> RealQuaternion {
    let q = RealQuaternion {
        i: i16e(b, *off, endian) as f32 * ROT_SCALE,
        j: i16e(b, *off + 2, endian) as f32 * ROT_SCALE,
        k: i16e(b, *off + 4, endian) as f32 * ROT_SCALE,
        w: i16e(b, *off + 6, endian) as f32 * ROT_SCALE,
    };
    *off += 8;
    if q.length() <= 1e-6 { RealQuaternion::IDENTITY } else { q.normalized() }
}

fn read_point(b: &[u8], off: &mut usize, endian: Endian) -> RealPoint3d {
    let p = RealPoint3d {
        x: f32e(b, *off, endian), y: f32e(b, *off + 4, endian), z: f32e(b, *off + 8, endian),
    };
    *off += 12;
    p
}

fn read_f32(b: &[u8], off: &mut usize, endian: Endian) -> f32 {
    let v = f32e(b, *off, endian);
    *off += 4;
    v
}

/// 6-byte compressed quaternion (`quaternion_decompress_6byte`): 4×12-bit
/// signed components packed into three 16-bit words, scaled by `ROT_SCALE`.
/// `o` is a byte offset (not advanced).
fn read_quat6(b: &[u8], o: usize, endian: Endian) -> RealQuaternion {
    let iiij = u16e(b, o, endian) as u32;
    let jjkk = u16e(b, o + 2, endian) as u32;
    let kwww = u16e(b, o + 4, endian) as u32;
    // Reassemble the four 12-bit components from the packed words, mirroring
    // the engine's bit layout: i = top 12 of iiij; j = low 4 of iiij + top 8
    // of jjkk; k = low 8 of jjkk + top 4 of kwww; w = low 12 of kwww.
    let sx = |v: u32| {
        let v = v & 0xFFF;
        (if v & 0x800 != 0 { (v | 0xFFFFF000) as i32 } else { v as i32 }) as f32
    };
    let i = sx(iiij >> 4);
    let j = sx(((iiij & 0xF) << 8) | (jjkk >> 8));
    let k = sx(((jjkk & 0xFF) << 4) | (kwww >> 12));
    let w = sx(kwww & 0xFFF);
    // 12-bit components are scaled relative to a 15-bit range in the engine;
    // normalize defensively for export.
    let q = RealQuaternion { i: i * ROT_SCALE, j: j * ROT_SCALE, k: k * ROT_SCALE, w: w * ROT_SCALE };
    if q.length() <= 1e-6 { RealQuaternion::IDENTITY } else { q.normalized() }
}

// A read past the end of a blob is zero, as these blobs have always been
// read: a short blob decodes to a degenerate pose rather than an error.
#[inline] fn i16e(b: &[u8], o: usize, endian: Endian) -> i16 { i16_at(b, o, endian).unwrap_or(0) }
#[inline] fn u16e(b: &[u8], o: usize, endian: Endian) -> u16 { u16_at(b, o, endian).unwrap_or(0) }
#[inline] fn f32e(b: &[u8], o: usize, endian: Endian) -> f32 { f32_at(b, o, endian).unwrap_or(0.0) }
#[inline] fn read_dword(b: &[u8], o: usize, endian: Endian) -> u32 { u32_at(b, o, endian).unwrap_or(0) }

#[cfg(test)]
mod tests {
    use super::*;

    fn lerp_f32(a: f32, b: f32, t: f32) -> f32 { (1.0 - t) * a + t * b }

    /// A one-node uncompressed animation over `frames` frames whose
    /// rotation is animated and translation and scale static.
    fn one_node_animation<'a>(frames: u16, default_data: &'a [u8], frame_data: &'a [u8]) -> CeAnimation<'a> {
        CeAnimation {
            index: 0,
            name: None,
            animation_type: None,
            frame_info_type: None,
            world_relative: false,
            frame_rate: crate::animation::JMA_FRAME_RATE,
            frame_count: frames,
            loop_frame_index: 0,
            node_count: 1,
            node_list_checksum: 0,
            frame_size: 8,
            compressed: false,
            compressed_offset: 0,
            endian: Endian::Le,
            rotation_mask: 1,
            translation_mask: 0,
            scale_mask: 0,
            default_data,
            frame_data,
            frame_info: &[],
        }
    }

    /// Frame data shorter than its frames need is a failed decode with the
    /// reason, not origin transforms reported as decoded.
    #[test]
    fn a_truncated_uncompressed_animation_fails_rather_than_decoding_zeros() {
        let defaults = [0u8; 16];
        let clip = one_node_animation(2, &defaults, &[0u8; 8]).decode();
        assert!(matches!(clip.animated_status, AnimatedStreamStatus::Failed(..)), "{:?}", clip.animated_status);
        assert!(clip.animated_tracks.is_none());
        // Short default data fails the same way.
        let clip = one_node_animation(2, &defaults[..12], &[0u8; 16]).decode();
        assert!(matches!(clip.animated_status, AnimatedStreamStatus::Failed(..)));
        // Whole blobs decode.
        let clip = one_node_animation(2, &defaults, &[0u8; 16]).decode();
        assert!(matches!(clip.animated_status, AnimatedStreamStatus::Decoded));
    }

    /// A block of `keys` (int16 frame indices), then their f32 values, then
    /// one f32 default value; and where each part starts.
    fn scalar_block(keys: &[u16], values: &[f32], default: f32) -> (Vec<u8>, KeyTrack) {
        let mut blk = Vec::new();
        for key in keys {
            blk.extend_from_slice(&key.to_le_bytes());
        }
        let value_off = blk.len();
        for value in values {
            blk.extend_from_slice(&value.to_le_bytes());
        }
        let default_off = blk.len();
        blk.extend_from_slice(&default.to_le_bytes());
        let keys = KeyTrack { kf: keys.len(), index_off: 0, value_off, default_off, stride: 4 };
        (blk, keys)
    }

    /// Between keys a frame is blended, not held, and the search carries
    /// forward across frames; from the last key on, the last key holds.
    #[test]
    fn a_keyframe_track_interpolates_between_keys() {
        let (blk, keys) = scalar_block(&[0, 2, 4], &[10.0, 20.0, 40.0], 0.0);
        let track = decode_keyframe_track(&blk, keys, 5, Endian::Le, |b, o| read_f32(b, &mut { o }, Endian::Le), lerp_f32);
        assert_eq!(track, Some(NodeTrack::Keyed(vec![10.0, 15.0, 20.0, 30.0, 40.0])));
    }

    /// Frames before the first key blend in from the node's default value,
    /// as the engine pairs the default (at frame 0) with key 0.
    #[test]
    fn frames_before_the_first_key_blend_from_the_default_value() {
        let (blk, keys) = scalar_block(&[2, 3], &[8.0, 9.0], 4.0);
        let track = decode_keyframe_track(&blk, keys, 4, Endian::Le, |b, o| read_f32(b, &mut { o }, Endian::Le), lerp_f32);
        assert_eq!(track, Some(NodeTrack::Keyed(vec![4.0, 6.0, 8.0, 9.0])));
    }

    /// A node with no keyframes holds its default value, not the rest pose.
    #[test]
    fn a_node_with_no_keyframes_holds_its_default_value() {
        let (blk, mut keys) = scalar_block(&[], &[], 2.5);
        keys.kf = 0;
        let track = decode_keyframe_track(&blk, keys, 4, Endian::Le, |b, o| read_f32(b, &mut { o }, Endian::Le), lerp_f32);
        assert_eq!(track, Some(NodeTrack::Held(2.5)));
        // A default past the block is absent, which falls back to the rest pose.
        keys.default_off = blk.len();
        let track = decode_keyframe_track(&blk, keys, 4, Endian::Le, |b, o| read_f32(b, &mut { o }, Endian::Le), lerp_f32);
        assert_eq!(track, None);
    }

    /// Rotations blend by short-arc nlerp: a key in the opposite hemisphere
    /// is approached the short way, and the result is unit length.
    #[test]
    fn keyframe_rotations_blend_the_short_way_round() {
        let a = RealQuaternion::IDENTITY;
        let b = RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: -1.0 };
        // The same rotation stored negated: halfway is still identity.
        let q = nlerp_or_identity(a, b, 0.5);
        assert!((q.w - 1.0).abs() < 1e-6, "{q:?}");
        let c = RealQuaternion { i: 1.0, j: 0.0, k: 0.0, w: 0.0 };
        let q = nlerp_or_identity(a, c, 0.5);
        assert!((q.length() - 1.0).abs() < 1e-6);
        assert!((q.i - q.w).abs() < 1e-6, "{q:?}");
    }

    #[test]
    fn quat6_identity_packs_to_unit() {
        // w component = 0x7FF (max positive 12-bit), i=j=k=0 → identity-ish
        // after normalize. Packed big-endian: iiij=0, jjkk=0, kwww=0x07FF.
        let bytes = [0x00, 0x00, 0x00, 0x00, 0x07, 0xFF];
        let q = read_quat6(&bytes, 0, Endian::Be);
        assert!((q.length() - 1.0).abs() < 1e-5);
        // w dominates → real part near 1.
        assert!(q.w.abs() > 0.99, "w={}", q.w);
        assert!(q.i.abs() < 1e-3 && q.j.abs() < 1e-3 && q.k.abs() < 1e-3);
    }

    #[test]
    fn quat6_component_extraction() {
        // i occupies the top 12 bits of word0. Set word0 = 0x7FF0 → i = 0x7FF
        // (max), all others 0. After normalize, i ≈ 1.0.
        let bytes = [0x7F, 0xF0, 0x00, 0x00, 0x00, 0x00];
        let q = read_quat6(&bytes, 0, Endian::Be);
        assert!(q.i.abs() > 0.99, "i={}", q.i);
        assert!(q.j.abs() < 1e-3 && q.k.abs() < 1e-3 && q.w.abs() < 1e-3);
    }

    #[test]
    fn quat6_little_endian_matches_byteswapped_big_endian() {
        // The same logical words read LE from swapped bytes equal BE.
        let be = [0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC];
        let le = [0x34, 0x12, 0x78, 0x56, 0xBC, 0x9A];
        let qb = read_quat6(&be, 0, Endian::Be);
        let ql = read_quat6(&le, 0, Endian::Le);
        assert!((qb.i - ql.i).abs() < 1e-6 && (qb.w - ql.w).abs() < 1e-6);
    }

    #[test]
    fn uncompressed_node_state_is_24_bytes() {
        // rotation 4×i16 (8) + translation 3×f32 (12) + scale f32 (4) = 24.
        // Build one static node: identity rot, translation (1,2,3), scale 1.
        let mut b = Vec::new();
        // rotation: i=j=k=0, w=32767 (≈1.0)
        b.extend_from_slice(&0i16.to_be_bytes());
        b.extend_from_slice(&0i16.to_be_bytes());
        b.extend_from_slice(&0i16.to_be_bytes());
        b.extend_from_slice(&32767i16.to_be_bytes());
        b.extend_from_slice(&1.0f32.to_be_bytes());
        b.extend_from_slice(&2.0f32.to_be_bytes());
        b.extend_from_slice(&3.0f32.to_be_bytes());
        b.extend_from_slice(&1.0f32.to_be_bytes());
        assert_eq!(b.len(), 24);
        let mut off = 0;
        let q = read_quat(&b, &mut off, Endian::Be);
        assert!((q.w - 1.0).abs() < 1e-3);
        assert_eq!(off, 8);
        let p = read_point(&b, &mut off, Endian::Be);
        assert_eq!((p.x, p.y, p.z), (1.0, 2.0, 3.0));
        assert_eq!(off, 20);
        let s = read_f32(&b, &mut off, Endian::Be);
        assert_eq!(s, 1.0);
        assert_eq!(off, 24);
    }

    #[test]
    fn detect_be_uncompressed_follows_tag() {
        assert!(detect_endian(Endian::Be, false, &[], 0) == Endian::Be);
        assert!(detect_endian(Endian::Le, false, &[], 0) == Endian::Le);
    }

    #[test]
    fn detect_be_compressed_picks_in_bounds_table() {
        // A 64-byte block whose first three offset-table dwords are small
        // when read little-endian (in bounds) but huge as big-endian.
        let mut blk = vec![0u8; 64];
        for (i, v) in [8u32, 16, 24].iter().enumerate() {
            blk[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        // tag is big-endian; LE reading is in bounds → block is little-endian.
        assert!(detect_endian(Endian::Be, true, &blk, 0) == Endian::Le);
    }

    /// The disagreeing case: offsets small in the tag's own order and huge
    /// the other way keep the tag's order, so a detector that always
    /// answered the other order for compressed blocks fails. A block too short
    /// for the table keeps it too.
    #[test]
    fn detect_be_compressed_keeps_the_tag_order_when_only_it_is_in_bounds() {
        let mut blk = vec![0u8; 64];
        for (i, v) in [8u32, 16, 44].iter().enumerate() {
            blk[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
        }
        assert!(detect_endian(Endian::Be, true, &blk, 0) == Endian::Be);
        let mut blk = vec![0u8; 64];
        for (i, v) in [8u32, 16, 44].iter().enumerate() {
            blk[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        assert!(detect_endian(Endian::Le, true, &blk, 0) == Endian::Le);
        assert!(detect_endian(Endian::Be, true, &[0u8; 8], 0) == Endian::Be);
        assert!(detect_endian(Endian::Le, true, &[0u8; 8], 0) == Endian::Le);
    }

    /// All four 12-bit components distinct and non-zero, j and k spanning
    /// two words each, so a wrong split of either shows in the ratios
    /// (normalising keeps them).
    #[test]
    fn quat6_reads_every_component_from_its_own_bits() {
        let (i, j, k, w) = (0x123u16, 0x345u16, 0x567u16, 0x789u16);
        let iiij = (i << 4) | (j >> 8);
        let jjkk = ((j & 0xFF) << 8) | (k >> 4);
        let kwww = ((k & 0xF) << 12) | w;
        let mut bytes = Vec::new();
        for word in [iiij, jjkk, kwww] {
            bytes.extend_from_slice(&word.to_be_bytes());
        }
        assert_eq!(bytes, [0x12, 0x33, 0x45, 0x56, 0x77, 0x89]);
        let q = read_quat6(&bytes, 0, Endian::Be);
        let ratio = |a: f32, b: u16| (a / q.i - f32::from(b) / f32::from(i)).abs() < 1e-4;
        assert!(ratio(q.j, j), "j/i: {q:?}");
        assert!(ratio(q.k, k), "k/i: {q:?}");
        assert!(ratio(q.w, w), "w/i: {q:?}");
    }
}
