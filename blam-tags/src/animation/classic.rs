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
//! What plays when is one block per kind of object, `UNITS` with seats and
//! weapons, `VEHICLES`, `DEVICES` and so on, each a list of clips whose places
//! have a fixed meaning. `read_graph` brings them into the later games' form,
//! [`ModelAnimationGraph`].
//!
//! Layout RE'd from the symbolated pre-release CE Anniversary X360 build
//! (`animation_get_node_orientations` @ 0x83796b48, `animation_get_frame_data`
//! @ 0x838186f0, `quaternion_decompress_6byte` @ 0x837959f0, the
//! `animation_get_keyframe_*` family).

use crate::tag_files::single_tag_file::TagFile;
use crate::io::Endian;
use crate::io::slice::{f32_at, i16_at, u16_at, u32_at};
use crate::math::{RealPoint3d, RealQuaternion};
use crate::tag_files::tag_fields::TagFieldType;
use crate::tag_files::tag_groups::{TagBlock, TagField, TagStruct};

use super::graph::{
    block_of, link, optional_index, overlay_by, read_skeleton, running_sums, screen_bounds, stored_chains, AnimationId,
    ClipData, GraphAction, GraphBlendScreen, GraphClip, GraphDamage, GraphMarkerIk, GraphMode, GraphSet,
    GraphSuspension, GraphWeaponClass, GraphWeaponType, ModelAnimationGraph, SharedStatic, SharedStaticPart, StoredClip,
};
use super::{
    dequantize_i16, AnimatedStreamStatus, AnimationClip, AnimationError, AnimationTracks, AnimationType, BitArray, Codec,
    MovementData, MovementFrame, MovementKind, NodeFlags, OptionName,
};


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
    /// Whether the blobs hold each rotation's conjugate: a Speartest tag keeps
    /// them as its model's nodes and the JMA do.
    conjugated: bool,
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
        let mut animations = Self::read(tag.root(), tag.endian);
        if tag.speartest_name().is_some() {
            animations.read_speartest_flags(tag.root());
        }
        animations
    }

    /// What a Speartest `antr` holds otherwise: one `node flag data` array for
    /// the three components, four words (128 nodes) each, translation first;
    /// and conjugated rotations. Everything else is Halo CE's uncompressed
    /// form (`toolbeta.exe` 0x403850).
    fn read_speartest_flags(&mut self, root: TagStruct<'a>) {
        let Some(block) = root.field("animations").and_then(|field| field.as_block()) else { return };
        for (animation, element) in self.animations.iter_mut().zip(block.iter()) {
            animation.conjugated = true;
            animation.translation_mask = read_flag_words(&element, "node flag data", 0);
            animation.rotation_mask = read_flag_words(&element, "node flag data", 4);
            animation.scale_mask = read_flag_words(&element, "node flag data", 8);
        }
    }

    /// `endian`: the structured-field endianness the classic decoder resolved
    /// for this tag (CE → big-endian). Uncompressed blobs follow it; the
    /// compressed block can differ (see `detect_endian`).
    fn read(root: TagStruct<'a>, endian: Endian) -> Self {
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
                endian: detect_endian(endian, compressed, frame_data, compressed_offset),
                conjugated: false,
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
        let read_quat = |data: &[u8], off: &mut usize, endian| {
            let rotation = read_quat(data, off, endian);
            if self.conjugated { rotation.conjugate() } else { rotation }
        };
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
            object_space_offsets: None,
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
            object_space_offsets: None,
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
            object_space_offsets: None,
        }
    }
}

// =============================================================================
// The graph
// =============================================================================

/// What decoding a clip of a [`ModelAnimationGraph`] needs besides its `frame
/// data`.
#[derive(Debug, Clone)]
pub(super) struct ClassicClip {
    frame_count: u16,
    node_count: usize,
    frame_size: usize,
    compressed: bool,
    compressed_offset: usize,
    rotation_mask: u64,
    translation_mask: u64,
    scale_mask: u64,
    /// `None`: a skim passed it over.
    pub(super) default_data: Option<Box<[u8]>>,
    pub(super) frame_info: Option<Box<[u8]>>,
}

impl ClassicClip {
    fn read(animation: &CeAnimation<'_>, element: &TagStruct<'_>) -> Self {
        let masks = [animation.rotation_mask, animation.translation_mask, animation.scale_mask];
        Self {
            frame_count: animation.frame_count,
            node_count: animation.node_count,
            frame_size: frame_size(animation.node_count, masks),
            compressed: animation.compressed,
            compressed_offset: animation.compressed_offset,
            rotation_mask: animation.rotation_mask,
            translation_mask: animation.translation_mask,
            scale_mask: animation.scale_mask,
            default_data: held_bytes(element.field("default data")),
            frame_info: held_bytes(element.field("frame info")),
        }
    }

    /// [`CeAnimation::decode`] of `bytes`, the clip's `frame data`.
    pub(super) fn decode(&self, movement: MovementKind, bytes: &[u8]) -> Result<AnimationClip, AnimationError> {
        let (Some(default_data), Some(frame_info)) = (&self.default_data, &self.frame_info) else {
            return Err(AnimationError::ClassicDataNotRead);
        };
        let animation = CeAnimation {
            index: 0,
            name: None,
            animation_type: None,
            frame_info_type: Some(OptionName::Known(movement)),
            world_relative: false,
            frame_rate: super::JMA_FRAME_RATE,
            frame_count: self.frame_count,
            loop_frame_index: 0,
            node_count: self.node_count,
            node_list_checksum: 0,
            conjugated: false,
            frame_size: self.frame_size,
            compressed: self.compressed,
            compressed_offset: self.compressed_offset,
            endian: detect_endian(TAG_ENDIAN, self.compressed, bytes, self.compressed_offset),
            rotation_mask: self.rotation_mask,
            translation_mask: self.translation_mask,
            scale_mask: self.scale_mask,
            default_data,
            frame_data: bytes,
            frame_info,
        };
        Ok(animation.decode())
    }
}

/// The byte order of the tags of Halo CE.
const TAG_ENDIAN: Endian = Endian::Be;

/// The bytes of one frame, which the load step works out from the node flags
/// and writes over the stored `frame size` (`0x5A1B40`): 8 for a rotation, 12
/// for a translation, 4 for a scale.
fn frame_size(node_count: usize, [rotations, translations, scales]: [u64; 3]) -> usize {
    let nodes = if node_count >= 64 { u64::MAX } else { (1u64 << node_count) - 1 };
    let count = |mask: u64| (mask & nodes).count_ones() as usize;
    count(rotations) * 8 + count(translations) * 12 + count(scales) * 4
}

/// The bytes of a data field, `None` where a skim passed them over.
fn held_bytes(field: Option<TagField<'_>>) -> Option<Box<[u8]>> {
    let Some(field) = field else { return Some(Box::default()) };
    let bytes = field.as_data().unwrap_or_default();
    let passed_over = bytes.is_empty() && field.data_at().is_some();
    (!passed_over).then(|| bytes.into())
}

/// The slots of `UNITS/animations`, by place (tool `0x4A34D0`).
const UNIT_SLOTS: [&str; 30] = [
    "airborne-dead", "landing-dead", "acc-front-back", "acc-left-right", "acc-up-down", "push", "twist", "enter", "exit",
    "look", "talk", "emotions", "unused", "user0", "user1", "user2", "user3", "user4", "user5", "user6", "user7", "user8",
    "user9", "flying-front", "flying-back", "flying-left", "flying-right", "opening", "closing", "hovering",
];

/// The slots of `UNITS/weapons/animations` (tool `0x4A3510`).
const WEAPON_CLASS_SLOTS: [&str; 55] = [
    "idle", "gesture", "turn-left", "turn-right", "dive-front", "dive-back", "dive-left", "dive-right", "move-front",
    "move-back", "move-left", "move-right", "slide-front", "slide-back", "slide-left", "slide-right", "airborne",
    "land-soft", "land-hard", "unused", "throw-grenade", "disarm", "drop", "ready", "put-away", "aim-still", "aim-move",
    "surprise-front", "surprise-back", "berserk", "evade-left", "evade-right", "signal-move", "signal-attack", "warn",
    "stunned-front", "stunned-back", "stunned-left", "stunned-right", "melee", "celebrate", "panic", "melee-airborne",
    "flaming", "resurrect-front", "resurrect-back", "melee-continuous", "feeding", "leap-start", "leap-airborne",
    "leap-melee", "zapping", "unused", "unused", "unused",
];

/// The slots of `UNITS/weapons/weapon types/animations` (tool `0x4A3550`).
const WEAPON_TYPE_SLOTS: [&str; 10] = [
    "reload-1", "reload-2", "chamber-1", "chamber-2", "fire-1", "fire-2", "charged-1", "charged-2", "melee", "overheat",
];

/// The slots of `WEAPONS/animations` (tool `0x4A3410`).
const WEAPON_SLOTS: [&str; 11] = [
    "idle", "ready", "put-away", "reload-1", "reload-2", "chamber-1", "chamber-2", "charged-1", "charged-2", "fire-1",
    "fire-2",
];

/// The slots of `VEHICLES/animations` (tool `0x4A3490`).
const VEHICLE_SLOTS: [&str; 8] =
    ["steering", "roll", "throttle", "velocity", "braking", "ground-speed", "occupied", "unoccupied"];

/// The slots of `DEVICES/animations` (tool `0x4A3450`).
const DEVICE_SLOTS: [&str; 2] = ["position", "power"];

/// The slots of `FIRST PERSON WEAPONS/animations` (tool `0x4A3590`).
const FIRST_PERSON_SLOTS: [&str; 30] = [
    "idle", "posing", "fire-1", "moving", "overlays", "light-off", "light-on", "reload-empty", "reload-full",
    "overheated", "ready", "put-away", "overcharged", "melee", "fire-2", "overcharged-jitter", "throw-grenade",
    "ammunition", "misfire-1", "misfire-2", "throw-overheated", "overheating", "overheating-again", "enter", "exit-empty",
    "exit-full", "o-h-exit", "o-h-s-enter", "reload-empty-2", "reload-full-2",
];

/// The kinds of hit in `UNIT DAMAGE`, soft and hard ones. A clip's place is
/// `region + 11 x (direction + 4 x kind)`: the directions are front, left,
/// right and back; the regions gut, chest, head, then arm, hand, leg and foot
/// on the left and on the right. The names of the clips in the kit's graphs
/// say so.
const DAMAGE_KINDS: [&str; 4] = ["s-ping", "h-ping", "s-kill", "h-kill"];
const DAMAGE_DIRECTIONS: usize = 4;
const DAMAGE_REGIONS: usize = 11;

const ANY: &str = "any";

/// A Halo CE graph in the form of the later games:
///
/// - a seat of `UNITS` is a mode. Its weapons are the classes, a weapon's types
///   the types. What a seat or a weapon plays itself is under `any` below it;
/// - `WEAPONS`, `VEHICLES` and `DEVICES` are the mode `any`, and `FIRST PERSON
///   WEAPONS` is the mode `first_person`;
/// - a slot is an action, or an overlay where its clip is one. Slots without a
///   clip are left out;
/// - `UNIT DAMAGE` is the `damage` of the mode `any`.
pub(super) fn read_graph(root: TagStruct<'_>) -> Result<ModelAnimationGraph, AnimationError> {
    let block = root
        .field("animations")
        .and_then(|field| field.as_block())
        .ok_or(AnimationError::NotAnAnimationGraph)?;
    let (mut clips, shared_static) = read_clips(&block, &CeAnimations::read(root, TAG_ENDIAN));
    link_variations(&root, &mut clips);

    let mut slots = Slots { clips: &clips, screens: Vec::new() };
    let mut modes = block_of(&root, "UNITS", |seat| (seat_mode(seat, &slots), seat_screens(seat, &slots)));
    slots.screens = modes.iter_mut().flat_map(|(_, screens)| std::mem::take(screens)).collect();
    let mut modes: Vec<GraphMode> = modes.into_iter().map(|(mode, _)| mode).collect();

    let mut own = GraphSet { label: ANY.to_owned(), damage: unit_damage(&root), ..GraphSet::default() };
    for (block, names) in [
        ("WEAPONS", WEAPON_SLOTS.as_slice()),
        ("VEHICLES", VEHICLE_SLOTS.as_slice()),
        ("DEVICES", DEVICE_SLOTS.as_slice()),
    ] {
        for set in block_of(&root, block, |holder| slots.set(holder, names)) {
            own.actions.extend(set.actions);
            own.overlays.extend(set.overlays);
        }
    }
    let steering = block_of(&root, "VEHICLES", |vehicle| slots.screen(vehicle, &VEHICLE_SLOTS, "any:any:any", "steering"));
    slots.screens.extend(steering.into_iter().flatten());
    modes.extend(mode_of_one_set(ANY, own));
    let first_person = block_of(&root, "FIRST PERSON WEAPONS", |holder| slots.set(holder, &FIRST_PERSON_SLOTS));
    modes.extend(first_person.into_iter().filter_map(|set| mode_of_one_set("first_person", set)));

    let object_overlays = block_of(&root, "OBJECTS", |overlay| {
        let animation = slot_clip(overlay);
        let name = animation.local().and_then(|clip| clips.get(clip)).map(|clip| clip.name.clone());
        let function = overlay.read_enum_option("function").unwrap_or_default();
        overlay_by(overlay, name.unwrap_or_default(), animation, function)
    });
    let suspensions = block_of(&root, "VEHICLES", |vehicle| block_of(vehicle, "suspension animations", suspension));

    let blend_screens = slots.screens;
    name_blend_screens(&blend_screens, &mut clips);
    Ok(ModelAnimationGraph {
        nodes: read_skeleton(root),
        modes,
        clips,
        blend_screens,
        suspensions: suspensions.into_iter().flatten().collect(),
        object_overlays,
        shared_static,
        ..ModelAnimationGraph::default()
    })
}

/// The clips of `block`, in its order, and what a skim passed over of them.
fn read_clips(block: &TagBlock<'_>, animations: &CeAnimations<'_>) -> (Vec<GraphClip>, SharedStatic) {
    let mut shared_static = SharedStatic::default();
    let clips = block
        .iter()
        .zip(animations.iter())
        .enumerate()
        .map(|(index, (element, animation))| {
            let stored = ClassicClip::read(animation, &element);
            for (unread, field, part) in [
                (stored.default_data.is_none(), "default data", SharedStaticPart::ClassicDefaults(index)),
                (stored.frame_info.is_none(), "frame info", SharedStaticPart::ClassicMovement(index)),
            ] {
                if unread && let Some(at) = element.field(field).and_then(|field| field.data_at()) {
                    shared_static.unread.push((part, at));
                }
            }
            GraphClip {
                name: animation.name.clone().unwrap_or_default(),
                kind: animation.kind(),
                movement: animation.frame_info_kind(),
                frame_count: animation.frame_count,
                loop_frame: animation.loop_frame_index,
                world_relative: animation.world_relative,
                node_count: u8::try_from(animation.node_count).unwrap_or(0),
                node_list_checksum: animation.node_list_checksum,
                has_events: optional_index(&element, "sound").is_some(),
                data: ClipData::of(element.field("frame data")),
                stored: StoredClip::classic(stored),
                ..GraphClip::default()
            }
        })
        .collect();
    (clips, shared_static)
}

/// The aiming screens of a weapon of the 1999 tools' `unit animations`: the
/// first of its animations.
const SPEARTEST_AIMS: usize = 3;

/// The graph of the 1999 ("Speartest") tools in the form of [`read_graph`].
/// Each of its lists is a run of fields where Halo CE's is a block, and an
/// action has its field's name:
///
/// - a seat of `unit animations` is a mode with its `weapons`, and what the
///   seat plays itself is under `any`. The aiming screens of a weapon are its
///   overlays `stand`, `move` and `crouch`;
/// - `item animations` and `vehicle animations` are the mode `any`.
pub(super) fn read_speartest_graph(root: TagStruct<'_>) -> Result<ModelAnimationGraph, AnimationError> {
    let block = root
        .field("animations")
        .and_then(|field| field.as_block())
        .ok_or(AnimationError::NotAnAnimationGraph)?;
    let mut animations = CeAnimations::read(root, TAG_ENDIAN);
    animations.read_speartest_flags(root);
    let (mut clips, shared_static) = read_clips(&block, &animations);
    link_variations(&root, &mut clips);

    let any_class = |set: GraphSet| GraphWeaponClass {
        label: ANY.to_owned(),
        weapon_types: vec![type_of_one_set(ANY.to_owned(), set)],
        ..GraphWeaponClass::default()
    };
    let seats = block_of(&root, "unit animations", |seat| {
        let label = text(seat, "seat label");
        let weapons = block_of(seat, "weapons", |weapon| {
            let name = text(weapon, "name");
            let slots = speartest_slots(weapon, &clips);
            let aims = slots.iter().filter(|slot| slot.0 < SPEARTEST_AIMS).map(|(_, field, animation)| {
                let bounds = screen_bounds(format!("{label}:{name}:any:{field}"), weapon);
                GraphBlendScreen { animation: Some(*animation), ..bounds }
            });
            let aims: Vec<_> = aims.collect();
            let mut weapon_types = block_of(weapon, "weapon types", |kind| {
                type_of_one_set(text(kind, "label"), speartest_set(&clips, speartest_slots(kind, &clips)))
            });
            weapon_types.push(type_of_one_set(ANY.to_owned(), speartest_set(&clips, slots)));
            let class = GraphWeaponClass {
                label: name,
                weapon_types,
                hand_marker: text(weapon, "hand grip marker name"),
                grip_marker: text(weapon, "off hand grip marker name"),
                ..GraphWeaponClass::default()
            };
            (class, aims)
        });
        let (mut weapon_classes, aims): (Vec<_>, Vec<_>) = weapons.into_iter().unzip();
        weapon_classes.push(any_class(speartest_set(&clips, speartest_slots(seat, &clips))));
        (GraphMode { label, weapon_classes, ..GraphMode::default() }, aims)
    });
    let (mut modes, aims): (Vec<_>, Vec<_>) = seats.into_iter().unzip();
    let mut blend_screens: Vec<GraphBlendScreen> = aims.into_iter().flatten().flatten().collect();
    let own = ["item animations", "vehicle animations"].into_iter()
        .flat_map(|list| block_of(&root, list, |holder| speartest_slots(holder, &clips)))
        .flatten()
        .collect();
    modes.extend(mode_of_one_set(ANY, speartest_set(&clips, own)));
    for vehicle in root.field("vehicle animations").and_then(|field| field.as_block()).iter().flat_map(|vehicles| vehicles.iter()) {
        let steering = AnimationId { graph: -1, index: vehicle.read_block_index("steering") };
        if steering.local().is_some_and(|clip| clip < clips.len()) {
            blend_screens.push(GraphBlendScreen { animation: Some(steering), ..screen_bounds("any:any:any:steering".to_owned(), &vehicle) });
        }
    }
    let suspensions = block_of(&root, "vehicle animations", |vehicle| block_of(vehicle, "suspension animations", suspension));
    name_blend_screens(&blend_screens, &mut clips);
    Ok(ModelAnimationGraph {
        modes,
        clips,
        blend_screens,
        suspensions: suspensions.into_iter().flatten().collect(),
        shared_static,
        ..ModelAnimationGraph::default()
    })
}

/// The animations that `holder` names in fields of its own: the place of each
/// among them, its field's name and the clip. Those without a clip are left out.
/// By place, as a weapon has two called `crouch`.
fn speartest_slots(holder: &TagStruct<'_>, clips: &[GraphClip]) -> Vec<(usize, String, AnimationId)> {
    holder
        .fields()
        .filter(|field| field.field_type() == TagFieldType::ShortBlockIndex)
        .enumerate()
        .filter_map(|(place, field)| {
            let index = field.value().as_ref().and_then(super::int_value).and_then(|index| i16::try_from(index).ok())?;
            let animation = AnimationId { graph: -1, index };
            clips.get(animation.local()?)?;
            Some((place, field.name().to_owned(), animation))
        })
        .collect()
}

fn speartest_set(clips: &[GraphClip], slots: Vec<(usize, String, AnimationId)>) -> GraphSet {
    let mut set = GraphSet { label: ANY.to_owned(), ..GraphSet::default() };
    for (_, label, animation) in slots {
        let Some(clip) = animation.local().and_then(|clip| clips.get(clip)) else { continue };
        let slot = GraphAction { label, animation, ..GraphAction::default() };
        match clip.kind {
            AnimationType::Overlay => set.overlays.push(slot),
            AnimationType::Base | AnimationType::Replacement => set.actions.push(slot),
        }
    }
    set
}

/// Tells each clip which of `screens` it is, the first where it is several.
fn name_blend_screens(screens: &[GraphBlendScreen], clips: &mut [GraphClip]) {
    for (index, screen) in screens.iter().enumerate() {
        let clip = screen.animation.and_then(AnimationId::local).and_then(|clip| clips.get_mut(clip));
        if let Some(clip) = clip {
            clip.blend_screen = clip.blend_screen.or(u16::try_from(index).ok());
        }
    }
}

/// Join the chains of `next animation` as
/// `animation_graph_build_permutation_weights` does (`0x7D5BE0`): a clip's
/// share is its weight without its sign, or 1 where that is next to nothing. A
/// chain that comes back to itself is not one: its clips stand alone.
fn link_variations(root: &TagStruct<'_>, clips: &mut [GraphClip]) {
    let stored = block_of(root, "animations", |element| {
        let next = optional_index(element, "next animation").map(usize::from);
        (next, element.read_real("weight").unwrap_or(0.0))
    });
    apply_variations(&stored, clips);
}

fn apply_variations(stored: &[(Option<usize>, f32)], clips: &mut [GraphClip]) {
    let next: Vec<Option<usize>> = stored.iter().map(|&(next, _)| next).collect();
    for (chain, came_back) in stored_chains(&next) {
        if came_back {
            for clip in chain {
                link(clips, &[clip], &[1.0]);
            }
        } else {
            let weights = running_sums(&chain, |clip| {
                let weight = stored.get(clip).map_or(0.0, |(_, weight)| weight.abs());
                if weight.is_finite() && weight >= 0.0001 { weight } else { 1.0 }
            });
            link(clips, &chain, &weights);
        }
    }
}

/// The clip of an entry of an `animations` block.
fn slot_clip(entry: &TagStruct<'_>) -> AnimationId {
    AnimationId { graph: -1, index: entry.read_block_index("animation") }
}

/// `UNIT DAMAGE`, without the kinds that have no clip at all.
fn unit_damage(root: &TagStruct<'_>) -> Vec<GraphDamage> {
    let clips = block_of(root, "UNIT DAMAGE", slot_clip);
    DAMAGE_KINDS
        .iter()
        .zip(clips.chunks(DAMAGE_DIRECTIONS * DAMAGE_REGIONS))
        .filter(|(_, clips)| clips.iter().any(|clip| clip.local().is_some()))
        .map(|(kind, clips)| GraphDamage {
            label: (*kind).to_owned(),
            directions: clips.chunks(DAMAGE_REGIONS).map(<[AnimationId]>::to_vec).collect(),
        })
        .collect()
}

/// Reads the lists of clips.
struct Slots<'c> {
    clips: &'c [GraphClip],
    screens: Vec<GraphBlendScreen>,
}

impl Slots<'_> {
    /// The `animations` of `holder`, whose places are called `names`.
    fn set(&self, holder: &TagStruct<'_>, names: &[&str]) -> GraphSet {
        let mut set = GraphSet { label: ANY.to_owned(), ..GraphSet::default() };
        for (animation, name) in block_of(holder, "animations", slot_clip).into_iter().zip(names) {
            let Some(clip) = animation.local().and_then(|clip| self.clips.get(clip)) else { continue };
            let slot = GraphAction { label: (*name).to_owned(), animation, ..GraphAction::default() };
            match clip.kind {
                AnimationType::Overlay => set.overlays.push(slot),
                AnimationType::Base | AnimationType::Replacement => set.actions.push(slot),
            }
        }
        set
    }

    /// The bounds of `holder` for its slot `name`, called `<scope>:<name>`.
    /// `None` where the slot has no clip.
    fn screen(&self, holder: &TagStruct<'_>, names: &[&str], scope: &str, name: &str) -> Option<GraphBlendScreen> {
        let place = names.iter().position(|slot| *slot == name)?;
        let animation = holder.field("animations")?.as_block()?.element(place).map(|entry| slot_clip(&entry))?;
        self.clips.get(animation.local()?)?;
        Some(GraphBlendScreen { animation: Some(animation), ..screen_bounds(format!("{scope}:{name}"), holder) })
    }
}

fn text(holder: &TagStruct<'_>, name: &str) -> String {
    holder.read_string(name).unwrap_or_default()
}

fn marker_ik(point: &TagStruct<'_>) -> GraphMarkerIk {
    GraphMarkerIk { marker: text(point, "marker"), attach_to: text(point, "attach to marker") }
}

fn type_of_one_set(label: String, set: GraphSet) -> GraphWeaponType {
    GraphWeaponType { label, sets: vec![set], ..GraphWeaponType::default() }
}

/// `label` with the slots `set` under `any`, `None` without slots.
fn mode_of_one_set(label: &str, set: GraphSet) -> Option<GraphMode> {
    if set.actions.is_empty() && set.overlays.is_empty() && set.damage.is_empty() {
        return None;
    }
    let class = GraphWeaponClass {
        label: ANY.to_owned(),
        weapon_types: vec![type_of_one_set(ANY.to_owned(), set)],
        ..GraphWeaponClass::default()
    };
    Some(GraphMode { label: label.to_owned(), weapon_classes: vec![class], ..GraphMode::default() })
}

/// One of `UNITS`. The class `any` is its last, and the type `any` the last of
/// a class, so the others keep the numbers they have in the tag.
fn seat_mode(seat: &TagStruct<'_>, slots: &Slots<'_>) -> GraphMode {
    let mut weapon_classes = block_of(seat, "weapons", |weapon| {
        let mut weapon_types = block_of(weapon, "weapon types", |kind| {
            type_of_one_set(text(kind, "label"), slots.set(kind, &WEAPON_TYPE_SLOTS))
        });
        weapon_types.push(type_of_one_set(ANY.to_owned(), slots.set(weapon, &WEAPON_CLASS_SLOTS)));
        GraphWeaponClass {
            label: text(weapon, "name"),
            weapon_types,
            weapon_ik: block_of(weapon, "ik points", marker_ik),
            hand_marker: text(weapon, "hand marker"),
            grip_marker: text(weapon, "grip marker"),
            ..GraphWeaponClass::default()
        }
    });
    weapon_classes.push(GraphWeaponClass {
        label: ANY.to_owned(),
        weapon_types: vec![type_of_one_set(ANY.to_owned(), slots.set(seat, &UNIT_SLOTS))],
        ..GraphWeaponClass::default()
    });
    GraphMode {
        label: text(seat, "label"),
        weapon_classes,
        mode_ik: block_of(seat, "ik points", marker_ik),
        ..GraphMode::default()
    }
}

/// The looking screen of a seat and the two aiming screens of each weapon.
fn seat_screens(seat: &TagStruct<'_>, slots: &Slots<'_>) -> Vec<GraphBlendScreen> {
    let label = text(seat, "label");
    let look = slots.screen(seat, &UNIT_SLOTS, &format!("{label}:any:any"), "look");
    let aims = block_of(seat, "weapons", |weapon| {
        let scope = format!("{label}:{}:any", text(weapon, "name"));
        ["aim-still", "aim-move"].map(|name| slots.screen(weapon, &WEAPON_CLASS_SLOTS, &scope, name))
    });
    look.into_iter().chain(aims.into_iter().flatten().flatten()).collect()
}

/// One of `suspension animations`. It has no name, only the number of the mass
/// point.
fn suspension(entry: &TagStruct<'_>) -> GraphSuspension {
    GraphSuspension {
        label: entry.read_int_any("mass point index").map(|point| point.to_string()).unwrap_or_default(),
        animation: slot_clip(entry),
        full_extension: entry.read_real("full extension ground_depth").unwrap_or(0.0),
        full_compression: entry.read_real("full compression ground_depth").unwrap_or(0.0),
        ..GraphSuspension::default()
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
fn read_flag_mask(elem: &TagStruct<'_>, name: &str) -> u64 {
    read_flag_words(elem, name, 0)
}

/// The two words of the array `name` from its element `at` on, as one mask.
fn read_flag_words(elem: &TagStruct<'_>, name: &str, at: usize) -> u64 {
    let Some(words) = elem.field(name).and_then(|f| f.as_array()) else { return 0 };
    let word = |i: usize| -> u64 {
        words.element(i)
            .and_then(|w| w.fields().next()?.value())
            .as_ref().and_then(super::int_value)
            .map_or(0, |v| v as u32 as u64)
    };
    word(at) | (word(at + 1) << 32)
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
        i: dequantize_i16(i16e(b, *off, endian)),
        j: dequantize_i16(i16e(b, *off + 2, endian)),
        k: dequantize_i16(i16e(b, *off + 4, endian)),
        w: dequantize_i16(i16e(b, *off + 6, endian)),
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
/// signed components packed into three 16-bit words, each scaled as
/// [`dequantize_i16`] scales a 16-bit one.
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
        // A sign-extended 12-bit value always fits an i16.
        (if v & 0x800 != 0 { (v | 0xFFFFF000) as i32 } else { v as i32 }) as i16
    };
    let i = sx(iiij >> 4);
    let j = sx(((iiij & 0xF) << 8) | (jjkk >> 8));
    let k = sx(((jjkk & 0xFF) << 4) | (kwww >> 12));
    let w = sx(kwww & 0xFFF);
    // 12-bit components are scaled relative to a 15-bit range in the engine;
    // normalize defensively for export.
    let q = RealQuaternion { i: dequantize_i16(i), j: dequantize_i16(j), k: dequantize_i16(k), w: dequantize_i16(w) };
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

    #[test]
    fn ce_variations_use_absolute_shares_and_stop_cycles_at_the_head() {
        let stored = [(Some(1), -3.0), (None, 0.00001), (Some(3), 3.0), (Some(2), 2.0)];
        let mut clips = vec![GraphClip::default(); stored.len()];
        apply_variations(&stored, &mut clips);
        assert_eq!(clips[0].weight, 0.75);
        assert_eq!(clips[0].next, Some(AnimationId { graph: -1, index: 1 }));
        assert!(clips[1..].iter().all(|clip| clip.weight == 1.0 && clip.next.is_none()));
    }
    use crate::tag_files::tag_fields::TagFieldData;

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
            conjugated: false,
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

    /// The place in `UNIT DAMAGE` is region, direction and kind: 121 is the one
    /// of a dead unit laid down by a blow from behind, `s-kill back gut`. Kinds
    /// without a clip are left out.
    #[test]
    fn a_hit_is_found_by_kind_direction_and_region() {
        let mut tag = TagFile::new(crate::test_kits::definition("haloce_mcc/model_animations.json")).unwrap();
        let mut root = tag.root_mut();
        let mut field = root.field_mut("UNIT DAMAGE").unwrap();
        let mut hits = field.as_block_mut().unwrap();
        for place in 0..176 {
            let clip = if place == 121 { 5 } else { -1 };
            let i = hits.add_element();
            let mut hit = hits.element_mut(i).unwrap();
            assert!(crate::tag_writer::try_set(&mut hit, "animation", TagFieldData::ShortBlockIndex(clip)));
        }
        let graph = read_graph(tag.root()).unwrap();
        let [hit] = graph.modes[0].weapon_classes[0].weapon_types[0].sets[0].damage.as_slice() else {
            panic!("one kind has a clip");
        };
        assert_eq!((hit.label.as_str(), hit.directions.len()), ("s-kill", 4));
        assert_eq!(hit.directions[3][0], AnimationId { graph: -1, index: 5 });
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
