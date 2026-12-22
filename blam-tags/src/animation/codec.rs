//! Codec dispatch + per-slot decoders for jmad animation blobs.
//!
//! Slots 0..=8 are present in Halo 3 (verified against
//! `g_codec_descriptions[9]` at `0x181170f90` in
//! `halo3_dllcache_play.dll`). Slots 9..=11 added in Reach / Halo
//! Online / later. Each decoder turns a contiguous run of bytes
//! starting with the codec selector into an [`AnimationTracks`]
//! (`(rotations, translations, scales)` outer-indexed by codec node,
//! inner-indexed by frame). Compose against a [`super::Skeleton`]
//! via [`super::AnimationClip::pose`] to get a per-frame transform
//! table.
//!
//! Engine-specific ordering quirks (H3 hardcoded total counts vs
//! Reach cumulative-sum) are handled by the offsets we read out of
//! the codec header rather than per-slot branches. The layouts were
//! checked against the Halo 3 dllcache build named above and the Reach
//! binary's `c_animation_data::get_animation_compression_codec`, cited
//! where each is used.

use crate::io::slice::{bytes, f32_at, i16_at, u16_at, u32_at, u8_at};
use crate::io::Endian::Le;
use crate::math::{RealOrientation, RealPoint3d, RealQuaternion, RealVector3d};

use super::{
    dequantize_i16, AnimatedStreamStatus, AnimationClip, AnimationError, AnimationGroup, AnimationTracks,
    BitArray, MovementData, MovementFrame, MovementKind, NodeFlags, ObjectSpaceOffsets, PackedDataSizes,
    SharedStaticPool, SizeLayout,
};

//================================================================================
// Codec dispatch + per-slot decoders
//================================================================================

/// Animation codec selector — the first byte of every animation's
/// codec stream. Slots 0..=8 are present in Halo 3; 9..=11 added in
/// Reach / Halo Online / later. Verified against
/// `g_codec_descriptions[9]` at `0x181170f90` in
/// `halo3_dllcache_play.dll`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::FromRepr)]
#[repr(u8)]
pub enum Codec {
    NoCompression = 0,
    UncompressedStatic = 1,
    UncompressedAnimated = 2,
    EightByteQuantizedRotationOnly = 3,
    ByteKeyframeLightlyQuantized = 4,
    WordKeyframeLightlyQuantized = 5,
    ReverseByteKeyframeLightlyQuantized = 6,
    ReverseWordKeyframeLightlyQuantized = 7,
    BlendScreen = 8,
    Curve = 9,
    RevisedCurve = 10,
    SharedStatic = 11,
}

impl Codec {
    /// Map the codec byte at the start of an `animation_data` blob to
    /// a [`Codec`] variant. Returns `None` for bytes outside `0..=11`.
    pub fn from_byte(b: u8) -> Option<Self> {
        Self::from_repr(b)
    }
}

/// Fields we actually use from the 20-byte `s_animation_codec_header`.
/// `compression_type` (byte 0) is dispatched separately via
/// [`Codec::from_byte`]; `error_value` and `compression_rate` are not
/// read. The struct shape is
/// verified against `animation_compute_orientations_interface.h` in
/// the Halo 3 PDB; `SIZE` reflects the on-disk size, not this Rust
/// struct's size.
#[derive(Debug, Clone, Copy)]
struct AnimationCodecHeader {
    total_rotated_nodes: u8,
    total_translated_nodes: u8,
    total_scaled_nodes: u8,
    translation_offset: u32,
    scale_offset: u32,
}

impl AnimationCodecHeader {
    const SIZE: usize = 20;

    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let header = bytes.get(..Self::SIZE)?;
        Some(Self {
            total_rotated_nodes: u8_at(header, 1).ok()?,
            total_translated_nodes: u8_at(header, 2).ok()?,
            total_scaled_nodes: u8_at(header, 3).ok()?,
            translation_offset: u32_at(header, 12, Le).ok()?,
            scale_offset: u32_at(header, 16, Le).ok()?,
        })
    }
}

/// 32-byte fullframe codec header — base + three per-component
/// strides (bytes per node × frame_count for animated codecs, bytes
/// per node for static).
#[derive(Debug, Clone, Copy)]
struct FullframeCodecHeader {
    base: AnimationCodecHeader,
    rotation_stride: u32,
    translation_stride: u32,
    scale_stride: u32,
}

impl FullframeCodecHeader {
    const SIZE: usize = 32;

    /// A node's stride for one component: the stored one, or
    /// `elem_size × frames` when it is zero. MCC-authored static streams
    /// leave the strides zero, and both TagTool and Foundry read them
    /// sequentially; the animated codecs carry the same value explicitly.
    /// The decoder and the stream-size measure both go through this.
    fn stride(stored: u32, elem_size: usize, frames: usize) -> usize {
        if stored == 0 {
            elem_size.saturating_mul(frames)
        } else {
            stored as usize
        }
    }

    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let header = bytes.get(..Self::SIZE)?;
        Some(Self {
            base: AnimationCodecHeader::from_bytes(header)?,
            rotation_stride: u32_at(header, 20, Le).ok()?,
            translation_stride: u32_at(header, 24, Le).ok()?,
            scale_stride: u32_at(header, 28, Le).ok()?,
        })
    }
}

/// 48-byte keyframe codec header — base + per-component time-table
/// and payload-table byte offsets (from blob start). Order verified
/// against `s_keyframe_codec_header` in `compression_tools.h` from
/// the Halo 3 PDB.
#[derive(Debug, Clone, Copy)]
struct KeyframeCodecHeader {
    base: AnimationCodecHeader,
    rotation_key_time_offset: u32,
    translation_key_time_offset: u32,
    scale_key_time_offset: u32,
    rotation_key_payload_offset: u32,
    translation_key_payload_offset: u32,
    scale_key_payload_offset: u32,
}

impl KeyframeCodecHeader {
    const SIZE: usize = 48;

    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let header = bytes.get(..Self::SIZE)?;
        Some(Self {
            base: AnimationCodecHeader::from_bytes(header)?,
            rotation_key_time_offset: u32_at(header, 20, Le).ok()?,
            translation_key_time_offset: u32_at(header, 24, Le).ok()?,
            scale_key_time_offset: u32_at(header, 28, Le).ok()?,
            rotation_key_payload_offset: u32_at(header, 32, Le).ok()?,
            translation_key_payload_offset: u32_at(header, 36, Le).ok()?,
            scale_key_payload_offset: u32_at(header, 40, Le).ok()?,
            // bytes[44..48] is the trailing pad we don't need.
        })
    }
}
impl AnimationGroup<'_> {
    /// Decode the blob into an [`AnimationClip`] — both the static
    /// rest-pose stream and the per-frame animated stream, plus
    /// per-bone flag bitarrays and per-frame movement deltas.
    ///
    /// An animated stream in a codec with no animated decoder
    /// (`NoCompression`, `UncompressedStatic`, `SharedStatic`) surfaces as
    /// [`AnimatedStreamStatus::Unsupported`], and one whose decoder
    /// refuses it as [`AnimatedStreamStatus::Failed`], on the returned clip
    /// rather than an `Err` — the static rest pose is independently
    /// useful even if the animated stream can't be read.
    ///
    /// Hard errors (`Err`) only fire for genuinely malformed input:
    /// truncated codec headers, a static codec byte ∉ 0..=11 (read only
    /// where a static section exists), no payload at all.
    pub fn decode(&self) -> Result<AnimationClip, AnimationError> {
        self.packed().decode()
    }

    fn packed(&self) -> PackedClip<'_> {
        PackedClip {
            blob: self.blob,
            codec_byte: self.codec_byte,
            sizes: self.data_sizes.as_ref(),
            frame_count: self.frame_count,
            codec_frame_count: self.codec_frame_count,
            movement: self.movement_kind(),
            shared_static: self.shared_static.as_deref(),
        }
    }
}

/// A clip's blob and what it takes to read it, whoever holds them: an
/// [`AnimationGroup`] or a [`super::ModelAnimationGraph`].
#[derive(Clone, Copy)]
pub(super) struct PackedClip<'b> {
    pub(super) blob: &'b [u8],
    /// The first byte of the blob, `None` for an empty one.
    pub(super) codec_byte: Option<u8>,
    pub(super) sizes: Option<&'b PackedDataSizes>,
    pub(super) frame_count: i16,
    /// As [`AnimationGroup::codec_frame_count`].
    pub(super) codec_frame_count: Option<i16>,
    pub(super) movement: MovementKind,
    pub(super) shared_static: Option<&'b SharedStaticPool>,
}

impl PackedClip<'_> {
    /// [`AnimationGroup::decode`].
    pub(super) fn decode(&self) -> Result<AnimationClip, AnimationError> {
        let codec_byte = self.codec_byte.ok_or(AnimationError::NoCodecPayload)?;
        // Every size below is cast to `usize` and summed into an offset, so a
        // negative one (the field is editable) would wrap into a huge slice
        // bound. Refuse it here, once, and add the offsets saturating.
        if let Some((field, value)) = self.sizes
            .and_then(|d| d.fields.iter().find(|(_, v)| *v < 0))
        {
            return Err(AnimationError::NegativeDataSize { field: field.clone(), value: *value });
        }
        // Reach uses cumulative-sum from positional indices in the
        // (renamed-but-misleading) `data sizes` struct: index 0 = static
        // codec stream, index 1 = animated codec stream, 2/3 = flag
        // triplets, 4 = movement, 5 = pill, 6+ = Reach-only extras.
        // H3 instead has hardcoded offsets where `default_data` is the
        // static codec stream, animated codec immediately follows.
        let layout = self.sizes.map(|d| d.layout()).unwrap_or(SizeLayout::H3);
        // Some Reach animations have no static rest pose at all —
        // the blob starts directly with an animated codec. Detect via
        // either codec ≠ UncompressedStatic OR a zero static-codec size,
        // read from each layout's own field (H3's first field is the
        // static node flags, not the codec size).
        let static_codec_size = self.sizes
            .map(|d| d.static_codec_size(layout) as usize)
            .unwrap_or(0);
        // In the cumulative layouts an empty static section leaves byte 0
        // as the first byte of whatever section comes next (a Halo 4
        // static-only animation keeps its rest pose in the shared pool and
        // may start with node flags), so it is read as a codec only when
        // that section is there.
        let codec = match layout {
            SizeLayout::Reach | SizeLayout::Halo2 if static_codec_size == 0 => None,
            _ => Some(Codec::from_byte(codec_byte).ok_or(AnimationError::UnknownCodec(codec_byte))?),
        };
        let has_static_stream = matches!(codec, Some(Codec::UncompressedStatic))
            && static_codec_size > 0;
        let static_tracks = if has_static_stream {
            decode_uncompressed_static(self.blob)?
        } else if let Some(tracks) = self.decode_shared_static()? {
            // Halo 4: the static rest pose is a `SharedStatic` (codec 11)
            // stream of int16 indices into the graph-level shared pool.
            tracks
        } else {
            // No static stream — start with empty static tracks so
            // pose composition has something to fall back to. The
            // animated stream then starts at offset 0.
            AnimationTracks {
                codec: Codec::UncompressedStatic,
                frame_count: 1,
                rotations: Vec::new(),
                translations: Vec::new(),
                scales: Vec::new(),
            }
        };

        // Animated stream (if any) starts at the `default_data`
        // offset. TagTool's `AnimationResourceData.Read` consumes the
        // static stream then jumps to this position to find the next
        // codec_byte.
        //
        // When the animated codec isn't yet supported we don't fail
        // the whole decode — the static rest pose is independently
        // useful, so we surface the animated-stream outcome via
        // `animated_status` instead.
        let frame_count = self.codec_frame_count
            .or(Some(self.frame_count))
            .map(|f| f.max(1) as u16)
            .unwrap_or(1);
        let static_size = if has_static_stream { static_codec_size } else { 0 };
        // Per the Reach binary's `c_animation_data::get_animation_compression_codec`
        // (`animation_data.cpp:74`), the animated codec_byte ALWAYS lives at
        // `get_data_offset(e_internal_data_type::1) = cumsum(sizes[0..0])`.
        // For the cumulative layouts that is `sizes[0]` whatever the static
        // section's codec, as `animated_codec_byte` reads it; a static section
        // in a codec other than 1 is skipped, not fed to the animated decoder.
        // For H3 the static codec stream is at offset 0 when present, so the
        // animated section starts at `static_size` — no-static animations get
        // the whole blob routed through the animated decoder.
        let animated_offset = match layout {
            SizeLayout::Reach | SizeLayout::Halo2 => static_codec_size,
            SizeLayout::H3 => static_size,
        };
        let animated_blob_len = match layout {
            SizeLayout::Reach | SizeLayout::Halo2 => self.sizes
                .and_then(|d| d.fields.get(1))
                .map(|(_, v)| *v as usize)
                .unwrap_or(0),
            SizeLayout::H3 => self.blob.len().saturating_sub(animated_offset),
        };
        let (animated_tracks, animated_status, animated_codec_size) = if animated_offset >= self.blob.len() || animated_blob_len == 0 {
            (None, AnimatedStreamStatus::NoAnimatedStream, None)
        } else {
            let anim_end = animated_offset.saturating_add(animated_blob_len).min(self.blob.len());
            // Not empty: `animated_offset` is inside the blob, checked above.
            let anim_blob = self.blob.get(animated_offset..anim_end).unwrap_or_default();
            let anim_byte = anim_blob.first().copied().unwrap_or_default();
            let (tracks, status) = match Codec::from_byte(anim_byte) {
                None => (None, AnimatedStreamStatus::Unknown(anim_byte)),
                Some(c @ Codec::EightByteQuantizedRotationOnly) =>
                    try_animated(c, || decode_fullframe(anim_blob, c, frame_count, true)),
                Some(c @ (Codec::UncompressedAnimated | Codec::BlendScreen)) =>
                    try_animated(c, || decode_fullframe(anim_blob, c, frame_count, false)),
                Some(c @ (Codec::ByteKeyframeLightlyQuantized
                    | Codec::ReverseByteKeyframeLightlyQuantized)) =>
                    try_animated(c, || decode_keyframe(anim_blob, c, frame_count, 1)),
                Some(c @ (Codec::WordKeyframeLightlyQuantized
                    | Codec::ReverseWordKeyframeLightlyQuantized)) =>
                    try_animated(c, || decode_keyframe(anim_blob, c, frame_count, 2)),
                Some(c @ Codec::Curve) =>
                    try_animated(c, || decode_curve(Cursor::new(anim_blob), c, frame_count, false)),
                Some(c @ Codec::RevisedCurve) =>
                    try_animated(c, || decode_curve(Cursor::new(anim_blob), c, frame_count, true)),
                Some(other) => (None, AnimatedStreamStatus::Unsupported(other)),
            };
            // For Reach, the animated codec size is recorded
            // explicitly at positional index 1 in `data sizes`. For
            // H3 we infer it from the codec header / payload extents,
            // and fall back to the size the struct records for a stream
            // that did not decode: the node flags and movement sit after
            // it either way, and without a size the flags were dropped
            // and movement read from inside the codec bytes.
            let size = match layout {
                SizeLayout::Reach | SizeLayout::Halo2 => self.sizes
                    .and_then(|d| d.fields.get(1))
                    .map(|(_, v)| *v as usize),
                SizeLayout::H3 => matches!(status, AnimatedStreamStatus::Decoded)
                    .then(|| Codec::from_byte(anim_byte).and_then(|c| animated_codec_stream_size(anim_blob, c, frame_count)))
                    .flatten()
                    .or_else(|| self.sizes.and_then(h3_recorded_animated_size)),
            };
            (tracks, status, size)
        };

        let node_flags = self.sizes.and_then(|d| {
            // Reach stores flags at positional indices 2 + 3 with
            // explicit sizes; H3 places them right after the animated
            // codec with sizes carried by the named fields.
            let (off, static_total, animated_total) = match layout {
                SizeLayout::Reach | SizeLayout::Halo2 => {
                    let cumsum = d.fields.iter().take(2).fold(0usize, |sum, (_, v)| sum.saturating_add(*v as usize));
                    let s = d.fields.get(2).map(|(_, v)| *v as usize).unwrap_or(0);
                    let a = d.fields.get(3).map(|(_, v)| *v as usize).unwrap_or(0);
                    (cumsum, s, a)
                }
                SizeLayout::H3 => (
                    static_size.saturating_add(animated_codec_size?),
                    d.get("static_node_flags") as usize,
                    d.get("animated_node_flags") as usize,
                ),
            };
            read_node_flags(self.blob, off, static_total, animated_total)
        });

        // Movement offset+size: Reach has it at positional index 4;
        // H3 places it sequentially right after the animated node flags
        // (static codec → animated codec → static flags → animated flags → movement),
        // matching TagTool's `AnimationResourceData.Read` and Foundry's
        // `_read_movement_data`. The `pill_offset_data` field tracks pill data
        // elsewhere in the blob and isn't a `blob.len() - pill - movement` anchor.
        let movement = self.sizes.map(|d| {
            let (off, size) = match layout {
                SizeLayout::Reach | SizeLayout::Halo2 => (
                    d.fields.iter().take(4).fold(0usize, |sum, (_, v)| sum.saturating_add(*v as usize)),
                    d.fields.get(4).map(|(_, v)| *v as usize).unwrap_or(0),
                ),
                SizeLayout::H3 => {
                    let m = d.get("movement_data") as usize;
                    let static_total = d.get("static_node_flags") as usize;
                    let animated_total = d.get("animated_node_flags") as usize;
                    // The same size the node flags were found with: an
                    // animated stream whose size is unknown leaves the
                    // movement unplaced rather than read from offset 0 of it.
                    let animated_size = match (&animated_tracks, animated_codec_size) {
                        (_, Some(size)) => size,
                        (None, None) if matches!(animated_status, AnimatedStreamStatus::NoAnimatedStream) => 0,
                        _ => return MovementData::default(),
                    };
                    let off = static_size
                        .saturating_add(animated_size)
                        .saturating_add(static_total)
                        .saturating_add(animated_total);
                    (off, m)
                }
            };
            read_movement_at(self.blob, off, size, self.movement, frame_count as usize)
        }).unwrap_or_default();

        let object_space_offsets = self
            .sizes
            .filter(|d| d.fields.iter().any(|(name, _)| name == "compressed_static_pose"))
            .and_then(|d| d.section("object_space_offset_data"))
            .and_then(|section| self.blob.get(section))
            .and_then(|section| read_object_space_offsets(section, usize::from(frame_count)));

        Ok(AnimationClip {
            frame_count,
            static_tracks,
            animated_tracks,
            animated_status,
            node_flags,
            movement,
            object_space_offsets,
        })
    }

    /// Halo 4 `SharedStatic` (codec 11) static rest pose. The
    /// `compressed_static_pose` blob section (the LAST section) holds only
    /// int16 indices into the graph-level [`super::SharedStaticPool`];
    /// each component's values come from that pool. Returns one static
    /// frame per component, in codec-node order (= the static-flag
    /// popcount order [`super::AnimationClip::pose`] expects). `Ok(None)`
    /// when there's no pool / no `compressed_static_pose` section / the
    /// section header isn't a `SharedStatic` codec; `Err` when the section
    /// is there but does not read (past the blob, or an index table past
    /// the section), so a truncated rest pose is not mistaken for none.
    /// RE'd from the H4 Xbox debug build
    /// (`c_shared_static_data_codec::get_node_*_index`): rotation index
    /// table at byte 32, translation at `u32@12`, scale at `u32@16`.
    fn decode_shared_static(&self) -> Result<Option<AnimationTracks>, AnimationError> {
        let (Some(pool), Some(sizes)) = (self.shared_static, self.sizes) else {
            return Ok(None);
        };
        let cps = sizes.get("compressed_static_pose") as usize;
        if cps == 0 { return Ok(None); }
        let truncated = |want_end: usize, blob_size: usize| AnimationError::TruncatedPayload {
            codec: Codec::SharedStatic, want_end, blob_size,
        };
        if cps > self.blob.len() { return Err(truncated(cps, self.blob.len())); }
        // `compressed_static_pose` is the last data_sizes section, so it
        // sits at the tail of the blob.
        let s = bytes(self.blob, self.blob.len() - cps, cps).map_err(|_| truncated(cps, self.blob.len()))?;
        if s.first() != Some(&(Codec::SharedStatic as u8)) { return Ok(None); }
        if s.len() < 32 { return Err(truncated(32, s.len())); }
        let byte = |o: usize| u8_at(s, o).map(usize::from).map_err(|_| truncated(32, s.len()));
        let word = |o: usize| u32_at(s, o, Le).map(|word| word as usize).map_err(|_| truncated(32, s.len()));
        let (n_rot, n_trn, n_scl) = (byte(1)?, byte(2)?, byte(3)?);
        let (trn_off, scl_off) = (word(12)?, word(16)?);
        let index = |o: usize| -> Result<i16, AnimationError> {
            i16_at(s, o, Le).map_err(|_| truncated(o.saturating_add(2), s.len()))
        };
        let mut rotations = Vec::with_capacity(n_rot);
        for k in 0..n_rot {
            let idx = index(32 + 2 * k)?;
            let q = (idx >= 0).then(|| pool.rotations.get(idx as usize).copied()).flatten();
            rotations.push(vec![q.unwrap_or(RealQuaternion::IDENTITY)]);
        }
        let mut translations = Vec::with_capacity(n_trn);
        for k in 0..n_trn {
            let idx = index(trn_off.saturating_add(2 * k))?;
            let t = (idx >= 0).then(|| pool.translations.get(idx as usize).copied()).flatten();
            translations.push(vec![t.unwrap_or_default()]);
        }
        let mut scales = Vec::with_capacity(n_scl);
        for k in 0..n_scl {
            let idx = index(scl_off.saturating_add(2 * k))?;
            let v = (idx >= 0).then(|| pool.scales.get(idx as usize).copied()).flatten();
            scales.push(vec![v.unwrap_or(1.0)]);
        }
        Ok(Some(AnimationTracks { codec: Codec::SharedStatic, frame_count: 1, rotations, translations, scales }))
    }
}

/// The section `object_space_offset_data`: byte 0 the number of nodes, +4 the
/// offset of their 16-bit indices, +8 that of their orientations, 32 bytes
/// each (rotation, translation, scale), every frame of a node before the next
/// (Halo 4 `0x14069DF20`). `None` where it does not hold what it says, and
/// where it names no node.
///
/// Only Halo 4 and Halo 2 Anniversary, whose `data sizes` are the ones with a
/// `compressed_static_pose`: Reach has the section and does not read it.
fn read_object_space_offsets(section: &[u8], frames: usize) -> Option<ObjectSpaceOffsets> {
    let count = usize::from(u8_at(section, 0).ok()?);
    if count == 0 {
        return None;
    }
    let nodes_at = u32_at(section, 4, Le).ok()? as usize;
    let frames_at = u32_at(section, 8, Le).ok()? as usize;
    let nodes = bytes(section, nodes_at, count * 2).ok()?;
    let orientations = bytes(section, frames_at, count.checked_mul(frames)?.checked_mul(32)?).ok()?;
    let orientation = |row: &[u8; 32]| {
        let real = |at: usize| f32_le(row, at);
        RealOrientation {
            rotation: RealQuaternion { i: real(0), j: real(4), k: real(8), w: real(12) },
            translation: RealPoint3d { x: real(16), y: real(20), z: real(24) },
            scale: real(28),
        }
    };
    Some(ObjectSpaceOffsets {
        nodes: nodes.as_chunks::<2>().0.iter().map(|node| u16::from_le_bytes(*node)).collect(),
        frames: orientations.as_chunks::<32>().0.iter().map(orientation).collect(),
    })
}

/// Read per-frame root movement from `blob[offset..offset+size]`.
/// Returns the `MovementKind::None` empty default if the slice is
/// out of bounds, the kind doesn't divide cleanly into the slice, or
/// `frame_info_type` is `none`.
///
/// Rotation is decoded into a per-frame quaternion delta (matching
/// Foundry's `_read_movement_data`): yaw-only types build a Z-axis
/// quaternion from the stored radian; `DxDyDzDangleAxis` decodes the
/// full angle-axis 3-vector (magnitude = angle); `XyzAbsolute` carries
/// an absolute position with no rotation.
fn read_movement_at(
    blob: &[u8],
    offset: usize,
    movement_bytes: usize,
    kind: MovementKind,
    frame_count: usize,
) -> MovementData {
    if kind == MovementKind::None || movement_bytes == 0 { return MovementData::default(); }
    let bpf = kind.bytes_per_frame();
    if bpf == 0 || !movement_bytes.is_multiple_of(bpf) { return MovementData::default(); }
    if offset.checked_add(movement_bytes).is_none_or(|end| end > blob.len()) {
        return MovementData::default();
    }
    let read_count = (movement_bytes / bpf).min(frame_count);
    let mut frames = Vec::with_capacity(read_count);
    for i in 0..read_count {
        let off = offset + i * bpf;
        let f = match kind {
            MovementKind::DxDy => MovementFrame {
                dx: f32_le(blob, off), dy: f32_le(blob, off + 4),
                ..Default::default()
            },
            MovementKind::DxDyDyaw => MovementFrame {
                dx: f32_le(blob, off), dy: f32_le(blob, off + 4),
                rotation: RealQuaternion::from_yaw(f32_le(blob, off + 8)), dz: 0.0,
            },
            MovementKind::DxDyDzDyaw => MovementFrame {
                dx: f32_le(blob, off), dy: f32_le(blob, off + 4),
                dz: f32_le(blob, off + 8), rotation: RealQuaternion::from_yaw(f32_le(blob, off + 12)),
            },
            MovementKind::DxDyDzDangleAxis => MovementFrame {
                dx: f32_le(blob, off), dy: f32_le(blob, off + 4), dz: f32_le(blob, off + 8),
                rotation: angle_axis_quat(
                    f32_le(blob, off + 12), f32_le(blob, off + 16), f32_le(blob, off + 20),
                ),
            },
            // Absolute root position, no rotation.
            MovementKind::XyzAbsolute => MovementFrame {
                dx: f32_le(blob, off), dy: f32_le(blob, off + 4), dz: f32_le(blob, off + 8),
                ..Default::default()
            },
            MovementKind::None => MovementFrame::default(),
        };
        frames.push(f);
    }
    MovementData { kind, frames }
}

/// Decode an angle-axis 3-vector (magnitude = angle in radians, the
/// normalized vector = axis) into a quaternion. Mirrors Foundry's
/// `_angle_axis_vector_to_quaternion`. Returns identity for a
/// near-zero magnitude.
fn angle_axis_quat(x: f32, y: f32, z: f32) -> RealQuaternion {
    let angle = (x * x + y * y + z * z).sqrt();
    if angle <= 1e-8 {
        return RealQuaternion::IDENTITY;
    }
    let (s, c) = (angle * 0.5).sin_cos();
    let k = s / angle;
    RealQuaternion { i: x * k, j: y * k, k: z * k, w: c }
}

/// Read the 6 node-flag BitArrays from a blob given the start offset
/// and total byte sizes for each flag triplet (rotation/translation/
/// scale × static/animated). Each triplet is split into 3 equal-sized
/// u32 bitarrays. Returns `None` if both triplets are zero or sizes
/// don't divide cleanly into 3.
fn read_node_flags(
    blob: &[u8],
    static_off: usize,
    static_total: usize,
    animated_total: usize,
) -> Option<NodeFlags> {
    if static_total == 0 && animated_total == 0 { return None; }
    if !static_total.is_multiple_of(3) || !animated_total.is_multiple_of(3) { return None; }
    let static_end = static_off.checked_add(static_total)?;
    let animated_end = static_end.checked_add(animated_total)?;
    if animated_end > blob.len() { return None; }
    let static_per = static_total / 3;
    let animated_per = animated_total / 3;
    let mut out = NodeFlags::default();
    let triplet = |start: usize, per: usize| -> Option<[BitArray; 3]> {
        Some([
            BitArray::from_bytes(bytes(blob, start, per).ok()?),
            BitArray::from_bytes(bytes(blob, start + per, per).ok()?),
            BitArray::from_bytes(bytes(blob, start + 2 * per, per).ok()?),
        ])
    };
    if static_per > 0 {
        [out.static_rotation, out.static_translation, out.static_scale] = triplet(static_off, static_per)?;
    }
    if animated_per > 0 {
        [out.animated_rotation, out.animated_translation, out.animated_scale] = triplet(static_end, animated_per)?;
    }
    Some(out)
}

/// Compute the on-disk byte size of an animated codec stream so the
/// caller can locate the flag table that follows it.
///
/// - Fullframe codecs (slots 1, 2, 3, 8): size = the furthest end of the
///   three blocks, `32 + n_rot * rot_stride`, `translation_offset +
///   n_trans * trans_stride` and `scale_offset + n_scale * scale_stride`,
///   with a zero stride read as `elem_size × frame_count` as the decoder
///   reads it.
/// - Keyframe codecs (slots 4-7): size = max-payload-end across the
///   three components. `*_key_payload_offset + count * sizeof(elem)`
///   for whichever component had the highest payload offset.
fn animated_codec_stream_size(blob: &[u8], codec: Codec, frame_count: u16) -> Option<usize> {
    use Codec::*;
    match codec {
        UncompressedStatic | UncompressedAnimated | EightByteQuantizedRotationOnly | BlendScreen => {
            let h = FullframeCodecHeader::from_bytes(blob)?;
            let n_rot = h.base.total_rotated_nodes as usize;
            let n_trans = h.base.total_translated_nodes as usize;
            let n_scale = h.base.total_scaled_nodes as usize;
            // The stream ends where the furthest of its three blocks does:
            // rotations from the header's end, translations and scales from
            // their stored offsets (absolute from the codec base, used as
            // stored, as the decoder does), each `nodes × stride` long with
            // the decoder's zero-stride rule.
            let frames = usize::from(frame_count.max(1));
            let quat_size = if matches!(codec, UncompressedAnimated | BlendScreen) { 16 } else { 8 };
            let rot_stride = FullframeCodecHeader::stride(h.rotation_stride, quat_size, frames);
            let trans_stride = FullframeCodecHeader::stride(h.translation_stride, 12, frames);
            let scale_stride = FullframeCodecHeader::stride(h.scale_stride, 4, frames);
            let rot_end = FullframeCodecHeader::SIZE.saturating_add(n_rot.saturating_mul(rot_stride));
            let trans_end = if n_trans > 0 {
                (h.base.translation_offset as usize).saturating_add(n_trans.saturating_mul(trans_stride))
            } else { 0 };
            let scale_end = if n_scale > 0 {
                (h.base.scale_offset as usize).saturating_add(n_scale.saturating_mul(scale_stride))
            } else { 0 };
            Some(rot_end.max(trans_end).max(scale_end))
        }
        ByteKeyframeLightlyQuantized | WordKeyframeLightlyQuantized
        | ReverseByteKeyframeLightlyQuantized | ReverseWordKeyframeLightlyQuantized => {
            let h = KeyframeCodecHeader::from_bytes(blob)?;
            let n_rot = h.base.total_rotated_nodes as usize;
            let n_trans = h.base.total_translated_nodes as usize;
            let n_scale = h.base.total_scaled_nodes as usize;
            // Per-node packed_data array sits right after the 48-byte
            // header. Sum the per-node `count` (low 12 bits) across
            // each component to get total keys.
            let key_count = |start: usize, count: usize| -> usize {
                (start..start + count)
                    .filter_map(|i| {
                        let off = 48 + i * 4;
                        let pd = u32_at(blob, off, Le).ok()?;
                        Some((pd & 0xFFF) as usize)
                    })
                    .sum()
            };
            let rot_keys = key_count(0, n_rot);
            let trans_keys = key_count(n_rot, n_trans);
            let scale_keys = key_count(n_rot + n_trans, n_scale);
            let rot_payload_end = h.rotation_key_payload_offset as usize + rot_keys * 8;
            let trans_payload_end = h.translation_key_payload_offset as usize + trans_keys * 12;
            let scale_payload_end = h.scale_key_payload_offset as usize + scale_keys * 4;
            // Time tables also have ends — include for safety.
            let time_size = match codec {
                ByteKeyframeLightlyQuantized | ReverseByteKeyframeLightlyQuantized => 1,
                _ => 2,
            };
            let rot_time_end = h.rotation_key_time_offset as usize + rot_keys * time_size;
            let trans_time_end = h.translation_key_time_offset as usize + trans_keys * time_size;
            let scale_time_end = h.scale_key_time_offset as usize + scale_keys * time_size;
            Some(
                rot_payload_end
                    .max(trans_payload_end)
                    .max(scale_payload_end)
                    .max(rot_time_end)
                    .max(trans_time_end)
                    .max(scale_time_end),
            )
        }
        _ => None,
    }
}

/// Slot 1: `c_uncompressed_static_data_codec`. One frame's worth of
/// transforms, packed:
///
/// - `rotations[i]`: `total_rotated_nodes` × 4× i16 (i,j,k,w),
///   contiguous starting at byte 32 (right after the fullframe header).
///   Each component decoded with [`dequantize_i16`], then quaternion
///   normalized.
/// - `translations[i]`: `total_translated_nodes` × 3× f32, contiguous
///   starting at `translation_offset` from the codec base.
/// - `scales[i]`: `total_scaled_nodes` × 1× f32, contiguous starting
///   at `scale_offset` from the codec base.
///
/// Verified against `c_uncompressed_static_data_codec::decompress_*`
/// in the Halo 3 PDB / dllcache.
fn decode_uncompressed_static(blob: &[u8]) -> Result<AnimationTracks, AnimationError> {
    decode_fullframe(blob, Codec::UncompressedStatic, 1, /*quat_8byte=*/true)
}

/// Wrap a codec decode so any error demotes to
/// `AnimatedStreamStatus::Failed(codec, reason)`. Used for animated-stream
/// dispatch where a Reach blob's coincidental codec_byte match
/// shouldn't fail the whole `decode()`.
fn try_animated(
    codec: Codec,
    decode: impl FnOnce() -> Result<AnimationTracks, AnimationError>,
) -> (Option<AnimationTracks>, AnimatedStreamStatus) {
    match decode() {
        Ok(t) => (Some(t), AnimatedStreamStatus::Decoded),
        Err(e) => (None, AnimatedStreamStatus::Failed(codec, e.to_string())),
    }
}

/// Shared fullframe decoder used by slots 1 (`frame_count = 1`) and 3
/// (`frame_count = animation.frame_count`). Generic over per-frame
/// count; the rotation-stride / translation-offset / scale-offset
/// fields in the header drive the per-node-outermost layout.
///
/// `quat_8byte = true` → 4× i16 quaternion (8 bytes). `false` reads the
/// slot-2 raw `real_quaternion` variant (slot 8 BlendScreen also): 4× f32,
/// 16 bytes per quat.
fn decode_fullframe(
    blob: &[u8],
    codec: Codec,
    frame_count: u16,
    quat_8byte: bool,
) -> Result<AnimationTracks, AnimationError> {
    let header = FullframeCodecHeader::from_bytes(blob)
        .ok_or(AnimationError::TruncatedHeader {
            codec, want: FullframeCodecHeader::SIZE, have: blob.len(),
        })?;

    let n_rot = header.base.total_rotated_nodes as usize;
    let n_trans = header.base.total_translated_nodes as usize;
    let n_scale = header.base.total_scaled_nodes as usize;
    let frames = frame_count as usize;
    let quat_size = if quat_8byte { 8 } else { 16 };

    // Per-node stride. The fields at header bytes 20/24/28 carry
    // `elem_size × frame_count` for animated codecs (Uncompressed-
    // Animated, EightByteQuantizedRotationOnly, BlendScreen). For
    // the *static* codec they're left zero in MCC-authored data —
    // both TagTool's `UncompressedStaticDataCodec.Read` and
    // Foundry's `animation_resource.py` ignore them and read
    // sequentially. We mirror that: when the field is zero, fall
    // back to `elem_size × frame_count`, which gives the correct
    // sequential stride for static (frame_count=1) and matches the
    // animated-codec value when the field is populated.
    //
    // A stored stride has to hold every frame of a node: the bounds below
    // are `start + nodes × stride`, but each node reads `frames × elem`
    // from its start, so a shorter stride (an edited frame count, or a blob
    // decoded against the wrong member) read the last node past the end.
    let stride_or = |stored: u32, elem_size: usize| -> Result<usize, AnimationError> {
        let needed = elem_size.saturating_mul(frames);
        let stride = FullframeCodecHeader::stride(stored, elem_size, frames);
        if stride < needed {
            Err(AnimationError::TruncatedPayload { codec, want_end: needed, blob_size: stored as usize })
        } else {
            Ok(stride)
        }
    };
    let rot_stride = stride_or(header.rotation_stride, quat_size)?;
    let trans_stride = stride_or(header.translation_stride, 12)?;
    let scale_stride = stride_or(header.scale_stride, 4)?;

    let rot_start = FullframeCodecHeader::SIZE;
    let rot_end = rot_start
        .checked_add(n_rot.saturating_mul(rot_stride))
        .ok_or(AnimationError::TruncatedPayload { codec, want_end: usize::MAX, blob_size: blob.len() })?;
    if rot_end > blob.len() {
        return Err(AnimationError::TruncatedPayload { codec, want_end: rot_end, blob_size: blob.len() });
    }

    let trans_start = header.base.translation_offset as usize;
    let trans_end = trans_start
        .checked_add(n_trans.saturating_mul(trans_stride))
        .ok_or(AnimationError::TruncatedPayload { codec, want_end: usize::MAX, blob_size: blob.len() })?;
    if trans_end > blob.len() {
        return Err(AnimationError::TruncatedPayload { codec, want_end: trans_end, blob_size: blob.len() });
    }

    let scale_start = header.base.scale_offset as usize;
    let scale_end = scale_start
        .checked_add(n_scale.saturating_mul(scale_stride))
        .ok_or(AnimationError::TruncatedPayload { codec, want_end: usize::MAX, blob_size: blob.len() })?;
    if scale_end > blob.len() {
        return Err(AnimationError::TruncatedPayload { codec, want_end: scale_end, blob_size: blob.len() });
    }

    let mut rotations = Vec::with_capacity(n_rot);
    for node in 0..n_rot {
        let mut frames_vec = Vec::with_capacity(frames);
        for f in 0..frames {
            let off = rot_start + node * rot_stride + f * quat_size;
            let q = if quat_8byte {
                RealQuaternion {
                    i: i16_to_unit(blob, off),
                    j: i16_to_unit(blob, off + 2),
                    k: i16_to_unit(blob, off + 4),
                    w: i16_to_unit(blob, off + 6),
                }
            } else {
                RealQuaternion {
                    i: f32_le(blob, off),
                    j: f32_le(blob, off + 4),
                    k: f32_le(blob, off + 8),
                    w: f32_le(blob, off + 12),
                }
            };
            frames_vec.push(q.normalized());
        }
        rotations.push(frames_vec);
    }

    let mut translations = Vec::with_capacity(n_trans);
    for node in 0..n_trans {
        let mut frames_vec = Vec::with_capacity(frames);
        for f in 0..frames {
            let off = trans_start + node * trans_stride + f * 12;
            frames_vec.push(RealPoint3d {
                x: f32_le(blob, off),
                y: f32_le(blob, off + 4),
                z: f32_le(blob, off + 8),
            });
        }
        translations.push(frames_vec);
    }

    let mut scales = Vec::with_capacity(n_scale);
    for node in 0..n_scale {
        let mut frames_vec = Vec::with_capacity(frames);
        for f in 0..frames {
            let off = scale_start + node * scale_stride + f * 4;
            frames_vec.push(f32_le(blob, off));
        }
        scales.push(frames_vec);
    }

    Ok(AnimationTracks {
        codec,
        frame_count,
        rotations,
        translations,
        scales,
    })
}


/// Slots 4 / 5 / 6 / 7 — `c_keyframe_codec_template`.
///
/// Layout, after the 48-byte [`KeyframeCodecHeader`]:
/// - Per-node `packed_data` u32 array, in order: rotation nodes,
///   translation nodes, scale nodes. Each entry encodes
///   `(time_offset << 12) | count` — `time_offset` is the index into
///   that component's time/payload tables where this node's keys
///   start; `count` is how many keys this node has.
/// - Time table for each component starts at the matching
///   `*_key_time_offset` from the header. Entries are u8 (slots 4/6)
///   or u16 (slots 5/7).
/// - Payload table for each component starts at the matching
///   `*_key_payload_offset` from the header. Entries are sizeof(elem):
///   8 bytes for the 4×i16 quaternion, 12 for `real_point3d`, 4 for
///   `float`.
///
/// Forward (slots 4/5) and reverse (slots 6/7) keyfinder variants
/// produce **bit-identical** byte layouts — the same decoder reads
/// both. (TagTool's `.Reverse()` workaround in
/// `ReverseKeyframeLightlyQuantizedCodec.Read` is a bug stemming from
/// not parsing `packed_data` properly; we don't replicate it.)
///
/// Output is densely interpolated to `frame_count` per node — short-arc
/// nlerp for quaternions, linear for translations and scales. Single-
/// key nodes hold the value across all frames; out-of-bracket frame
/// indices clamp to the first/last key.
fn decode_keyframe(
    blob: &[u8],
    codec: Codec,
    frame_count: u16,
    time_byte_size: usize,
) -> Result<AnimationTracks, AnimationError> {
    let header = KeyframeCodecHeader::from_bytes(blob)
        .ok_or(AnimationError::TruncatedHeader {
            codec, want: KeyframeCodecHeader::SIZE, have: blob.len(),
        })?;

    let n_rot = header.base.total_rotated_nodes as usize;
    let n_trans = header.base.total_translated_nodes as usize;
    let n_scale = header.base.total_scaled_nodes as usize;

    // Per-node packed_data array starts at offset 48 (right after
    // header). Order: rotation nodes, translation nodes, scale nodes.
    let packed_start = KeyframeCodecHeader::SIZE;
    let packed_total = n_rot + n_trans + n_scale;
    let packed_end = packed_start
        .checked_add(packed_total.saturating_mul(4))
        .ok_or(AnimationError::TruncatedPayload { codec, want_end: usize::MAX, blob_size: blob.len() })?;
    if packed_end > blob.len() {
        return Err(AnimationError::TruncatedPayload { codec, want_end: packed_end, blob_size: blob.len() });
    }

    // Inside `packed_end`, checked above.
    let read_packed = |idx: usize| -> (u32, u32) {
        let pd = u32_at(blob, packed_start + idx * 4, Le).unwrap_or(0);
        (pd >> 12, pd & 0xFFF) // (time_offset, key_count)
    };

    // Decode one component (rotations, translations, or scales) for
    // all of its nodes. Generic over element type via closures so
    // we don't repeat the per-node bracket-finding loop three times.
    /// What every component of the stream shares.
    #[derive(Clone, Copy)]
    struct KeyedStream<'a> {
        blob: &'a [u8],
        codec: Codec,
        frame_count: u16,
        time_byte_size: usize,
    }

    /// Where one component's key times and payloads start, and how big a key is.
    #[derive(Clone, Copy)]
    struct ComponentTables {
        time_table_start: usize,
        payload_table_start: usize,
        element_size: usize,
    }

    fn decode_component<T, F>(
        stream: KeyedStream<'_>,
        tables: ComponentTables,
        node_packs: impl Iterator<Item = (u32, u32)>,
        identity: T,
        read_element: impl Fn(&[u8], usize) -> T,
        interpolate: F,
    ) -> Result<Vec<Vec<T>>, AnimationError>
    where
        T: Clone,
        F: Fn(&T, &T, f32) -> T,
    {
        let KeyedStream { blob, codec, frame_count, time_byte_size } = stream;
        let ComponentTables { time_table_start, payload_table_start, element_size } = tables;
        let mut out = Vec::new();
        for (time_off, key_count) in node_packs {
            let key_count = key_count as usize;
            let frames_count = frame_count as usize;
            if key_count == 0 {
                out.push(vec![identity.clone(); frames_count]);
                continue;
            }
            let time_start = time_table_start + (time_off as usize) * time_byte_size;
            let time_end = time_start + key_count * time_byte_size;
            let payload_start = payload_table_start + (time_off as usize) * element_size;
            let payload_end = payload_start + key_count * element_size;
            if time_end > blob.len() || payload_end > blob.len() {
                return Err(AnimationError::TruncatedPayload {
                    codec, want_end: time_end.max(payload_end), blob_size: blob.len(),
                });
            }
            let read_time = |i: usize| -> u32 {
                let off = time_start + i * time_byte_size;
                // Inside `time_end`, checked above. The callers pass a width
                // of 1 or 2.
                match time_byte_size {
                    1 => u8_at(blob, off).map_or(0, u32::from),
                    _ => u16_at(blob, off, Le).map_or(0, u32::from),
                }
            };
            let read_value = |key_idx: usize| -> T {
                let off = payload_start + key_idx * element_size;
                read_element(blob, off)
            };

            let mut frames = Vec::with_capacity(frames_count);
            if key_count == 1 {
                let v = read_value(0);
                for _ in 0..frames_count { frames.push(v.clone()); }
                out.push(frames);
                continue;
            }

            // Bracket finder: largest i in [0, key_count) such that
            // time_table[i] <= frame_idx. Linear scan is fine — keys
            // per node are typically a handful, rarely more than ~30.
            for frame_idx in 0..frames_count as u32 {
                let mut bracket = 0usize;
                for i in 0..key_count {
                    if read_time(i) <= frame_idx { bracket = i; } else { break; }
                }
                if bracket == key_count - 1 {
                    frames.push(read_value(bracket));
                    continue;
                }
                let t_a = read_time(bracket) as f32;
                let t_b = read_time(bracket + 1) as f32;
                // Before the first key the bracket is still key 0 and `t`
                // would go negative, extrapolating; clamp to hold key 0.
                let t = if t_b > t_a { ((frame_idx as f32 - t_a) / (t_b - t_a)).max(0.0) } else { 0.0 };
                let va = read_value(bracket);
                let vb = read_value(bracket + 1);
                frames.push(interpolate(&va, &vb, t));
            }
            out.push(frames);
        }
        Ok(out)
    }

    let rot_packs: Vec<_> = (0..n_rot).map(read_packed).collect();
    let trans_packs: Vec<_> = (n_rot..n_rot + n_trans).map(read_packed).collect();
    let scale_packs: Vec<_> = (n_rot + n_trans..packed_total).map(read_packed).collect();

    let stream = KeyedStream { blob, codec, frame_count, time_byte_size };
    let rotations = decode_component(
        stream,
        ComponentTables {
            time_table_start: header.rotation_key_time_offset as usize,
            payload_table_start: header.rotation_key_payload_offset as usize,
            element_size: 8,
        },
        rot_packs.into_iter(),
        RealQuaternion::IDENTITY,
        |b, off| RealQuaternion {
            i: i16_to_unit(b, off),
            j: i16_to_unit(b, off + 2),
            k: i16_to_unit(b, off + 4),
            w: i16_to_unit(b, off + 6),
        }.normalized(),
        nlerp_short_arc,
    )?;
    let translations = decode_component(
        stream,
        ComponentTables {
            time_table_start: header.translation_key_time_offset as usize,
            payload_table_start: header.translation_key_payload_offset as usize,
            element_size: 12,
        },
        trans_packs.into_iter(),
        RealPoint3d::default(),
        |b, off| RealPoint3d {
            x: f32_le(b, off), y: f32_le(b, off + 4), z: f32_le(b, off + 8),
        },
        |a, b, t| RealPoint3d {
            x: a.x + (b.x - a.x) * t,
            y: a.y + (b.y - a.y) * t,
            z: a.z + (b.z - a.z) * t,
        },
    )?;
    let scales = decode_component(
        stream,
        ComponentTables {
            time_table_start: header.scale_key_time_offset as usize,
            payload_table_start: header.scale_key_payload_offset as usize,
            element_size: 4,
        },
        scale_packs.into_iter(),
        1.0f32,
        f32_le,
        |a, b, t| a + (b - a) * t,
    )?;

    Ok(AnimationTracks { codec, frame_count, rotations, translations, scales })
}


/// A reader over one codec stream. It seeks, so the curve decoder can mirror
/// Foundry's position-based read pattern: read forward, occasionally `skip(-6)` to
/// back up so the next keyframe's `p1` reads where the previous keyframe's `p2` was.
///
/// Two things beyond a position. It reads in a chosen byte order, so the same
/// traversal works on a stream an Xbox 360 build wrote; and it can record where
/// every multi-byte read landed. The recording is what lets a big-endian stream
/// be byte-swapped without a second copy of the traversal: run the decoder over
/// it, and the reads it made are exactly the words that need turning round.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
    endian: crate::Endian,
    /// `(offset, width)` per multi-byte read, when recording.
    reads: Option<Vec<(usize, u8)>>,
}
impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, endian: crate::Endian::Le, reads: None }
    }

    /// A cursor that reads big-endian and notes every word it reads.
    fn recording_be(data: &'a [u8]) -> Self {
        Self { data, pos: 0, endian: crate::Endian::Be, reads: Some(Vec::new()) }
    }

    fn note(&mut self, at: usize, width: u8) {
        if let Some(reads) = self.reads.as_mut() {
            reads.push((at, width));
        }
    }
    fn seek(&mut self, off: usize) -> Result<(), AnimationError> {
        if off > self.data.len() {
            return Err(AnimationError::TruncatedPayload {
                codec: Codec::Curve, want_end: off, blob_size: self.data.len(),
            });
        }
        self.pos = off; Ok(())
    }
    fn skip(&mut self, delta: i32) {
        if delta >= 0 { self.pos = self.pos.saturating_add(delta as usize); }
        else { self.pos = self.pos.saturating_sub((-delta) as usize); }
    }
    fn read_u8(&mut self) -> Result<u8, AnimationError> {
        let v = u8_at(self.data, self.pos).map_err(|_| self.truncated(1))?;
        let at = self.pos;
        self.pos += 1;
        // Noted even though a single byte never needs turning round --
        // `swap_one` ignores a width below two. What it buys is the ability to
        // ask what the walk never touched at all, which is the only way to
        // know whether a recorded swap covered the stream.
        self.note(at, 1);
        Ok(v)
    }
    fn truncated(&self, size: usize) -> AnimationError {
        AnimationError::TruncatedPayload {
            codec: Codec::Curve, want_end: self.pos.saturating_add(size), blob_size: self.data.len(),
        }
    }
    fn read_u16(&mut self) -> Result<u16, AnimationError> {
        let v = u16_at(self.data, self.pos, self.endian).map_err(|_| self.truncated(2))?;
        let at = self.pos;
        self.pos += 2;
        self.note(at, 2);
        Ok(v)
    }
    fn read_s16(&mut self) -> Result<i16, AnimationError> {
        Ok(self.read_u16()? as i16)
    }
    fn read_u32(&mut self) -> Result<u32, AnimationError> {
        let v = u32_at(self.data, self.pos, self.endian).map_err(|_| self.truncated(4))?;
        let at = self.pos;
        self.pos += 4;
        self.note(at, 4);
        Ok(v)
    }
    fn read_f32(&mut self) -> Result<f32, AnimationError> {
        Ok(f32::from_bits(self.read_u32()?))
    }
}

/// Where every multi-byte word sits in a big-endian Curve stream.
///
/// Runs the ordinary [`decode_curve`] walk over the stream with the cursor
/// reading big-endian and noting each word it reads. Nothing about the walk
/// changes, which is the point: a Curve stream's shape depends on values read
/// out of it -- key counts, per-node offsets, a flags bit that decides whether
/// frames are stored directly -- so the only reliable way to find its words is
/// to read it the way the decoder does. `None` when the stream will not walk,
/// which is the honest answer for a stream this cannot convert.
pub(crate) fn curve_word_offsets(
    blob: &[u8],
    codec: Codec,
    frame_count: u16,
    revised: bool,
) -> Option<Vec<(usize, u8)>> {
    let mut cursor = Cursor::recording_be(blob);
    decode_curve_inner(&mut cursor, codec, frame_count, revised).ok()?;
    let mut reads = cursor.reads.take()?;
    // The set of words to turn round, not the list of reads that were made.
    //
    // A keyframe segment ends by backing up six bytes so its `p2` becomes the
    // next segment's `p1`, so those words are read twice -- and a word swapped
    // twice is a word not swapped at all. It cost 18 of 83 streams measured
    // against the kit's own copies, and the engine halts in `curve_codec.cpp`
    // on the ones it hit.
    reads.sort_unstable();
    reads.dedup();
    Some(reads)
}

/// Slot 9 — Curve codec. Per-component (rotation/translation/scale),
/// each node has a packed payload starting at
/// `payload_data_offset + node_offset` (where `node_offset` is read
/// from a per-node u32 array right after the codec header).
///
/// Per-node payload header:
/// - u16 (unused), u16 key_count, u8 flags, u8 (unused), s16 (unused)
/// - For translation: + 4 f32 (offset_x/y/z, scale)
/// - For scale:       + 2 f32 (offset, scale)
///
/// If `flags & 1` is set, each frame stores a direct value. Otherwise,
/// `key_count` u8 deltas (cumulative-sum into keyframe indices) are
/// followed by per-frame curve segments. A keyframe segment is:
/// `p1 (i16s), tangent_bytes (4×u8 for quat / 3×u8 for vec / 1×u8 for
/// scalar), p2 (i16s)` — then the cursor backs up by `2 × element_size`
/// so `p2` becomes the next segment's `p1`. Frames between keyframes
/// are produced by cubic Hermite using the tangent bytes.
///
/// Quaternion decompression: input has 3 i16 values (i, j, w);
/// the missing component k is reconstructed via
/// `k = sqrt(max(1 - i² - j², 0))`, sign-flipped if `w < 0`, then
/// `w := 2|w| - 1` and all components scale by `sqrt(max(1 - w², 0))`
/// before final normalization. Mirrors Foundry's `_decompress_quat`.
fn decode_curve(
    mut c: Cursor<'_>,
    codec: Codec,
    frame_count: u16,
    revised: bool,
) -> Result<AnimationTracks, AnimationError> {
    decode_curve_inner(&mut c, codec, frame_count, revised)
}

fn decode_curve_inner(
    c: &mut Cursor<'_>,
    codec: Codec,
    frame_count: u16,
    revised: bool,
) -> Result<AnimationTracks, AnimationError> {
    let blob = c.data;
    if blob.len() < 32 {
        return Err(AnimationError::TruncatedHeader { codec, want: 32, have: blob.len() });
    }
    // The codec byte and the three node counts are single bytes and stay as
    // they are. The two words after them this decoder has no use for, but they
    // are read rather than skipped on purpose: a recording cursor turns a 360
    // stream round by noting the words it reads, so a word stepped over is a
    // word left big-endian for the engine to choke on. Sapien halts inside
    // `curve_codec.cpp` the moment such an animation plays.
    c.skip(4);
    c.read_u32()?; // unused here, not unused to the engine
    c.read_u32()?; // likewise
    let translation_data_offset = c.read_u32()? as usize;
    let scale_data_offset = c.read_u32()? as usize;
    let payload_data_offset = c.read_u32()? as usize;
    // `total compressed size`: read so a recording cursor turns it round,
    // but the stream's end comes from `data sizes`, not from here.
    c.read_u32()?;
    c.read_u32()?; // reserved/unused

    let count = |at: usize| u8_at(blob, at).map(usize::from).map_err(|_| AnimationError::TruncatedHeader { codec, want: 32, have: blob.len() });
    let (n_rot, n_trans, n_scale) = (count(1)?, count(2)?, count(3)?);
    let frames = frame_count as usize;

    // Per-rotation-node u32 offsets array sits right after the 32-byte
    // header (we're at position 32 now: skip 4, then seven u32 words).
    let mut rotation_offsets = Vec::with_capacity(n_rot);
    for _ in 0..n_rot { rotation_offsets.push(c.read_u32()? as usize); }

    let mut rotations = Vec::with_capacity(n_rot);
    for &node_off in &rotation_offsets {
        c.seek(payload_data_offset + node_off)?;
        rotations.push(read_curve_rotation_node(c, frames, revised)?);
    }

    let mut translations = Vec::with_capacity(n_trans);
    if n_trans > 0 {
        c.seek(payload_data_offset + translation_data_offset)?;
        let mut trans_offsets = Vec::with_capacity(n_trans);
        for _ in 0..n_trans { trans_offsets.push(c.read_u32()? as usize); }
        for &node_off in &trans_offsets {
            c.seek(payload_data_offset + node_off)?;
            translations.push(read_curve_translation_node(c, frames)?);
        }
    }

    let mut scales = Vec::with_capacity(n_scale);
    if n_scale > 0 {
        c.seek(payload_data_offset + scale_data_offset)?;
        let mut scale_offsets = Vec::with_capacity(n_scale);
        for _ in 0..n_scale { scale_offsets.push(c.read_u32()? as usize); }
        for &node_off in &scale_offsets {
            c.seek(payload_data_offset + node_off)?;
            scales.push(read_curve_scale_node(c, frames)?);
        }
    }

    // Position is now wherever the last per-node read left it; the
    Ok(AnimationTracks { codec, frame_count, rotations, translations, scales })
}

/// One entry of an extended block section (`s_extended_block_data_header`,
/// the `ik_chain_*` sections): a single component, sampled per frame. An
/// orientation spans three entries, rotation then translation then scale.
#[derive(Debug, Clone, PartialEq)]
pub enum ExtendedChannel {
    Rotation(Vec<RealQuaternion>),
    Translation(Vec<RealPoint3d>),
    /// A scale or a lone float (an effector weight).
    Scalar(Vec<f32>),
}

/// An extended block section's entries, decoded per frame. The header is a
/// codec byte, the entry count, then the offsets of an `i16` frame count and
/// an `i32` stream offset per entry; codec 1 entries are the curve codec's
/// own keyed streams, told apart by their first byte (`R`, `T`, `S`).
pub fn decode_extended_block(section: &[u8]) -> Result<Vec<ExtendedChannel>, AnimationError> {
    let mut c = Cursor::new(section);
    let codec = c.read_u8()?;
    let count = c.read_u8()? as usize;
    c.read_u16()?;
    let frame_counts = c.read_u32()? as usize;
    let offsets = c.read_u32()? as usize;
    if codec != 1 {
        return Err(AnimationError::UnsupportedExtendedCodec(codec));
    }
    let mut channels = Vec::with_capacity(count);
    for entry in 0..count {
        c.seek(frame_counts + 2 * entry)?;
        let frames = c.read_s16()?.max(0) as usize;
        c.seek(offsets + 4 * entry)?;
        let at = c.read_u32()? as usize;
        c.seek(at)?;
        let tag = *section.get(at).ok_or(AnimationError::TruncatedPayload {
            codec: Codec::Curve,
            want_end: at + 1,
            blob_size: section.len(),
        })?;
        channels.push(match tag {
            b'R' => ExtendedChannel::Rotation(read_curve_rotation_node(&mut c, frames, false)?),
            b'T' => ExtendedChannel::Translation(read_curve_translation_node(&mut c, frames)?),
            b'S' => ExtendedChannel::Scalar(read_curve_scale_node(&mut c, frames)?),
            other => return Err(AnimationError::UnknownExtendedChannel(other)),
        });
    }
    Ok(channels)
}

fn read_curve_rotation_node(c: &mut Cursor<'_>, frames: usize, revised: bool) -> Result<Vec<RealQuaternion>, AnimationError> {
    // Two bytes, not a word. The decoder has no use for either, so nothing
    // ever checked their width -- and the kit's own copy of the same
    // animation keeps them in the order the build wrote them, which a swap
    // undoes. `key_count` on the next line is a real word and does swap.
    c.read_u8()?;
    c.read_u8()?;
    let key_count = c.read_u16()? as usize;
    let flags = c.read_u8()?;
    c.read_u8()?; // unused
    c.read_u8()?; // likewise two bytes rather than a word
    c.read_u8()?;
    let keyframes = if flags & 1 == 0 { read_curve_keyframe_deltas(c, key_count)? } else { Vec::new() };

    let read_quat = |c: &mut Cursor<'_>| -> Result<RealQuaternion, AnimationError> {
        let v3 = c.read_s16()?;
        let v4 = c.read_s16()?;
        let v5 = c.read_s16()?;
        Ok(if revised {
            decompress_revised_quat(v3, v4, v5)
        } else {
            decompress_curve_quat(
                v3 as f32 / i16::MAX as f32,
                v4 as f32 / i16::MAX as f32,
                v5 as f32 / i16::MAX as f32,
            )
        })
    };

    let mut out = Vec::with_capacity(frames);
    let mut p1 = RealQuaternion::IDENTITY;
    let mut p2 = RealQuaternion::IDENTITY;
    let mut tangent_bytes = [0u8; 4];
    let mut current_kf = 0u32;
    let mut next_kf = 0u32;
    let mut keyframe_index = 0usize;
    for frame_index in 0..frames as u32 {
        let q = if flags & 1 != 0 {
            read_quat(c)?
        } else {
            if keyframes.get(keyframe_index) == Some(&frame_index)
                && frame_index < frames as u32 - 1
            {
                p1 = read_quat(c)?;
                tangent_bytes = [c.read_u8()?, c.read_u8()?, c.read_u8()?, c.read_u8()?];
                p2 = read_quat(c)?;
                current_kf = frame_index;
                next_kf = keyframes.get(keyframe_index + 1).copied().unwrap_or(current_kf + 1);
                keyframe_index += 1;
                c.skip(-6); // p2 becomes next segment's p1
            }
            let span = (next_kf.saturating_sub(current_kf) as f32).max(1.0);
            let t = (frame_index.saturating_sub(current_kf) as f32) / span;
            let (out_tangent, in_tangent) = nibble_tangents(tangent_bytes);
            let tan1 = curve_tangent_quat(out_tangent, p1, p2);
            let tan2 = curve_tangent_quat(in_tangent, p1, p2);
            curve_position_quat(t, tan1, tan2, p1, p2)
        };
        out.push(q);
    }
    Ok(out)
}

fn read_curve_translation_node(c: &mut Cursor<'_>, frames: usize) -> Result<Vec<RealPoint3d>, AnimationError> {
    // Two bytes, not a word. The decoder has no use for either, so nothing
    // ever checked their width -- and the kit's own copy of the same
    // animation keeps them in the order the build wrote them, which a swap
    // undoes. `key_count` on the next line is a real word and does swap.
    c.read_u8()?;
    c.read_u8()?;
    let key_count = c.read_u16()? as usize;
    let flags = c.read_u8()?;
    c.read_u8()?; // unused
    c.read_u8()?; // likewise two bytes rather than a word
    c.read_u8()?;
    let offset_x = c.read_f32()?;
    let offset_y = c.read_f32()?;
    let offset_z = c.read_f32()?;
    let scale = c.read_f32()?;
    let keyframes = if flags & 1 == 0 { read_curve_keyframe_deltas(c, key_count)? } else { Vec::new() };

    let mut out = Vec::with_capacity(frames);
    let mut p1 = RealPoint3d::default();
    let mut p2 = RealPoint3d::default();
    let mut tangent_bytes = [0u8; 3];
    let mut current_kf = 0u32;
    let mut next_kf = 0u32;
    let mut keyframe_index = 0usize;
    for frame_index in 0..frames as u32 {
        let v = if flags & 1 != 0 {
            RealPoint3d {
                x: c.read_s16()? as f32 / i16::MAX as f32,
                y: c.read_s16()? as f32 / i16::MAX as f32,
                z: c.read_s16()? as f32 / i16::MAX as f32,
            }
        } else {
            if keyframes.get(keyframe_index) == Some(&frame_index)
                && frame_index < frames as u32 - 1
            {
                let x1 = c.read_s16()? as f32 / i16::MAX as f32;
                let y1 = c.read_s16()? as f32 / i16::MAX as f32;
                let z1 = c.read_s16()? as f32 / i16::MAX as f32;
                tangent_bytes = [c.read_u8()?, c.read_u8()?, c.read_u8()?];
                let x2 = c.read_s16()? as f32 / i16::MAX as f32;
                let y2 = c.read_s16()? as f32 / i16::MAX as f32;
                let z2 = c.read_s16()? as f32 / i16::MAX as f32;
                p1 = RealPoint3d { x: x1, y: y1, z: z1 };
                p2 = RealPoint3d { x: x2, y: y2, z: z2 };
                current_kf = frame_index;
                next_kf = keyframes.get(keyframe_index + 1).copied().unwrap_or(current_kf + 1);
                keyframe_index += 1;
                c.skip(-6);
            }
            let span = (next_kf.saturating_sub(current_kf) as f32).max(1.0);
            let t = (frame_index.saturating_sub(current_kf) as f32) / span;
            let (out_tangent, in_tangent) = nibble_tangents(tangent_bytes);
            let tan1 = curve_tangent_vec(out_tangent, p1, p2);
            let tan2 = curve_tangent_vec(in_tangent, p1, p2);
            curve_position_vec(t, tan1, tan2, p1, p2)
        };
        out.push(RealPoint3d {
            x: scale * v.x + offset_x,
            y: scale * v.y + offset_y,
            z: scale * v.z + offset_z,
        });
    }
    Ok(out)
}

fn read_curve_scale_node(c: &mut Cursor<'_>, frames: usize) -> Result<Vec<f32>, AnimationError> {
    // Two bytes, not a word. The decoder has no use for either, so nothing
    // ever checked their width -- and the kit's own copy of the same
    // animation keeps them in the order the build wrote them, which a swap
    // undoes. `key_count` on the next line is a real word and does swap.
    c.read_u8()?;
    c.read_u8()?;
    let key_count = c.read_u16()? as usize;
    let flags = c.read_u8()?;
    c.read_u8()?;
    c.read_u8()?; // likewise two bytes rather than a word
    c.read_u8()?;
    let offset = c.read_f32()?;
    let scale = c.read_f32()?;
    let keyframes = if flags & 1 == 0 { read_curve_keyframe_deltas(c, key_count)? } else { Vec::new() };

    let mut out = Vec::with_capacity(frames);
    let mut p1 = 0.0f32;
    let mut p2 = 0.0f32;
    let mut tangent_byte = 0u8;
    let mut current_kf = 0u32;
    let mut next_kf = 0u32;
    let mut keyframe_index = 0usize;
    for frame_index in 0..frames as u32 {
        let v = if flags & 1 != 0 {
            c.read_s16()? as f32 / i16::MAX as f32
        } else {
            if keyframes.get(keyframe_index) == Some(&frame_index)
                && frame_index < frames as u32 - 1
            {
                p1 = c.read_s16()? as f32 / i16::MAX as f32;
                tangent_byte = c.read_u8()?;
                p2 = c.read_s16()? as f32 / i16::MAX as f32;
                current_kf = frame_index;
                next_kf = keyframes.get(keyframe_index + 1).copied().unwrap_or(current_kf + 1);
                keyframe_index += 1;
                c.skip(-2);
            }
            let span = (next_kf.saturating_sub(current_kf) as f32).max(1.0);
            let t = (frame_index.saturating_sub(current_kf) as f32) / span;
            let ([out_tangent], [in_tangent]) = nibble_tangents([tangent_byte]);
            let tan1 = curve_tangent_scalar(out_tangent, p1, p2);
            let tan2 = curve_tangent_scalar(in_tangent, p1, p2);
            curve_position_scalar(t, tan1, tan2, p1, p2)
        };
        out.push(v * scale + offset);
    }
    Ok(out)
}

/// Read `key_count` u8 keyframe deltas, prepended by an implicit 0,
/// cumulative-summed into absolute frame indices. Mirrors Foundry's
/// `_read_curve_keyframe_data`.
fn read_curve_keyframe_deltas(c: &mut Cursor<'_>, key_count: usize) -> Result<Vec<u32>, AnimationError> {
    let mut keyframes = Vec::with_capacity(key_count + 1);
    keyframes.push(0u32);
    let mut total = 0u32;
    for _ in 0..key_count {
        total = total.saturating_add(c.read_u8()? as u32);
        keyframes.push(total);
    }
    Ok(keyframes)
}

fn decompress_curve_quat(i: f32, j: f32, w: f32) -> RealQuaternion {
    let mut k = (1.0 - i * i - j * j).max(0.0).sqrt();
    if w < 0.0 { k = -k; }
    let w_unfolded = w.abs() * 2.0 - 1.0;
    let scale = (1.0 - w_unfolded * w_unfolded).max(0.0).sqrt();
    RealQuaternion { i: i * scale, j: j * scale, k: k * scale, w: w_unfolded }.normalized()
}

/// Slot 10 (RevisedCurve, H4-era) quaternion decompression. Stores 3
/// of 4 components as i16, with the low bit of each value stealing
/// metadata: bit 0 of `v3` flips the sign of the reconstructed
/// component; bits 0 of `v4` (×2) and `v5` together encode which of
/// the four output slots holds the reconstructed (largest-magnitude)
/// component. Components are scaled by `sqrt(0.5)` because the
/// largest-magnitude component is at most that value (when the other
/// three are equal in unit-length quaternions).
///
/// Implementation matches Foundry's `_decompress_revised_quat`
/// (`animation_resource.py:747`) using the "cache" rotation_layout
/// which is what MCC re-imports use. The "h4_source" layout is for
/// raw H4 source jmads (uncompiled .source variant) and isn't seen
/// in the MCC corpus.
#[allow(clippy::indexing_slicing, reason = "component_index is two bits and every index is masked to 0..=3 of a [_; 4]")]
fn decompress_revised_quat(v3: i16, v4: i16, v5: i16) -> RealQuaternion {
    const SQRT_HALF: f32 = 0.707_106_77;
    // Strip the low metadata bit from each value, preserving sign.
    let i = ((v3 & !1i16) as f32 / i16::MAX as f32) * SQRT_HALF;
    let j = ((v4 & !1i16) as f32 / i16::MAX as f32) * SQRT_HALF;
    let k = ((v5 & !1i16) as f32 / i16::MAX as f32) * SQRT_HALF;
    let mut missing = (1.0 - i * i - j * j - k * k).max(0.0).sqrt();
    if v3 & 1 != 0 { missing = -missing; }
    let component_index = ((v5 & 1) as usize) | ((2 * (v4 & 1)) as usize);
    // Cache layout: place i/j/k at offsets +1 / -2 / -1 from the
    // missing-component slot, mod 4. Indices are bounded to 0..=3.
    let mut output = [0.0f32; 4];
    output[(component_index + 1) & 3] = i;
    output[(component_index + 2) & 3] = j; // (-2 mod 4) == +2
    output[(component_index + 3) & 3] = k; // (-1 mod 4) == +3
    output[component_index] = missing;
    RealQuaternion { i: output[0], j: output[1], k: output[2], w: output[3] }.normalized()
}

/// Curve tangent for a single component. `tangent_signed` is the
/// nibble's signed value (0..=15 → -7..=8). Result is the Hermite
/// tangent used in `curve_position_scalar`.
fn curve_tangent_scalar(tangent_signed: i32, p1: f32, p2: f32) -> f32 {
    let t = tangent_signed as f32 / 7.0;
    t.abs() * (t * 0.3) + (p2 - p1)
}

/// A curve segment's tangent bytes as the two signed tangents each
/// component carries: the high nibble the first, the low nibble the second,
/// each `0..=15` read as `-7..=8`. Shared by the rotation, translation and
/// scale curve readers.
fn nibble_tangents<const N: usize>(bytes: [u8; N]) -> ([i32; N], [i32; N]) {
    (bytes.map(|b| i32::from(b >> 4) - 7), bytes.map(|b| i32::from(b & 0x0F) - 7))
}

fn curve_tangent_quat([it, jt, kt, wt]: [i32; 4], p1: RealQuaternion, p2: RealQuaternion) -> RealQuaternion {
    RealQuaternion {
        i: curve_tangent_scalar(it, p1.i, p2.i),
        j: curve_tangent_scalar(jt, p1.j, p2.j),
        k: curve_tangent_scalar(kt, p1.k, p2.k),
        w: curve_tangent_scalar(wt, p1.w, p2.w),
    }
}

fn curve_tangent_vec([xt, yt, zt]: [i32; 3], p1: RealPoint3d, p2: RealPoint3d) -> RealVector3d {
    RealVector3d {
        i: curve_tangent_scalar(xt, p1.x, p2.x),
        j: curve_tangent_scalar(yt, p1.y, p2.y),
        k: curve_tangent_scalar(zt, p1.z, p2.z),
    }
}

/// Cubic Hermite curve evaluation at `time` ∈ [0, 1].
fn curve_position_scalar(t: f32, tan1: f32, tan2: f32, p1: f32, p2: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    let h1 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h2 = t3 - 2.0 * t2 + t;
    let h3 = 3.0 * t2 - 2.0 * t3;
    let h4 = t3 - t2;
    h1 * p1 + h2 * tan1 + h3 * p2 + h4 * tan2
}

fn curve_position_quat(t: f32, tan1: RealQuaternion, tan2: RealQuaternion, p1: RealQuaternion, p2: RealQuaternion) -> RealQuaternion {
    RealQuaternion {
        i: curve_position_scalar(t, tan1.i, tan2.i, p1.i, p2.i),
        j: curve_position_scalar(t, tan1.j, tan2.j, p1.j, p2.j),
        k: curve_position_scalar(t, tan1.k, tan2.k, p1.k, p2.k),
        w: curve_position_scalar(t, tan1.w, tan2.w, p1.w, p2.w),
    }
    .normalized()
}

fn curve_position_vec(t: f32, tan1: RealVector3d, tan2: RealVector3d, p1: RealPoint3d, p2: RealPoint3d) -> RealPoint3d {
    RealPoint3d {
        x: curve_position_scalar(t, tan1.i, tan2.i, p1.x, p2.x),
        y: curve_position_scalar(t, tan1.j, tan2.j, p1.y, p2.y),
        z: curve_position_scalar(t, tan1.k, tan2.k, p1.z, p2.z),
    }
}

/// Short-arc normalized lerp for unit quaternions, over
/// [`RealQuaternion::nlerp`]. Mirrors the H3 binary's
/// `fast_short_arc_quaternion_interpolate_and_normalize`.
fn nlerp_short_arc(a: &RealQuaternion, b: &RealQuaternion, t: f32) -> RealQuaternion {
    a.nlerp(*b, t)
}

/// The animated codec stream's size as an H3 `data sizes` struct records
/// it: `compressed_data`, the stream right after the static one, or
/// `uncompressed_data` where an animation has no compressed stream.
/// `None` when neither is set.
fn h3_recorded_animated_size(sizes: &PackedDataSizes) -> Option<usize> {
    [sizes.get("compressed_data"), sizes.get("uncompressed_data")]
        .into_iter()
        .find(|&size| size > 0)
        .map(|size| size as usize)
}

/// Decode a little-endian int16 quaternion component with
/// [`dequantize_i16`], as the H3 binary's
/// `c_quantized_quaternion_8byte::decompress` does.
///
/// The element readers below run inside per-frame loops whose callers have
/// already checked the whole region against the blob, so a read past the end
/// cannot happen there; should one, it reads zero rather than panicking.
#[inline]
fn i16_to_unit(blob: &[u8], off: usize) -> f32 {
    i16_at(blob, off, Le).map_or(0.0, dequantize_i16)
}

/// A little-endian `f32` element; see [`i16_to_unit`] for why it reads zero
/// past the end.
#[inline]
fn f32_le(blob: &[u8], off: usize) -> f32 {
    f32_at(blob, off, Le).unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tangent byte's high nibble is the first tangent and its low nibble
    /// the second, each read as `-7..=8`.
    #[test]
    fn tangent_nibbles_split_high_then_low() {
        assert_eq!(nibble_tangents([0x0F, 0x70, 0x87]), ([-7, 0, 1], [8, -7, 0]));
    }

    #[test]
    fn a_stream_that_fails_to_decode_is_not_reported_as_unsupported() {
        let (tracks, status) =
            try_animated(Codec::Curve, || Err(AnimationError::NoCodecPayload));
        assert!(tracks.is_none());
        assert!(matches!(status, AnimatedStreamStatus::Failed(Codec::Curve, _)), "{status:?}");
    }

    /// A negative `data sizes` field is refused before any offset is built
    /// from it. Cast to `usize` it wrapped into a huge section length, and
    /// summed after a valid static size it made a slice end before its start.
    #[test]
    fn a_negative_data_size_is_refused_rather_than_sliced() {
        let blob = [3u8; 64];
        let group = AnimationGroup {
            index: 0,
            name: None,
            animation_type: None,
            frame_info_type: None,
            frame_count: 1,
            loop_frame_index: 0,
            node_count: 1,
            node_list_checksum: 0,
            resource_group: 0,
            resource_group_member: 0,
            checksum: None,
            codec_frame_count: None,
            movement_type: None,
            data_sizes: Some(super::super::PackedDataSizes {
                fields: vec![
                    ("static_node_flags".into(), 0),
                    ("animated_node_flags".into(), -1),
                    ("blend_screen_data".into(), 0),
                ],
            }),
            codec_byte: Some(blob[0]),
            blob: &blob,
            world_relative: false,
            object_space_parents: Vec::new(),
            shared_static: None,
        };
        match group.decode() {
            Err(AnimationError::NegativeDataSize { field, value }) => {
                assert_eq!((field.as_str(), value), ("animated_node_flags", -1));
            }
            other => panic!("a negative size was decoded through: {:?}", other.map(|_| ())),
        }
    }

    /// An H3 animated stream that does not decode still has its size in
    /// `compressed_data`, so the node flags after it are found rather than
    /// dropped.
    #[test]
    fn an_h3_stream_that_does_not_decode_still_places_its_node_flags() {
        let mut blob = build_static(1, 0, 0);
        let static_len = blob.len();
        // An animated stream in a codec byte no decoder knows.
        blob.extend_from_slice(&[0xEE; 8]);
        // Static flags (node 0 rotation), then animated flags (none).
        blob.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        blob.extend_from_slice(&[0; 12]);
        let group = AnimationGroup {
            index: 0,
            name: None,
            animation_type: None,
            frame_info_type: None,
            frame_count: 1,
            loop_frame_index: 0,
            node_count: 1,
            node_list_checksum: 0,
            resource_group: 0,
            resource_group_member: 0,
            checksum: None,
            codec_frame_count: None,
            movement_type: None,
            data_sizes: Some(super::super::PackedDataSizes {
                fields: vec![
                    ("static_node_flags".into(), 12),
                    ("animated_node_flags".into(), 12),
                    ("movement_data".into(), 0),
                    ("pill_offset_data".into(), 0),
                    ("default_data".into(), static_len as i64),
                    ("uncompressed_data".into(), 0),
                    ("compressed_data".into(), 8),
                ],
            }),
            codec_byte: Some(blob[0]),
            blob: &blob,
            world_relative: false,
            object_space_parents: Vec::new(),
            shared_static: None,
        };
        let clip = group.decode().expect("decodes");
        assert!(matches!(clip.animated_status, AnimatedStreamStatus::Unknown(0xEE)), "{:?}", clip.animated_status);
        assert!(clip.node_flags.is_some(), "the flags after an undecoded stream were dropped");
    }

    /// H3's static codec size is `default_data`, not its first field (the
    /// static node flags). With no static flags but a static stream, the
    /// rest pose is still decoded.
    #[test]
    fn an_h3_static_stream_is_found_by_its_default_data_size() {
        let blob = build_static(1, 0, 0);
        let group = AnimationGroup {
            index: 0,
            name: None,
            animation_type: None,
            frame_info_type: None,
            frame_count: 1,
            loop_frame_index: 0,
            node_count: 1,
            node_list_checksum: 0,
            resource_group: 0,
            resource_group_member: 0,
            checksum: None,
            codec_frame_count: None,
            movement_type: None,
            data_sizes: Some(super::super::PackedDataSizes {
                fields: vec![
                    ("static_node_flags".into(), 0),
                    ("animated_node_flags".into(), 0),
                    ("movement_data".into(), 0),
                    ("pill_offset_data".into(), 0),
                    ("default_data".into(), blob.len() as i64),
                    ("uncompressed_data".into(), 0),
                    ("compressed_data".into(), 0),
                ],
            }),
            codec_byte: Some(blob[0]),
            blob: &blob,
            world_relative: false,
            object_space_parents: Vec::new(),
            shared_static: None,
        };
        let clip = group.decode().expect("decodes");
        assert_eq!(clip.static_tracks.rotations.len(), 1);
    }

    /// Halo 2's positional sizes hand the decoder the compressed block as
    /// the animated stream, yet still add up to the whole blob: the
    /// uncompressed mirror rides at the end, past what the decoder reads.
    #[test]
    fn halo2_sizes_total_the_blob_with_both_animated_blocks() {
        let sizes = super::super::h2_positional_sizes(10, 50, 30, 2, 3, 4, 5);
        assert_eq!(sizes.layout(), SizeLayout::Halo2);
        assert_eq!(sizes.fields[1].1, 30, "the compressed block is the animated stream");
        assert_eq!(sizes.total(), 10 + 30 + 2 + 3 + 4 + 5 + 50);
        let only_uncompressed = super::super::h2_positional_sizes(10, 50, 0, 2, 3, 4, 5);
        assert_eq!(only_uncompressed.fields[1].1, 50);
        assert_eq!(only_uncompressed.total(), 10 + 50 + 2 + 3 + 4 + 5);
    }

    /// A node count past 127 is a count, whether the schema stores it as a
    /// byte (Halo 4) or as a char that reads back negative.
    #[test]
    fn a_node_count_past_127_stays_positive() {
        assert_eq!(super::super::node_count_byte(200), 200);
        assert_eq!(super::super::node_count_byte(-56), 200);
        assert_eq!(super::super::node_count_byte(5), 5);
    }

    /// A Reach-layout blob with empty static and animated sections starts
    /// with some other section's byte, which is not a codec: it decodes to
    /// no animated stream rather than failing as an unknown codec.
    #[test]
    fn empty_codec_sections_do_not_read_byte_zero_as_a_codec() {
        let blob = [0xFFu8; 8];
        let group = AnimationGroup {
            index: 0,
            name: None,
            animation_type: None,
            frame_info_type: None,
            frame_count: 1,
            loop_frame_index: 0,
            node_count: 1,
            node_list_checksum: 0,
            resource_group: 0,
            resource_group_member: 0,
            checksum: None,
            codec_frame_count: None,
            movement_type: None,
            data_sizes: Some(super::super::PackedDataSizes {
                fields: vec![
                    ("static_node_flags".into(), 0),
                    ("animated_node_flags".into(), 0),
                    ("blend_screen_data".into(), 0),
                ],
            }),
            codec_byte: Some(blob[0]),
            blob: &blob,
            world_relative: false,
            object_space_parents: Vec::new(),
            shared_static: None,
        };
        let clip = group.decode().expect("no codec byte to refuse");
        assert!(matches!(clip.animated_status, AnimatedStreamStatus::NoAnimatedStream), "{:?}", clip.animated_status);
    }

    /// A Halo 4 shared-static section whose index table runs past it is an
    /// error, not "no rest pose": the static bones would otherwise fall back
    /// to the render model's pose without a word.
    #[test]
    fn a_truncated_shared_static_section_is_an_error() {
        let mut blob = vec![0u8; 40];
        blob[0] = Codec::SharedStatic as u8;
        blob[1] = 30; // 30 rotation indices from byte 32: far past 40 bytes.
        let group = AnimationGroup {
            index: 0,
            name: None,
            animation_type: None,
            frame_info_type: None,
            frame_count: 1,
            loop_frame_index: 0,
            node_count: 1,
            node_list_checksum: 0,
            resource_group: 0,
            resource_group_member: 0,
            checksum: None,
            codec_frame_count: None,
            movement_type: None,
            data_sizes: Some(super::super::PackedDataSizes {
                fields: vec![
                    ("static_node_flags".into(), 0),
                    ("animated_node_flags".into(), 0),
                    ("blend_screen_data".into(), 0),
                    ("compressed_static_pose".into(), 40),
                ],
            }),
            codec_byte: Some(blob[0]),
            blob: &blob,
            world_relative: false,
            object_space_parents: Vec::new(),
            shared_static: Some(std::sync::Arc::new(super::super::SharedStaticPool::default())),
        };
        match group.packed().decode_shared_static() {
            Err(AnimationError::TruncatedPayload { codec: Codec::SharedStatic, .. }) => {}
            other => panic!("a truncated section read as {:?}", other.map(|t| t.is_some())),
        }
        // With no pool there is simply no shared static.
        let none = AnimationGroup { shared_static: None, ..group };
        assert!(matches!(none.packed().decode_shared_static(), Ok(None)));
    }

    /// Two nodes over three frames, node after node; a section that says more
    /// than it holds is none.
    #[test]
    fn object_space_offsets_are_node_by_node() {
        let (nodes, frames) = (2usize, 3usize);
        let mut section = vec![0u8; 16];
        section[0] = nodes as u8;
        section[4..8].copy_from_slice(&12u32.to_le_bytes());
        section[8..12].copy_from_slice(&16u32.to_le_bytes());
        section[12..14].copy_from_slice(&7u16.to_le_bytes());
        section[14..16].copy_from_slice(&9u16.to_le_bytes());
        for element in 0..nodes * frames {
            for value in [0.0, 0.0, 0.0, 1.0, element as f32, 0.0, 0.0, 2.0f32] {
                section.extend_from_slice(&value.to_le_bytes());
            }
        }
        let read = read_object_space_offsets(&section, frames).expect("the section is whole");
        assert_eq!(*read.nodes, [7, 9]);
        assert_eq!(read.frames.len(), 6);
        let of_node_9_in_frame_1 = read.frames[frames + 1];
        assert_eq!(of_node_9_in_frame_1.translation.x, 4.0);
        assert_eq!((of_node_9_in_frame_1.rotation.w, of_node_9_in_frame_1.scale), (1.0, 2.0));
        assert_eq!(read_object_space_offsets(&section, frames + 1), None);
        assert_eq!(read_object_space_offsets(&[0; 12], frames), None);
    }

    /// A stored rotation stride shorter than one node's frames is refused,
    /// rather than reading the last node's later frames past the blob.
    #[test]
    fn a_stride_shorter_than_its_frames_is_refused_not_read_past_the_end() {
        // One rotated node, three 8-byte frames, but a stored stride of 8.
        let mut blob = vec![0u8; 40];
        blob[1] = 1;
        blob[20..24].copy_from_slice(&8u32.to_le_bytes());
        blob[12..16].copy_from_slice(&40u32.to_le_bytes());
        blob[16..20].copy_from_slice(&40u32.to_le_bytes());
        match decode_fullframe(&blob, Codec::UncompressedAnimated, 3, true) {
            Err(AnimationError::TruncatedPayload { .. }) => {}
            other => panic!("a short stride decoded: {:?}", other.map(|_| ())),
        }
        // The same blob read as one frame fits.
        assert!(decode_fullframe(&blob, Codec::UncompressedAnimated, 1, true).is_ok());
    }

    #[test]
    fn angle_axis_quat_identity_for_zero() {
        let q = angle_axis_quat(0.0, 0.0, 0.0);
        assert_eq!(q.to_array(), RealQuaternion::IDENTITY.to_array());
    }

    #[test]
    fn angle_axis_quat_matches_yaw_about_z() {
        // An angle-axis vector of magnitude θ about +Z equals a yaw quat.
        let theta = 0.7_f32;
        let aa = angle_axis_quat(0.0, 0.0, theta);
        let yaw = RealQuaternion::from_yaw(theta);
        for (a, b) in aa.to_array().iter().zip(yaw.to_array().iter()) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    /// Build a synthetic uncompressed_static blob with
    /// (n_rot, n_trans, n_scale) nodes, tightly packed.
    fn build_static(n_rot: u8, n_trans: u8, n_scale: u8) -> Vec<u8> {
        let rot_start = FullframeCodecHeader::SIZE;
        let trans_start = rot_start + (n_rot as usize) * 8;
        let scale_start = trans_start + (n_trans as usize) * 12;
        let total = scale_start + (n_scale as usize) * 4;

        let mut out = vec![0u8; total];
        out[0] = Codec::UncompressedStatic as u8;
        out[1] = n_rot;
        out[2] = n_trans;
        out[3] = n_scale;
        // error_value (4..8), compression_rate (8..12) left as 0.
        out[12..16].copy_from_slice(&(trans_start as u32).to_le_bytes());
        out[16..20].copy_from_slice(&(scale_start as u32).to_le_bytes());
        // strides
        out[20..24].copy_from_slice(&8u32.to_le_bytes());
        out[24..28].copy_from_slice(&12u32.to_le_bytes());
        out[28..32].copy_from_slice(&4u32.to_le_bytes());
        out
    }

    /// Build a synthetic slot-3 (8byte_quantized_rotation_only) blob
    /// with per-frame strides. Same header shape as static but with
    /// `frame_count` frames per node.
    fn build_animated_8byte(n_rot: u8, n_trans: u8, n_scale: u8, frame_count: u16) -> Vec<u8> {
        let f = frame_count as usize;
        let rot_start = FullframeCodecHeader::SIZE;
        let trans_start = rot_start + (n_rot as usize) * 8 * f;
        let scale_start = trans_start + (n_trans as usize) * 12 * f;
        let total = scale_start + (n_scale as usize) * 4 * f;

        let mut out = vec![0u8; total];
        out[0] = Codec::EightByteQuantizedRotationOnly as u8;
        out[1] = n_rot;
        out[2] = n_trans;
        out[3] = n_scale;
        out[12..16].copy_from_slice(&(trans_start as u32).to_le_bytes());
        out[16..20].copy_from_slice(&(scale_start as u32).to_le_bytes());
        out[20..24].copy_from_slice(&((8 * f) as u32).to_le_bytes());
        out[24..28].copy_from_slice(&((12 * f) as u32).to_le_bytes());
        out[28..32].copy_from_slice(&((4 * f) as u32).to_le_bytes());
        out
    }

    #[test]
    fn empty_animation_decodes() {
        let blob = build_static(0, 0, 0);
        let tracks = decode_uncompressed_static(&blob).unwrap();
        assert_eq!(tracks.frame_count, 1);
        assert!(tracks.rotations.is_empty());
        assert!(tracks.translations.is_empty());
        assert!(tracks.scales.is_empty());
    }

    #[test]
    fn one_node_identity_quaternion() {
        let mut blob = build_static(1, 0, 0);
        // Identity quat: (0, 0, 0, 1) = i16 (0, 0, 0, 32767).
        blob[32..34].copy_from_slice(&0i16.to_le_bytes());
        blob[34..36].copy_from_slice(&0i16.to_le_bytes());
        blob[36..38].copy_from_slice(&0i16.to_le_bytes());
        blob[38..40].copy_from_slice(&i16::MAX.to_le_bytes());
        let tracks = decode_uncompressed_static(&blob).unwrap();
        let q = tracks.rotations[0][0];
        assert!((q.i.abs()) < 1e-6);
        assert!((q.j.abs()) < 1e-6);
        assert!((q.k.abs()) < 1e-6);
        assert!((q.w - 1.0).abs() < 1e-6);
    }

    /// Regression: in MCC-authored static codecs, the stride fields
    /// at header bytes 20/24/28 are left zero — TagTool/Foundry both
    /// ignore them and read sequential elements. Before the fix our
    /// decoder used the stored stride (=0) and read offset 32 for
    /// every node, returning identity for all rotations. This test
    /// builds a static blob with stride=0 and expects each bone to
    /// receive its own quaternion.
    #[test]
    fn static_stride_zero_falls_back_to_elem_size() {
        let mut blob = build_static(3, 0, 0);
        // Wipe the stride fields the on-disk way.
        blob[20..32].fill(0);
        // Three distinct quaternions: bone 0 = (0,0,0,1), bone 1 = (1,0,0,0), bone 2 = (0,1,0,0).
        // Encoded as i16/32767 → 0 / 32767 / 0.
        let mk = |i: i16, j: i16, k: i16, w: i16| {
            [i.to_le_bytes(), j.to_le_bytes(), k.to_le_bytes(), w.to_le_bytes()].concat()
        };
        blob[32..40].copy_from_slice(&mk(0, 0, 0, i16::MAX));
        blob[40..48].copy_from_slice(&mk(i16::MAX, 0, 0, 0));
        blob[48..56].copy_from_slice(&mk(0, i16::MAX, 0, 0));

        let tracks = decode_uncompressed_static(&blob).unwrap();
        assert_eq!(tracks.rotations.len(), 3);
        let q0 = tracks.rotations[0][0];
        let q1 = tracks.rotations[1][0];
        let q2 = tracks.rotations[2][0];
        assert!(q0.w > 0.99 && q0.i.abs() < 1e-3, "bone 0 should be identity-ish, got {q0:?}");
        assert!(q1.i > 0.99 && q1.w.abs() < 1e-3, "bone 1 should have i≈1, got {q1:?}");
        assert!(q2.j > 0.99 && q2.w.abs() < 1e-3, "bone 2 should have j≈1, got {q2:?}");
    }

    #[test]
    fn translation_uses_header_offset_not_implicit() {
        let mut blob = build_static(2, 1, 0);
        // A 16-byte gap of 9.0s between the rotations and the stored
        // translation offset, so a reader that starts translations right
        // after the rotations reads the gap, not the values.
        let implicit = crate::io::slice::u32_at(&blob, 12, crate::io::Endian::Le).unwrap() as usize;
        let gap: Vec<u8> = (0..4).flat_map(|_| 9.0f32.to_le_bytes()).collect();
        blob.splice(implicit..implicit, gap);
        let trans_off = implicit + 16;
        blob[12..16].copy_from_slice(&(trans_off as u32).to_le_bytes());
        let scale_off = crate::io::slice::u32_at(&blob, 16, crate::io::Endian::Le).unwrap() + 16;
        blob[16..20].copy_from_slice(&scale_off.to_le_bytes());
        blob[trans_off..trans_off + 4].copy_from_slice(&1.5f32.to_le_bytes());
        blob[trans_off + 4..trans_off + 8].copy_from_slice(&(-2.0f32).to_le_bytes());
        blob[trans_off + 8..trans_off + 12].copy_from_slice(&3.25f32.to_le_bytes());
        let tracks = decode_uncompressed_static(&blob).unwrap();
        let t = tracks.translations[0][0];
        assert_eq!(t.x, 1.5);
        assert_eq!(t.y, -2.0);
        assert_eq!(t.z, 3.25);
    }

    /// Every `[node][frame]` of a fullframe stream reads its own value, so a
    /// frame-major reading (or a node stride mistaken for a frame step) of
    /// the rotation, translation or scale blocks fails.
    #[test]
    fn a_fullframe_stream_is_read_node_major_for_every_component() {
        let frames = 3usize;
        let mut blob = build_animated_8byte(2, 2, 2, frames as u16);
        let trans_start = crate::io::slice::u32_at(&blob, 12, crate::io::Endian::Le).unwrap() as usize;
        let scale_start = crate::io::slice::u32_at(&blob, 16, crate::io::Endian::Le).unwrap() as usize;
        // A value naming (node, frame): 1..=6 for the two nodes' three frames.
        let tag = |node: usize, frame: usize| (node * frames + frame + 1) as f32;
        for node in 0..2 {
            for frame in 0..frames {
                let rot = FullframeCodecHeader::SIZE + (node * frames + frame) * 8;
                blob[rot..rot + 2].copy_from_slice(&((tag(node, frame) * 1000.0) as i16).to_le_bytes());
                blob[rot + 6..rot + 8].copy_from_slice(&20000i16.to_le_bytes());
                let t = trans_start + (node * frames + frame) * 12;
                blob[t..t + 4].copy_from_slice(&tag(node, frame).to_le_bytes());
                blob[t + 4..t + 8].copy_from_slice(&(-tag(node, frame)).to_le_bytes());
                blob[t + 8..t + 12].copy_from_slice(&(tag(node, frame) * 2.0).to_le_bytes());
                let sc = scale_start + (node * frames + frame) * 4;
                blob[sc..sc + 4].copy_from_slice(&(10.0 + tag(node, frame)).to_le_bytes());
            }
        }
        let tracks =
            decode_fullframe(&blob, Codec::EightByteQuantizedRotationOnly, frames as u16, true).unwrap();
        for node in 0..2 {
            for frame in 0..frames {
                let want = tag(node, frame);
                let q = tracks.rotations[node][frame];
                assert!((q.i / q.w - want * 1000.0 / 20000.0).abs() < 1e-4, "rotation [{node}][{frame}]");
                let t = tracks.translations[node][frame];
                assert_eq!((t.x, t.y, t.z), (want, -want, want * 2.0), "translation [{node}][{frame}]");
                assert_eq!(tracks.scales[node][frame], 10.0 + want, "scale [{node}][{frame}]");
            }
        }
    }

    /// A fullframe stream with zero strides is measured the way the decoder
    /// reads it, `elem_size × frames` a node, so the flag table after it is
    /// found where it starts.
    #[test]
    fn a_zero_stride_stream_is_measured_as_the_decoder_reads_it() {
        let mut blob = build_animated_8byte(2, 1, 1, 3);
        blob[20..32].fill(0);
        assert_eq!(
            animated_codec_stream_size(&blob, Codec::EightByteQuantizedRotationOnly, 3),
            Some(blob.len())
        );
        assert!(decode_fullframe(&blob, Codec::EightByteQuantizedRotationOnly, 3, true).is_ok());
    }

    /// Build a fullframe blob with raw 16-byte real_quaternions
    /// (slots 2 / 8). Same shape as the 8byte builder but with
    /// 16-byte rotation strides.
    fn build_animated_raw_quat(n_rot: u8, frame_count: u16) -> Vec<u8> {
        let f = frame_count as usize;
        let rot_start = FullframeCodecHeader::SIZE;
        let trans_start = rot_start + (n_rot as usize) * 16 * f;
        let scale_start = trans_start;
        let total = scale_start;
        let mut out = vec![0u8; total];
        out[0] = Codec::BlendScreen as u8;
        out[1] = n_rot;
        out[12..16].copy_from_slice(&(trans_start as u32).to_le_bytes());
        out[16..20].copy_from_slice(&(scale_start as u32).to_le_bytes());
        out[20..24].copy_from_slice(&((16 * f) as u32).to_le_bytes());
        out[24..28].copy_from_slice(&0u32.to_le_bytes());
        out[28..32].copy_from_slice(&0u32.to_le_bytes());
        out
    }

    #[test]
    fn animated_raw_quat_per_frame() {
        // 1 rotated node, 2 frames, raw f32 quaternions.
        let mut blob = build_animated_raw_quat(1, 2);
        // Frame 0: identity.
        blob[32..36].copy_from_slice(&0.0f32.to_le_bytes());
        blob[36..40].copy_from_slice(&0.0f32.to_le_bytes());
        blob[40..44].copy_from_slice(&0.0f32.to_le_bytes());
        blob[44..48].copy_from_slice(&1.0f32.to_le_bytes());
        // Frame 1: (0.5, 0.5, 0.5, 0.5) — already unit length.
        blob[48..52].copy_from_slice(&0.5f32.to_le_bytes());
        blob[52..56].copy_from_slice(&0.5f32.to_le_bytes());
        blob[56..60].copy_from_slice(&0.5f32.to_le_bytes());
        blob[60..64].copy_from_slice(&0.5f32.to_le_bytes());
        let tracks = decode_fullframe(&blob, Codec::BlendScreen, 2, /*quat_8byte=*/false).unwrap();
        assert_eq!(tracks.codec, Codec::BlendScreen);
        assert_eq!(tracks.frame_count, 2);
        let f0 = tracks.rotations[0][0];
        assert!((f0.w - 1.0).abs() < 1e-6);
        let f1 = tracks.rotations[0][1];
        assert!((f1.i - 0.5).abs() < 1e-6);
        assert!((f1.j - 0.5).abs() < 1e-6);
        assert!((f1.k - 0.5).abs() < 1e-6);
        assert!((f1.w - 0.5).abs() < 1e-6);
    }

    /// Build a synthetic keyframe blob with the given per-component
    /// node packs. Each `pack = (time_offset, key_count)` from the
    /// caller's perspective. Time entries (u8) and quaternion payloads
    /// are written tightly packed in the order rotation/translation/scale.
    fn build_keyframe_byte(
        rot_packs: &[(u32, u32)],
        rot_keys: &[(u8, [i16; 4])],     // (time, quat_components)
        trans_packs: &[(u32, u32)],
        trans_keys: &[(u8, [f32; 3])],
        scale_packs: &[(u32, u32)],
        scale_keys: &[(u8, f32)],
    ) -> Vec<u8> {
        let n_rot = rot_packs.len() as u8;
        let n_trans = trans_packs.len() as u8;
        let n_scale = scale_packs.len() as u8;
        let packed_count = (n_rot as usize) + (n_trans as usize) + (n_scale as usize);

        // Layout: header (48) | packed_data (packed_count*4)
        //       | rot times (rot_keys.len()*1) | trans times | scale times
        //       | rot payload (rot_keys.len()*8) | trans payload (n*12) | scale payload (n*4)
        let packed_start = 48;
        let rot_time_start = packed_start + packed_count * 4;
        let trans_time_start = rot_time_start + rot_keys.len();
        let scale_time_start = trans_time_start + trans_keys.len();
        let rot_payload_start = scale_time_start + scale_keys.len();
        let trans_payload_start = rot_payload_start + rot_keys.len() * 8;
        let scale_payload_start = trans_payload_start + trans_keys.len() * 12;
        let total = scale_payload_start + scale_keys.len() * 4;

        let mut out = vec![0u8; total];
        out[0] = Codec::ByteKeyframeLightlyQuantized as u8;
        out[1] = n_rot;
        out[2] = n_trans;
        out[3] = n_scale;
        // bytes 4..12 (error_value, compression_rate) left zero.
        // bytes 12..20 (translation_offset, scale_offset) — base
        // header fields not used by the keyframe decoder. Leave zero.
        out[20..24].copy_from_slice(&(rot_time_start as u32).to_le_bytes());
        out[24..28].copy_from_slice(&(trans_time_start as u32).to_le_bytes());
        out[28..32].copy_from_slice(&(scale_time_start as u32).to_le_bytes());
        out[32..36].copy_from_slice(&(rot_payload_start as u32).to_le_bytes());
        out[36..40].copy_from_slice(&(trans_payload_start as u32).to_le_bytes());
        out[40..44].copy_from_slice(&(scale_payload_start as u32).to_le_bytes());

        for (idx, &(t, c)) in rot_packs.iter().chain(trans_packs.iter()).chain(scale_packs.iter()).enumerate() {
            let pd = (t << 12) | (c & 0xFFF);
            out[packed_start + idx * 4..packed_start + idx * 4 + 4]
                .copy_from_slice(&pd.to_le_bytes());
        }

        for (i, (t, _)) in rot_keys.iter().enumerate() { out[rot_time_start + i] = *t; }
        for (i, (t, _)) in trans_keys.iter().enumerate() { out[trans_time_start + i] = *t; }
        for (i, (t, _)) in scale_keys.iter().enumerate() { out[scale_time_start + i] = *t; }

        for (i, (_, q)) in rot_keys.iter().enumerate() {
            let off = rot_payload_start + i * 8;
            out[off..off + 2].copy_from_slice(&q[0].to_le_bytes());
            out[off + 2..off + 4].copy_from_slice(&q[1].to_le_bytes());
            out[off + 4..off + 6].copy_from_slice(&q[2].to_le_bytes());
            out[off + 6..off + 8].copy_from_slice(&q[3].to_le_bytes());
        }
        for (i, (_, p)) in trans_keys.iter().enumerate() {
            let off = trans_payload_start + i * 12;
            out[off..off + 4].copy_from_slice(&p[0].to_le_bytes());
            out[off + 4..off + 8].copy_from_slice(&p[1].to_le_bytes());
            out[off + 8..off + 12].copy_from_slice(&p[2].to_le_bytes());
        }
        for (i, (_, s)) in scale_keys.iter().enumerate() {
            let off = scale_payload_start + i * 4;
            out[off..off + 4].copy_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn keyframe_single_key_constant() {
        // One rotated node with a single key — value held across all
        // frames regardless of frame_count.
        let blob = build_keyframe_byte(
            &[(0, 1)],
            &[(0, [0, 0, 0, i16::MAX])], // identity quat at time 0
            &[], &[], &[], &[],
        );
        let tracks = decode_keyframe(&blob, Codec::ByteKeyframeLightlyQuantized, 5, 1).unwrap();
        assert_eq!(tracks.rotations.len(), 1);
        assert_eq!(tracks.rotations[0].len(), 5);
        for q in &tracks.rotations[0] {
            assert!((q.w - 1.0).abs() < 1e-6);
        }

        // Identity is also what an empty node is filled with, so a
        // non-identity key is what shows the one key is held on every
        // frame rather than only the first.
        let blob = build_keyframe_byte(&[], &[], &[(0, 1)], &[(0, [1.5, -2.0, 3.25])], &[], &[]);
        let tracks = decode_keyframe(&blob, Codec::ByteKeyframeLightlyQuantized, 5, 1).unwrap();
        assert_eq!(tracks.translations[0].len(), 5);
        for t in &tracks.translations[0] {
            assert!(
                (t.x - 1.5).abs() < 1e-6 && (t.y + 2.0).abs() < 1e-6 && (t.z - 3.25).abs() < 1e-6,
                "{t:?}"
            );
        }
    }

    #[test]
    fn keyframe_two_keys_lerp() {
        // Translation node with keys at frames 0 and 4: (0,0,0) → (4,0,0).
        // Frame 2 should land halfway: (2, 0, 0).
        let blob = build_keyframe_byte(
            &[],
            &[],
            &[(0, 2)],
            &[(0, [0.0, 0.0, 0.0]), (4, [4.0, 0.0, 0.0])],
            &[], &[],
        );
        let tracks = decode_keyframe(&blob, Codec::ByteKeyframeLightlyQuantized, 5, 1).unwrap();
        let t = &tracks.translations[0];
        assert!((t[0].x - 0.0).abs() < 1e-6);
        assert!((t[2].x - 2.0).abs() < 1e-6);
        assert!((t[4].x - 4.0).abs() < 1e-6);
    }

    #[test]
    fn keyframe_packed_data_skips_to_correct_node() {
        // Two rotated nodes stored out of order: node 0's one key is at
        // time_offset 1 and node 1's at 0. Each node must read the key its
        // own time_offset names; a decoder that walks keys in node order
        // (or by a running sum of counts) swaps them.
        let blob = build_keyframe_byte(
            &[(1, 1), (0, 1)],
            &[
                (0, [i16::MAX, 0, 0, 0]),     // key 0, node 1's: (1, 0, 0, 0)
                (0, [0, 0, 0, i16::MAX]),     // key 1, node 0's: identity
            ],
            &[], &[], &[], &[],
        );
        let tracks = decode_keyframe(&blob, Codec::ByteKeyframeLightlyQuantized, 1, 1).unwrap();
        assert!((tracks.rotations[0][0].w - 1.0).abs() < 1e-6);
        assert!((tracks.rotations[1][0].i - 1.0).abs() < 1e-6);
    }

    #[test]
    fn keyframe_clamp_past_last_key() {
        // Single translation node, keys at time 0 and 2. Frame 4 (past
        // last key) should clamp to the last key's value, not extrapolate.
        let blob = build_keyframe_byte(
            &[],
            &[],
            &[(0, 2)],
            &[(0, [0.0, 0.0, 0.0]), (2, [2.0, 0.0, 0.0])],
            &[], &[],
        );
        let tracks = decode_keyframe(&blob, Codec::ByteKeyframeLightlyQuantized, 5, 1).unwrap();
        assert!((tracks.translations[0][3].x - 2.0).abs() < 1e-6);
        assert!((tracks.translations[0][4].x - 2.0).abs() < 1e-6);
    }

    #[test]
    fn keyframe_holds_the_first_key_before_it() {
        // Keys at frames 2 and 4: frames 0 and 1 hold the first key's value
        // rather than extrapolating backwards from the 2-to-4 slope.
        let blob = build_keyframe_byte(
            &[],
            &[],
            &[(0, 2)],
            &[(2, [2.0, 0.0, 0.0]), (4, [4.0, 0.0, 0.0])],
            &[], &[],
        );
        let tracks = decode_keyframe(&blob, Codec::ByteKeyframeLightlyQuantized, 5, 1).unwrap();
        assert!((tracks.translations[0][0].x - 2.0).abs() < 1e-6, "{:?}", tracks.translations[0][0]);
        assert!((tracks.translations[0][1].x - 2.0).abs() < 1e-6);
        assert!((tracks.translations[0][3].x - 3.0).abs() < 1e-6);
    }

    #[test]
    fn revised_quat_decompresses_unit_length() {
        // Encode an identity quaternion with `missing` at slot 3 (w):
        // component_index = 3 means v5_low=1 AND v4_low=1.
        // For identity, i=j=k=0 (encoded zeros), missing=w=1.
        // With component_index=3, the layout maps:
        //   output[(3+1)&3=0] = i = 0
        //   output[(3+2)&3=1] = j = 0
        //   output[(3+3)&3=2] = k = 0
        //   output[3] = missing = 1
        // RealQuaternion fields {i,j,k,w} = {output[0..3]}.
        // v3 = 0, v4 has bit 0 set (=1), v5 has bit 0 set (=1)
        let q = decompress_revised_quat(0, 1, 1);
        assert!(q.i.abs() < 1e-5, "i={}", q.i);
        assert!(q.j.abs() < 1e-5, "j={}", q.j);
        assert!(q.k.abs() < 1e-5, "k={}", q.k);
        assert!((q.w - 1.0).abs() < 1e-5, "w={}", q.w);
    }

    #[test]
    fn revised_quat_sign_bit_negates_missing() {
        // v3 bit 0 set should flip the sign of the reconstructed (missing) component.
        let q_pos = decompress_revised_quat(0, 1, 1);
        let q_neg = decompress_revised_quat(1, 1, 1);
        assert!((q_pos.w - 1.0).abs() < 1e-5);
        assert!((q_neg.w + 1.0).abs() < 1e-5);
    }

    /// Each missing-component slot puts the reconstructed value and the
    /// three stored ones in their own places: i one past the slot, j two
    /// past, k three past (mod 4). Distinct non-zero i/j/k catch a swapped
    /// slot bit or a misplaced component.
    #[test]
    fn revised_quat_places_every_component_for_every_slot() {
        const SQRT_HALF: f32 = 0.707_106_77;
        let (vi, vj, vk) = (8000i16, 4000i16, 2000i16);
        let unit = |v: i16| v as f32 / i16::MAX as f32 * SQRT_HALF;
        let (i, j, k) = (unit(vi), unit(vj), unit(vk));
        let m = (1.0 - i * i - j * j - k * k).sqrt();
        // [i, j, k, w] for slot 0..=3, written out rather than derived.
        let want = [[m, i, j, k], [k, m, i, j], [j, k, m, i], [i, j, k, m]];
        for (slot, want) in want.iter().enumerate() {
            // The slot's high bit rides on v4, its low bit on v5.
            let v4 = vj | ((slot as i16 >> 1) & 1);
            let v5 = vk | (slot as i16 & 1);
            let q = decompress_revised_quat(vi, v4, v5);
            for (got, want) in [q.i, q.j, q.k, q.w].iter().zip(want) {
                assert!((got - want).abs() < 1e-5, "slot {slot}: {:?} vs {want:?}", [q.i, q.j, q.k, q.w]);
            }
        }
    }

    #[test]
    fn nlerp_short_arc_picks_shorter_path() {
        let a = RealQuaternion::IDENTITY;
        // -a should be treated as +a (same orientation, opposite sign).
        let neg_a = RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: -1.0 };
        let mid = nlerp_short_arc(&a, &neg_a, 0.5);
        // After short-arc flip, mid should be ≈ identity (not zero).
        assert!((mid.w - 1.0).abs() < 1e-6 || (mid.w + 1.0).abs() < 1e-6);
    }

    #[test]
    fn animated_8byte_per_frame_quaternions() {
        // 1 rotated node, 3 frames, distinct quats per frame.
        let mut blob = build_animated_8byte(1, 0, 0, 3);
        // frame 0: (0, 0, 0, 32767) = identity
        // frame 1: (32767, 0, 0, 0)
        // frame 2: (0, 32767, 0, 0)
        let writes = [
            (32, [0i16, 0, 0, i16::MAX]),
            (40, [i16::MAX, 0, 0, 0]),
            (48, [0, i16::MAX, 0, 0]),
        ];
        for (off, vals) in writes {
            for (i, v) in vals.iter().enumerate() {
                blob[off + i * 2..off + i * 2 + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
        let tracks = decode_fullframe(&blob, Codec::EightByteQuantizedRotationOnly, 3, /*quat_8byte=*/true).unwrap();
        assert_eq!(tracks.codec, Codec::EightByteQuantizedRotationOnly);
        assert_eq!(tracks.frame_count, 3);
        assert_eq!(tracks.rotations.len(), 1);
        assert_eq!(tracks.rotations[0].len(), 3);
        // Frame 0 = identity (w ≈ 1).
        assert!((tracks.rotations[0][0].w - 1.0).abs() < 1e-6);
        // Frame 1 = (1, 0, 0, 0) after normalize.
        assert!((tracks.rotations[0][1].i - 1.0).abs() < 1e-6);
        // Frame 2 = (0, 1, 0, 0) after normalize.
        assert!((tracks.rotations[0][2].j - 1.0).abs() < 1e-6);
    }

    #[test]
    fn truncated_blob_errors() {
        let blob = vec![0u8; 10]; // less than header
        let err = decode_uncompressed_static(&blob).unwrap_err();
        assert!(matches!(err, AnimationError::TruncatedHeader { .. }));
    }

    /// A codec stream cut off anywhere is an error or a short read, never a
    /// panic, for the fullframe, keyframe, curve and extended-block readers;
    /// the whole stream still decodes, and one byte short is refused.
    #[test]
    fn a_stream_cut_off_anywhere_is_an_error_never_a_panic() {
        let codec = Codec::EightByteQuantizedRotationOnly;
        let fullframe = build_animated_8byte(2, 1, 1, 3);
        assert!(decode_fullframe(&fullframe, codec, 3, true).is_ok());
        assert!(decode_fullframe(&fullframe[..fullframe.len() - 1], codec, 3, true).is_err());
        for len in 0..fullframe.len() {
            let _ = decode_fullframe(&fullframe[..len], codec, 3, true);
            let _ = animated_codec_stream_size(&fullframe[..len], codec, 3);
        }

        let keyframe = build_keyframe_byte(
            &[(0, 2)],
            &[(0, [0, 0, 0, i16::MAX]), (4, [i16::MAX, 0, 0, 0])],
            &[(0, 2)],
            &[(0, [0.0, 0.0, 0.0]), (4, [4.0, 0.0, 0.0])],
            &[(0, 1)],
            &[(0, 1.0)],
        );
        let codec = Codec::ByteKeyframeLightlyQuantized;
        assert!(decode_keyframe(&keyframe, codec, 5, 1).is_ok());
        assert!(decode_keyframe(&keyframe[..keyframe.len() - 1], codec, 5, 1).is_err());
        for len in 0..keyframe.len() {
            let _ = decode_keyframe(&keyframe[..len], codec, 5, 1);
            let _ = animated_codec_stream_size(&keyframe[..len], codec, 5);
        }

        // Arbitrary bytes behind a curve header and an extended-block header
        // walk offsets the data names; cut short, they stop with an error.
        let mut curve = vec![Codec::Curve as u8, 1, 1, 1];
        curve.extend((4u8..96).map(|b| b % 7));
        let mut block = vec![1u8, 2, 0, 0, 12, 0, 0, 0, 16, 0, 0, 0, 1, 0, 1, 0];
        block.extend_from_slice(&[24, 0, 0, 0, 40, 0, 0, 0]);
        block.extend((0u8..40).map(|b| if b % 16 == 0 { b'S' } else { b % 5 }));
        for len in 0..curve.len().max(block.len()) {
            let _ = decode_curve(Cursor::new(&curve[..len.min(curve.len())]), Codec::Curve, 4, false);
            let _ = decode_curve(Cursor::new(&curve[..len.min(curve.len())]), Codec::RevisedCurve, 4, true);
            let _ = decode_extended_block(&block[..len.min(block.len())]);
        }
        assert!(decode_extended_block(&block[..15]).is_err());
    }

    // (Quaternion `normalized()` behavior — including the
    // zero-magnitude no-op and unit-vector renormalize cases — is
    // covered by tests in `crate::math`.)
}
