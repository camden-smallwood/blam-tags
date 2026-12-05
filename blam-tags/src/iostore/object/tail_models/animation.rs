//! Skeleton, bone container, anim sequence and DNA tails.

use super::*;

/// One `FReferencePose` of a `USkeleton`'s retarget sources.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FReferencePose` (Skeleton.h).
pub struct RetargetSource {
    pub key: FName,
    pub pose_name: FName,
    pub reference_pose: Vec<Transform>,
}

/// `USkeleton::Serialize`.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `USkeleton::Serialize` (Skeleton.cpp).
pub struct SkeletonTail {
    pub reference_skeleton: ReferenceSkeleton,
    pub retarget_sources: Vec<RetargetSource>,
    pub guid: Guid,
    pub strip_flags: StripDataFlags,
}

impl SkeletonTail {
    pub(super) fn read(r: &mut Reader) -> Result<Self> {
        let reference_skeleton = ReferenceSkeleton::read(r)?;
        // Retarget poses use the same `FTransform` width the reference skeleton
        // had to discover, which is why that answer is worth keeping.
        let tsize = reference_skeleton.transform_size;
        let n = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "AnimRetargetSources", r.o - 4)?
        };
        let mut retarget_sources = Vec::with_capacity(n.min(64));
        for _ in 0..n {
            let key = r.fname()?;
            let pose_name = r.fname()?;
            let m = {
                let m = r.i32()?;
                super::super::limits::bounded(m, MAX_NATIVE_COUNT, "FReferencePose", r.o - 4)?
            };
            let mut reference_pose = Vec::with_capacity(crate::io::limits::prealloc(m));
            for _ in 0..m {
                let mut t = Transform::default();
                t.serialize(r, tsize)?;
                reference_pose.push(t);
            }
            retarget_sources.push(RetargetSource {
                key,
                pose_name,
                reference_pose,
            });
        }
        let guid = {
            let mut g = Guid::default();
            g.serialize(r)?;
            g
        };
        let smart_names = r.i32()?;
        if smart_names != 0 {
            bail!("non-empty deprecated SmartNames container");
        }
        Ok(SkeletonTail {
            reference_skeleton,
            retarget_sources,
            guid,
            strip_flags: {
                let mut f = StripDataFlags::default();
                f.serialize(r)?;
                f
            },
        })
    }

    pub(super) fn write(&self, ar: &mut impl Ar) -> Result<()> {
        self.reference_skeleton.write(ar)?;
        let tsize = self.reference_skeleton.transform_size;
        ar.i32(&mut (self.retarget_sources.len() as i32))?;
        for s in &self.retarget_sources {
            ar.fname(&mut s.key.clone())?;
            ar.fname(&mut s.pose_name.clone())?;
            ar.i32(&mut (s.reference_pose.len() as i32))?;
            for t in &s.reference_pose {
                t.clone().serialize(ar, tsize)?;
            }
        }
        self.guid.clone().serialize(ar)?;
        ar.i32(&mut 0)?; // the deprecated SmartNames container, always empty
        ar.u8(&mut self.strip_flags.global.to_owned())?;
        ar.u8(&mut self.strip_flags.class.to_owned())
    }
}

/// `UAnimInstance`'s tail: the proxy's required-bone container.
///
/// `UAnimInstance::Serialize` (AnimInstance.cpp) writes
/// `GetProxyOnAnyThread<FAnimInstanceProxy>().GetRequiredBones()` under
/// `if (!Ar.IsLoading() || !Ar.IsSaving())` — a guard true for both, so it
/// always writes.
///
/// **NOT WIRED INTO `roundtrip_tail`, on purpose.** The layout below is read
/// straight off `operator<<` and is believed right, but it cannot be what the
/// 117 animation-Blueprint CDOs hold: their span begins `04 00 00 00`, and the
/// first four bytes after a property block are the object-guid presence bool,
/// which is 0 or 1. A non-boolean there means the *block* ended in the wrong
/// place, so those bytes are unread property data and not a tail at all.
/// Wiring this up made the gate report 117 "modeled" failures in place of 117
/// honest "no model"s, which is strictly worse: it asserts a layout for bytes
/// whose identity is not yet established. Fix the block decode for
/// `AnimBlueprintGeneratedClass` first — the suspects are its own
/// `FAnimNode_*`/`FAnimSubsystemInstance` properties — then wire this in and
/// let the gate judge it.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `operator<<(FArchive&, FBoneContainer&)` (BoneContainer.h:487).
pub struct BoneContainerTail {
    /// `BoneIndicesArray` — `TArray<FBoneIndexType>`, and `FBoneIndexType` is
    /// `uint16`.
    pub bone_indices: Vec<u16>,
    /// `BoneSwitchArray` — a `TBitArray`, which serializes its bit *count* and
    /// then `ceil(bits / 32)` whole words. The count is not recoverable from
    /// the words, so both are kept.
    pub bone_switch_bits: i32,
    pub bone_switch_words: Vec<u32>,
    /// `Asset`, `AssetSkeletalMesh`, `AssetSkeleton` — `TWeakObjectPtr`s, each
    /// an `FPackageIndex` in a package archive.
    pub asset: i32,
    pub asset_skeletal_mesh: i32,
    pub asset_skeleton: i32,
    pub skeleton_to_pose_bone_index: Vec<i32>,
    pub pose_to_skeleton_bone_index: Vec<i32>,
    /// Three `bool`s, four bytes each — `FArchive`'s bool is an `int32`.
    pub disable_retargeting: u32,
    pub use_raw_data: u32,
    pub use_source_data: u32,
}

impl BoneContainerTail {
    pub fn read(r: &mut Reader) -> Result<Self> {
        let bone_indices = read_u16_array(r, "FBoneContainer::BoneIndicesArray")?;
        let bone_switch_bits = r.i32()?;
        let words = bounded_count(
            ((bone_switch_bits.max(0) as i64 + 31) / 32) as i32,
            "FBoneContainer::BoneSwitchArray",
            r.o - 4,
        )?;
        let bone_switch_words = (0..words).map(|_| r.u32()).collect::<Result<Vec<_>>>()?;
        Ok(BoneContainerTail {
            bone_indices,
            bone_switch_bits,
            bone_switch_words,
            asset: r.i32()?,
            asset_skeletal_mesh: r.i32()?,
            asset_skeleton: r.i32()?,
            skeleton_to_pose_bone_index: read_i32_array(
                r,
                "FBoneContainer::SkeletonToPoseBoneIndexArray",
            )?,
            pose_to_skeleton_bone_index: read_i32_array(
                r,
                "FBoneContainer::PoseToSkeletonBoneIndexArray",
            )?,
            disable_retargeting: r.u32()?,
            use_raw_data: r.u32()?,
            use_source_data: r.u32()?,
        })
    }

    pub fn write(&self, ar: &mut impl Ar) -> Result<()> {
        write_u16_array(ar, &self.bone_indices)?;
        ar.i32(&mut self.bone_switch_bits.to_owned())?;
        for w in &self.bone_switch_words {
            ar.u32(&mut w.to_owned())?;
        }
        ar.i32(&mut self.asset.to_owned())?;
        ar.i32(&mut self.asset_skeletal_mesh.to_owned())?;
        ar.i32(&mut self.asset_skeleton.to_owned())?;
        write_i32_array(ar, &self.skeleton_to_pose_bone_index)?;
        write_i32_array(ar, &self.pose_to_skeleton_bone_index)?;
        ar.u32(&mut self.disable_retargeting.to_owned())?;
        ar.u32(&mut self.use_raw_data.to_owned())?;
        ar.u32(&mut self.use_source_data.to_owned())
    }
}

/// The bone-compression codec's own trailing data, which differs by codec.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FACLCompressedAnimDataBase` / `FUECompressedAnimData` (AnimEncoding.h).
pub enum BoneCodecData {
    /// `FACLCompressedAnimDataBase::SerializeCompressedData` — the base key
    /// count then `bCompressionFailed`. The compressed clip itself lives in
    /// `CompressedByteStream`, not here.
    Acl { compression_failed: u32 },
    /// `FUECompressedAnimData` — four `TEnumAsByte` formats, three
    /// `SerializeView` counts whose payloads are also in `CompressedByteStream`,
    /// and `CompressedScaleOffsets.StripSize`.
    Ue {
        formats: [u8; 4],
        view_counts: [i32; 3],
        strip_size: i32,
    },
}

/// The whole tail of a `UAnimSequence` export.
///
/// `UAnimationAsset` writes a 16-byte GUID *first*. A model that starts at the
/// compressed-data block reads that GUID's tail as a track count and reports
/// 2,039,646,153 tracks — which is what happened, on all 14,130 exports, before
/// this type existed.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `UAnimSequence::Serialize` (AnimSequence.cpp).
pub struct AnimSequenceChainTail {
    pub animation_asset_guid: Guid,
    pub sequence: AnimSequenceTail,
}

impl AnimSequenceChainTail {
    pub fn read(r: &mut Reader) -> Result<Self> {
        Ok(AnimSequenceChainTail {
            animation_asset_guid: {
                let mut g = Guid::default();
                g.serialize(r)?;
                g
            },
            sequence: AnimSequenceTail::read(r)?,
        })
    }

    pub fn write(&self, ar: &mut impl Ar) -> Result<()> {
        self.animation_asset_guid.clone().serialize(ar)?;
        self.sequence.write(ar)
    }
}

/// `UAnimSequence`'s compressed animation data: 14,130 exports, 172 MiB.
///
/// The ACL-compressed clip is in `compressed_byte_stream`, and it stays a byte
/// string here — it is ACL's own container, and decoding it is work item H.
/// Everything that describes and addresses it is a value.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FCompressedAnimSequence::SerializeCompressedData` (AnimSequence.cpp).
pub struct AnimSequenceTail {
    pub strip_flags: StripDataFlags,
    /// `bSerializeCompressedData`. When clear the tail ends here.
    pub serialize_compressed_data: bool,
    pub compressed_raw_data_size: i32,
    pub track_to_skeleton_map: Vec<i32>,
    /// `FAnimCompressedCurveIndexedName` serializes **only** its `CurveName`;
    /// the `CurveIndex` the struct declares is written for memory counting only,
    /// so an element is 8 bytes on the wire, not 12.
    pub indexed_curve_names: Vec<FName>,
    /// The declared length of the compressed stream. Kept because a bulk-backed
    /// stream writes the length with no payload behind it, so it cannot be
    /// derived from what follows.
    pub compressed_byte_stream_len: i32,
    pub use_bulk: bool,
    /// Present only when the stream is inline rather than bulk-backed.
    pub compressed_byte_stream: Option<Vec<u8>>,
    pub bone_codec: FStr,
    pub curve_codec: FStr,
    pub compressed_curve_byte_stream: Vec<u8>,
    /// `CompressedNumberOfKeys` from the `ICompressedAnimData` base.
    pub compressed_number_of_keys: i32,
    pub codec_data: BoneCodecData,
    /// `UAnimSequence`'s trailing flag.
    pub trailing_flag: u32,
}

impl AnimSequenceTail {
    pub fn read(r: &mut Reader) -> Result<Self> {
        let strip_flags = {
            let mut f = StripDataFlags::default();
            f.serialize(r)?;
            f
        };
        let serialize_compressed_data = r.u32()? != 0;
        if !serialize_compressed_data {
            return Ok(AnimSequenceTail {
                strip_flags,
                serialize_compressed_data,
                compressed_raw_data_size: 0,
                track_to_skeleton_map: Vec::new(),
                indexed_curve_names: Vec::new(),
                compressed_byte_stream_len: 0,
                use_bulk: false,
                compressed_byte_stream: None,
                bone_codec: FStr::default(),
                curve_codec: FStr::default(),
                compressed_curve_byte_stream: Vec::new(),
                compressed_number_of_keys: 0,
                codec_data: BoneCodecData::Acl {
                    compression_failed: 0,
                },
                trailing_flag: 0,
            });
        }
        let compressed_raw_data_size = r.i32()?;
        let track_to_skeleton_map = read_i32_array(r, "CompressedTrackToSkeletonMapTable")?;
        let indexed_curve_names = read_name_array(r, "IndexedCurveNames")?;
        let compressed_byte_stream_len = r.i32()?;
        let n = super::super::limits::bounded(
            compressed_byte_stream_len,
            MAX_NATIVE_COUNT,
            "CompressedByteStream",
            r.o - 4,
        )?;
        let use_bulk = r.u32()? != 0;
        let compressed_byte_stream = (!use_bulk)
            .then(|| r.take(n).map(<[u8]>::to_vec))
            .transpose()?;
        let bone_codec = r.fstring()?;
        let curve_codec = r.fstring()?;
        let compressed_curve_byte_stream = read_byte_array(r, "CompressedCurveByteStream")?;
        let compressed_number_of_keys = r.i32()?;
        let codec_name = bone_codec.as_str();
        let codec_data = if codec_name.starts_with("AnimBoneCompressionCodec_ACL") {
            BoneCodecData::Acl {
                compression_failed: r.u32()?,
            }
        } else if codec_name.starts_with("AnimCompress_") {
            BoneCodecData::Ue {
                formats: r.take(4)?.try_into().expect("4 bytes"),
                view_counts: [r.i32()?, r.i32()?, r.i32()?],
                strip_size: r.i32()?,
            }
        } else {
            bail!("unmodeled bone compression codec {codec_name:?}");
        };
        Ok(AnimSequenceTail {
            strip_flags,
            serialize_compressed_data,
            compressed_raw_data_size,
            track_to_skeleton_map,
            indexed_curve_names,
            compressed_byte_stream_len,
            use_bulk,
            compressed_byte_stream,
            bone_codec,
            curve_codec,
            compressed_curve_byte_stream,
            compressed_number_of_keys,
            codec_data,
            trailing_flag: r.u32()?,
        })
    }

    pub fn write(&self, ar: &mut impl Ar) -> Result<()> {
        self.strip_flags.clone().serialize(ar)?;
        ar.u32(&mut u32::from(self.serialize_compressed_data))?;
        if !self.serialize_compressed_data {
            return Ok(());
        }
        ar.i32(&mut self.compressed_raw_data_size.to_owned())?;
        write_i32_array(ar, &self.track_to_skeleton_map)?;
        write_name_array(ar, &self.indexed_curve_names)?;
        ar.i32(&mut self.compressed_byte_stream_len.to_owned())?;
        ar.u32(&mut u32::from(self.use_bulk))?;
        match (&self.compressed_byte_stream, self.use_bulk) {
            (Some(s), false) => {
                if s.len() as i32 != self.compressed_byte_stream_len {
                    bail!(
                        "compressed stream is {} bytes but its length field says {}",
                        s.len(),
                        self.compressed_byte_stream_len
                    );
                }
                let n = s.len();
                ar.put_bytes(s, n)?;
            }
            (None, true) => {}
            _ => bail!("compressed stream presence disagrees with the bulk flag"),
        }
        ar.fstring(&mut self.bone_codec.clone())?;
        ar.fstring(&mut self.curve_codec.clone())?;
        write_byte_array(ar, &self.compressed_curve_byte_stream)?;
        ar.i32(&mut self.compressed_number_of_keys.to_owned())?;
        match &self.codec_data {
            BoneCodecData::Acl { compression_failed } => {
                ar.u32(&mut compression_failed.to_owned())?;
            }
            BoneCodecData::Ue {
                formats,
                view_counts,
                strip_size,
            } => {
                ar.raw(&mut formats.to_vec(), 4)?;
                for v in view_counts {
                    ar.i32(&mut v.to_owned())?;
                }
                ar.i32(&mut strip_size.to_owned())?;
            }
        }
        ar.u32(&mut self.trailing_flag.to_owned())
    }
}

/// `UDNAAsset`'s two RigLogic DNA streams, back to back: the behaviour layers
/// then the geometry.
///
/// DNA is RigLogic's own container format, so the streams stay byte strings and
/// what this model owns is the *split* — which is not trivial, because the first
/// stream can be written without a size and the reader has to find where the
/// second one begins.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `UDNAAsset::Serialize` (DNAAsset.cpp).
pub struct DnaAssetTail {
    pub behavior: Vec<u8>,
    pub geometry: Vec<u8>,
}

impl DnaAssetTail {
    pub fn read(r: &mut Reader) -> Result<Self> {
        use super::super::tails::{dna_stream_end, dna_unsized_floor};
        let start = r.o;
        // The behaviour stream usually carries its own size. When it does not,
        // its end is wherever a *second* stream begins that closes the export
        // exactly.
        let split = match dna_stream_end(r.b, r.o)? {
            Some(end) => end,
            None => {
                let floor = dna_unsized_floor(r.b, r.o)?;
                (floor..r.b.len().saturating_sub(3))
                    .filter(|&i| &r.b[i..i + 3] == b"DNA")
                    .find(|&i| matches!(dna_stream_end(r.b, i), Ok(Some(e)) if e == r.b.len()))
                    .with_context(|| {
                        format!("no second DNA stream closing the export after {floor}")
                    })?
            }
        };
        let end = dna_stream_end(r.b, split)?.context("the second DNA stream is itself unsized")?;
        if end != r.b.len() {
            bail!(
                "second DNA stream ends at {end}, not the export end {}",
                r.b.len()
            );
        }
        let behavior = r.b[start..split].to_vec();
        let geometry = r.b[split..end].to_vec();
        r.o = end;
        Ok(DnaAssetTail { behavior, geometry })
    }

    pub fn write(&self, ar: &mut impl Ar) -> Result<()> {
        let n = self.behavior.len();
        ar.put_bytes(&self.behavior, n)?;
        let n = self.geometry.len();
        ar.put_bytes(&self.geometry, n)
    }
}
